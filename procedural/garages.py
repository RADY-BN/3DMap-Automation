r"""
garages.py - garages, carports and sheds in their real shape, with the details that make them look real
(used by place_area.py, inside Blender).

Shape: the NRW 3D building model LoD2 (measured by airborne laser scanning): the roof faces as LoD2 has them -
flat, mono-pitch or gabled - and walls from the ground up to the roof (a gable wall follows the roof up to its
ridge). Without a LoD2 match: the OSM outline at its height. In Lieth (2026-12): 99 of 140 garages flat,
13 mono-pitch, 10 gabled, 17 combined with the house roof.

Details:
    garage / garages   walls on a darker plinth (Sockel, 30 cm); a garage door set 12 cm into the wall on the
                       street side (sectional or up-and-over; white, anthracite, silver, brown, green, wood) - two
                       doors on a street wall of 5.6 m and more; sometimes a side door or a small window on a free
                       wall.  Flat roof: a parapet with a metal cap, the roof (gravel or bitumen) 12 cm lower
                       inside it, a downpipe with a hopper at a back corner.  Pitched roof: 30 cm overhang at the
                       eaves, 15 cm at the gables, a 14 cm roof edge (fascia) with a soffit under it, ridge tiles,
                       a gutter along every eaves and a downpipe down to the ground.
    carport / roof     the roof (15 cm overhang, 16 cm fascia; trapezoidal sheet when flat, tiles when pitched)
                       on wooden beams and posts (a post at least every 3 m); along a house wall a beam on the wall
                       instead of posts
    shed               wooden board walls (brown, grey, Swedish red or green), a board door, sometimes a window,
                       roofing felt with a wooden fascia
A garage against a house takes the house's wall and roof colour (measured on the house model's texture) and,
when the house is brick, brick walls. Garages built wall to wall (a garage court) share door style and colour.

Textures are made here: tileable, 512 px = 2 x 2 m, packed into the .blend, each with a normal map (OpenGL / glTF
convention: Unreal's glTF import takes them as they are; through FBX tick "Flip Green Channel" on the normal maps).
Every face has UVs in metres (one texture = 2 x 2 m), doors and windows 0..1 over the opening.
"""
import math
import zlib

import bpy
import bmesh
import numpy as np

import cc0

PLASTER = [(0.86, 0.84, 0.78), (0.90, 0.88, 0.82), (0.82, 0.80, 0.74), (0.88, 0.84, 0.74), (0.80, 0.80, 0.80)]
TILES = [(0.24, 0.24, 0.26), (0.42, 0.18, 0.13), (0.34, 0.22, 0.16)]
SHED = [(0.45, 0.32, 0.20), (0.52, 0.50, 0.46), (0.47, 0.14, 0.11), (0.22, 0.30, 0.22)]
# garage doors: (style, colour, weight)
DOORS = [("sectional", (0.91, 0.91, 0.89), 30), ("sectional", (0.23, 0.25, 0.27), 22), ("updown", (0.90, 0.90, 0.88), 14),
         ("updown", (0.63, 0.64, 0.65), 9), ("updown", (0.36, 0.25, 0.16), 7), ("updown", (0.20, 0.29, 0.22), 6),
         ("boards", (0.42, 0.28, 0.17), 12)]
GRAVEL = (0.58, 0.56, 0.52)
BITUMEN = (0.20, 0.20, 0.21)
PLINTH = (0.45, 0.45, 0.43)
ZINC = (0.62, 0.64, 0.65)
WOOD = (0.52, 0.37, 0.22)
SHEET = (0.30, 0.31, 0.33)
FELT = (0.23, 0.23, 0.24)
WHITE = (0.91, 0.91, 0.89)
FLAT_ROOF = BITUMEN                                                     # kept for older callers

PLINTH_H, PLINTH_OUT = 0.30, 0.02
PARAPET, CAP_OUT, CAP_IN, CAP_SKIRT = 0.12, 0.03, 0.15, 0.06
EAVES, VERGE, ROOF_T = 0.30, 0.15, 0.14
DOOR_DEPTH = 0.12
TEX_N = 512
Z = np.array([0.0, 0.0, 1.0])
EXTRA = {}                  # more texture kinds: kind -> f(rng) -> (albedo(colour), height, (size_u, size_v)) (house.py)


def stable(*parts):
    """a hash that stays the same from run to run (python's hash() of a string does not)"""
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def newell(P):
    n = np.zeros(3)
    for i in range(len(P)):
        n += np.cross(P[i], P[(i + 1) % len(P)])
    return n


# ----------------------------------------------------------------------------- LoD2 roof as a height field

class Roof:
    def __init__(self, polys):
        """polys: roof polygons [[x, y, z], ...] in the scene frame (kept counter-clockwise seen from above)"""
        self.p = []
        for poly in polys:
            P = np.asarray(poly, float)
            if len(P) >= 3 and np.allclose(P[0], P[-1], rtol=0, atol=1e-6):
                P = P[:-1]
            if len(P) < 3:
                continue
            n = newell(P)
            if np.linalg.norm(n) < 1e-9:
                continue
            if n[2] < 0:
                P, n = P[::-1].copy(), -n
            n /= np.linalg.norm(n)
            if n[2] < 0.05:                                            # a vertical piece filed as roof
                continue
            self.p.append((P, n, float(n @ P[0])))
        self.p = merge_coplanar(self.p)

    def __bool__(self):
        return bool(self.p)

    def z(self, x, y):
        """roof height above (x, y): the highest roof face over it, else the nearest face's plane (<= 0.6 m)"""
        best, near = None, None
        for P, n, d in self.p:
            zz = (d - n[0] * x - n[1] * y) / n[2]
            if inside(x, y, P):
                best = zz if best is None else max(best, zz)
            else:
                dist = edge_dist(x, y, P)
                if dist < 0.6 and (near is None or dist < near[0]):
                    near = (dist, zz)
        return best if best is not None else (near[1] if near else None)

    def top(self):
        return max(float(P[:, 2].max()) for P, _, _ in self.p)

    def pitched(self):
        """True when at least 30 % of the roof area slopes 8 degrees or more"""
        tot = steep = 0.0
        for P, n, _ in self.p:
            a = float(np.linalg.norm(newell(P))) / 2
            tot += a
            if n[2] < math.cos(math.radians(8)):
                steep += a
        return tot > 0 and steep / tot > 0.3


def merge_coplanar(polys, tol=0.05):
    """LoD2 splits a roof plane into triangles: join the pieces of one plane into one polygon (else every piece
    gets its own overhang and a crack shows along the split)"""
    def touching(A, B):
        (PA, nA, dA), (PB, nB, _) = A, B
        if float(nA @ nB) < 0.9995 or float(np.abs(PB @ nA - dA).max()) > tol:
            return False
        for i in range(len(PA)):
            a, b = PA[i], PA[(i + 1) % len(PA)]
            for j in range(len(PB)):
                if np.linalg.norm(a - PB[(j + 1) % len(PB)]) < tol and np.linalg.norm(b - PB[j]) < tol:
                    return True
        return False
    used, out = [False] * len(polys), []
    for i in range(len(polys)):
        if used[i]:
            continue
        g, used[i] = [i], True
        grow = True
        while grow:
            grow = False
            for j in range(len(polys)):
                if not used[j] and any(touching(polys[k], polys[j]) for k in g):
                    g.append(j)
                    used[j] = grow = True
        loop = union_loop([polys[k][0] for k in g], tol) if len(g) > 1 else None
        if loop is None:
            out.extend(polys[k] for k in g)
            continue
        n = unit(newell(loop))
        if n[2] < 0:
            loop, n = loop[::-1].copy(), -n
        out.append((loop, n, float(n @ loop[0])))
    return out


def union_loop(polys, tol=0.05):
    """the outline of polygons that share edges (one loop, else None), straight-run points dropped"""
    edges = [(P[i], P[(i + 1) % len(P)]) for P in polys for i in range(len(P))]
    keep = [(a, b) for k, (a, b) in enumerate(edges)
            if not any(m != k and np.linalg.norm(a - d) < tol and np.linalg.norm(b - c) < tol
                       for m, (c, d) in enumerate(edges))]
    if len(keep) < 3:
        return None
    loop, rest = [keep[0][0], keep[0][1]], keep[1:]
    while rest:
        k = next((k for k, (a, _) in enumerate(rest) if np.linalg.norm(a - loop[-1]) < tol), None)
        if k is None:
            return None
        loop.append(rest.pop(k)[1])
    if np.linalg.norm(loop[-1] - loop[0]) > tol:
        return None
    loop = loop[:-1]
    out = []
    for i in range(len(loop)):
        p, q, r = loop[i - 1], loop[i], loop[(i + 1) % len(loop)]
        c = np.linalg.norm(np.cross(q - p, r - q))
        if c > 0.01 * np.linalg.norm(q - p) * np.linalg.norm(r - q):
            out.append(q)
    return np.array(out) if len(out) >= 3 else None


def inside(x, y, P):
    c = False
    for i in range(len(P)):
        (ax, ay), (bx, by) = P[i, :2], P[(i + 1) % len(P), :2]
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            c = not c
    return c


def edge_dist(x, y, P):
    best = 1e9
    for i in range(len(P)):
        a, b = P[i, :2], P[(i + 1) % len(P), :2]
        e = b - a
        t = 0.0 if not e.any() else min(1.0, max(0.0, float(((x, y) - a) @ e) / float(e @ e)))
        best = min(best, float(np.hypot(*((x, y) - (a + t * e)))))
    return best


def seg_dist(p, a, b):
    p, a, b = (np.asarray(q, float)[:2] for q in (p, a, b))
    e = b - a
    t = 0.0 if not e.any() else min(1.0, max(0.0, float((p - a) @ e) / float(e @ e)))
    return float(np.hypot(*(p - (a + t * e))))


def offset_ring(Q, d):
    """counter-clockwise plan ring Q (n, 2), every edge i (Q[i] -> Q[i+1]) moved out by d[i] (in: negative);
    corners where the moved edges meet (mitre, at most 4 x the offset)"""
    Q = np.asarray(Q, float)
    n = len(Q)
    E = np.roll(Q, -1, 0) - Q
    Ln = np.maximum(np.hypot(E[:, 0], E[:, 1]), 1e-9)
    N = np.stack([E[:, 1], -E[:, 0]], 1) / Ln[:, None]
    out = np.empty_like(Q)
    for k in range(n):
        i, j = (k - 1) % n, k
        A = np.array([N[i], N[j]])
        det = float(np.linalg.det(A))
        m = max(abs(d[i]), abs(d[j]))
        if abs(det) < 0.05:
            out[k] = Q[k] + (N[j] * d[j] if abs(d[j]) >= abs(d[i]) else N[i] * d[i])
            continue
        q = np.linalg.solve(A, [d[i] + N[i] @ Q[k], d[j] + N[j] @ Q[k]])
        r = float(np.hypot(*(q - Q[k])))
        if m > 0 and r > 4 * m:
            q = Q[k] + (q - Q[k]) / r * 4 * m
        out[k] = q
    return out


def clean_ring(pts, tol=0.02):
    out = []
    for p in pts:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > tol:
            out.append(p)
    while len(out) > 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= tol:
        out.pop()
    return out


def ring_ccw(pts):
    a = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
    return pts if a > 0 else pts[::-1]


# ----------------------------------------------------------------------------- textures

def lin(c):
    """sRGB (as measured on textures / written here) -> linear (what Blender's colour inputs take)"""
    return tuple(((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in c)


def _noise(n, rng, scales=((4, 1.0), (16, 0.5), (64, 0.25)), m=None):
    """tileable noise n x m (sum of band-limited FFT noise), mean 0, std 1"""
    m = m or n
    out = np.zeros((n, m))
    fy, fx = np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(m) * m, indexing="ij")
    r = np.hypot(fx, fy)
    for f0, amp in scales:
        spec = np.fft.fft2(rng.normal(size=(n, m))) * np.exp(-((r - f0) / (0.6 * f0)) ** 2)
        layer = np.real(np.fft.ifft2(spec))
        out += amp * layer / (layer.std() + 1e-9)
    return out / (out.std() + 1e-9)


def _noise1(n, rng, f0):
    """tileable 1D noise (wood grain lines), mean 0, std 1"""
    f = np.abs(np.fft.fftfreq(n) * n)
    x = np.real(np.fft.ifft(np.fft.fft(rng.normal(size=n)) * np.exp(-((f - f0) / (0.7 * f0)) ** 2)))
    return x / (x.std() + 1e-9)


def _sstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _grid(n=TEX_N, m=None):
    """V, U: pixel centres 0..1 (row 0 = bottom, as Blender stores images)"""
    m = m or n
    return np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(m) + 0.5) / m, indexing="ij")


def _normal(h, size_u, size_v):
    """tangent-space normal map (OpenGL: green = +v) from a height field in metres"""
    hv, hu = h.shape
    du = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * size_u / hu)
    dv = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * size_v / hv)
    n = np.dstack([-du, -dv, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5


_PAT = {}


def _pattern(kind):
    """(albedo(colour) -> rgb, height in metres, (size_u, size_v) in metres) of a texture kind, made once"""
    if kind in _PAT:
        return _PAT[kind]
    rng = np.random.default_rng(stable(kind) % (2 ** 32))
    V, U = _grid()
    size = (2.0, 2.0)
    if kind in ("plaster", "plinth"):
        big = _noise(TEX_N, rng, ((2, 1.0), (5, 0.6)))
        mid = _noise(TEX_N, rng, ((24, 1.0), (60, 0.6)))
        fine = _noise(TEX_N, rng, ((150, 1.0), (230, 0.8)))
        pits = (rng.random((TEX_N, TEX_N)) > (0.992 if kind == "plaster" else 0.985)).astype(float)
        k = 1.6 if kind == "plinth" else 1.0
        if kind == "plaster":                                          # render: even, fine grain (patches read
            f = 1 + 0.010 * big + 0.010 * mid + 0.022 * fine - 0.06 * pits   # as dirt from the street)
            h = 0.00025 * fine + 0.00012 * mid - 0.0005 * pits
        else:
            f = 1 + k * (0.022 * big + 0.018 * mid + 0.030 * fine) - 0.10 * pits
            h = k * (0.00035 * fine + 0.0002 * mid) - 0.0008 * pits
        res = (lambda c, f=f: np.asarray(c)[None, None, :] * f[..., None], h, size)
    elif kind == "brick":
        rows, cols = 24, 8                                             # NF bricks 24 x 7.1 cm, 1.2 cm joints
        v = V * rows
        r = np.floor(v).astype(int)
        fv = v - r
        u = U * cols + 0.5 * (r % 2)
        c = np.floor(u).astype(int) % cols
        fu = u - np.floor(u)
        jv, ju = 0.0123 / (2 / rows), 0.012 / (2 / cols)
        mask = np.clip(np.minimum((fv - jv) / 0.05, (1 - fv) / 0.03), 0, 1) * \
            np.clip(np.minimum((fu - ju) / 0.012, (1 - fu) / 0.006), 0, 1)
        bid = r * cols + c
        var = rng.normal(0, 0.07, rows * cols)[bid]
        warm = rng.normal(0, 0.03, rows * cols)[bid]
        fine = _noise(TEX_N, rng, ((120, 1.0), (200, 0.7)))
        h = 0.007 * mask + 0.0003 * fine

        def alb(c, mask=mask, var=var, warm=warm, fine=fine):
            c = np.asarray(c)
            lum = float(c @ (0.2126, 0.7152, 0.0722))
            mortar = np.array((0.66, 0.64, 0.60) if lum > 0.25 else (0.42, 0.41, 0.39))
            b = c[None, None, :] * (1 + var + 0.03 * fine)[..., None]
            b[..., 0] *= 1 + warm
            b[..., 2] *= 1 - warm
            m = mortar[None, None, :] * (1 + 0.04 * fine)[..., None]
            return b * mask[..., None] + m * (1 - mask[..., None])
        res = (alb, h, size)
    elif kind == "tiles":                                              # interlocking clay / concrete tiles
        rows, cols = 6, 7                                              # 33 cm visible length, 29 cm wide
        v = V * rows
        r = np.floor(v).astype(int)
        fv = v - r
        u = U * cols
        c = np.floor(u).astype(int)
        fu = u - c
        tid = r * cols + c
        var = rng.normal(0, 0.07, rows * cols)[tid]
        wave = 0.5 + 0.5 * np.cos(2 * np.pi * (fu - 0.4))
        lock = np.minimum(fu, 1 - fu) < 0.03
        # the courses (lines along the eaves) must win over the waves, else a roof seen from the street reads as
        # corrugated sheet: each tile's lower edge stands proud with a shadow under it, the wave is soft
        h = 0.026 * (1 - fv) + 0.010 * wave - 0.005 * lock
        shade = (0.93 + 0.08 * wave) * (1 - 0.55 * _sstep(fv, 0.72, 1.0)) * (1 + 0.10 * _sstep(fv, 0.0, 0.25)) * \
            np.where(lock, 0.8, 1.0)
        weather = _noise(TEX_N, rng, ((6, 1.0), (40, 0.6)))
        f = shade * (1 + var + 0.04 * weather)
        res = (lambda c, f=f: np.asarray(c)[None, None, :] * f[..., None], h, size)
    elif kind == "gravel":
        st = np.tanh(1.4 * _noise(TEX_N, rng, ((110, 1.0), (160, 0.7))))
        tint = _noise(TEX_N, rng, ((80, 1.0),))
        dirt = _noise(TEX_N, rng, ((3, 1.0), (9, 0.5)))
        f = 0.86 + 0.14 * st + 0.04 * dirt
        h = 0.005 * (st + 1) / 2

        def alb(c, f=f, tint=tint):
            out = np.asarray(c)[None, None, :] * f[..., None]
            out[..., 0] *= 1 + 0.04 * tint
            out[..., 2] *= 1 - 0.04 * tint
            return out
        res = (alb, h, size)
    elif kind == "bitumen":                                            # roofing sheets, 1 m wide, with laps
        fine = _noise(TEX_N, rng, ((180, 1.0), (60, 0.4)))
        big = _noise(TEX_N, rng, ((3, 1.0), (8, 0.5)))
        fv = (V * 2) % 1.0
        lap = _sstep(fv, 0.0, 0.015) * (1 - _sstep(fv, 0.985, 1.0))
        f = 1 + 0.06 * fine + 0.05 * big + 0.08 * (fv < 0.02)
        h = 0.0004 * fine + 0.003 * lap
        res = (lambda c, f=f: np.asarray(c)[None, None, :] * f[..., None], h, size)
    elif kind == "felt":
        fine = _noise(TEX_N, rng, ((200, 1.0), (90, 0.5)))
        f = 1 + 0.07 * fine
        res = (lambda c, f=f: np.asarray(c)[None, None, :] * f[..., None], 0.0004 * fine, size)
    elif kind == "sheet":                                              # trapezoidal steel, ribs along v
        fu = (U * 8) % 1.0
        trap = np.clip(np.minimum((fu - 0.05) / 0.08, (0.40 - fu) / 0.08), 0, 1)
        fine = _noise(TEX_N, rng, ((90, 1.0),))
        f = (1 + 0.015 * fine) * (0.95 + 0.05 * trap)
        res = (lambda c, f=f: np.asarray(c)[None, None, :] * f[..., None], 0.035 * trap, size)
    elif kind == "boards":                                             # vertical boards 12.5 cm
        fu = (U * 16) % 1.0
        bid = np.floor(U * 16).astype(int)
        groove = np.minimum(fu, 1 - fu) < 0.03
        grain = _noise1(TEX_N, rng, 90)[None, :] * (1 + 0.3 * _noise(TEX_N, rng, ((3, 1.0),)))
        var = rng.normal(0, 0.06, 16)[bid]
        f = (1 + 0.07 * grain + var) * np.where(groove, 0.55, 1.0)
        h = 0.0004 * grain - 0.005 * groove
        res = (lambda c, f=f: np.asarray(c)[None, None, :] * f[..., None], h, size)
    elif kind == "wood":                                               # grain along u (a beam's length)
        grain = _noise1(TEX_N, rng, 70)[:, None] * (1 + 0.3 * _noise(TEX_N, rng, ((3, 1.0),)))
        knots = _noise(TEX_N, rng, ((5, 1.0),))
        f = 1 + 0.08 * grain + 0.04 * knots
        res = (lambda c, f=f: np.asarray(c)[None, None, :] * f[..., None], 0.0003 * grain, size)
    elif kind in EXTRA:
        res = EXTRA[kind](rng)
    elif kind.startswith("door_"):
        res = _door_pattern(kind[5:], rng)
    elif kind == "sidedoor":
        size = (0.9, 2.0)
        fr = (U < 0.05) | (U > 0.95) | (V > 0.975)
        handle = (np.abs(U - 0.86) < 0.05) & (np.abs(V - 0.52) < 0.008)
        rose = (np.abs(U - 0.88) < 0.015) & (np.abs(V - 0.50) < 0.03)
        fine = _noise(TEX_N, rng, ((140, 1.0),))
        f = (1 + 0.012 * fine) * np.where(fr, 0.82, 1.0)
        h = 0.0002 * fine + 0.004 * ~fr

        def alb(c, f=f, handle=handle, rose=rose):
            out = np.asarray(c)[None, None, :] * f[..., None]
            out[handle | rose] = (0.55, 0.56, 0.57)
            return out
        res = (alb, h, size)
    elif kind == "window":
        size = (0.8, 0.5)
        fw = 0.06
        fr = (U < fw / 0.8) | (U > 1 - fw / 0.8) | (V < fw / 0.5) | (V > 1 - fw / 0.5)
        wire = ((U * 0.8 / 0.0125) % 1 < 0.12) | ((V * 0.5 / 0.0125) % 1 < 0.12)
        sky = 0.12 + 0.16 * V + 0.04 * _noise(TEX_N, rng, ((4, 1.0),))
        glass = np.dstack([sky * 0.85, sky * 0.95, sky * 1.10]) * np.where(wire, 0.85, 1.0)[..., None]
        h = 0.012 * fr

        def alb(c, fr=fr, glass=glass):
            out = glass.copy()
            out[fr] = c
            return out
        res = (alb, h, size)
    else:
        raise ValueError(kind)
    _PAT[kind] = res
    return res


def _door_pattern(style, rng):
    """garage door 2.5 x 2.125 m, the whole door on 0..1: sectional (4 sections, a groove in each), up-and-over
    (vertical ribs, handle) or wood boards; a frame round it and a rubber seal at the bottom"""
    V, U = _grid()
    W, H = 2.5, 2.125
    x, y = U * W, V * H
    fr = (x < 0.045) | (x > W - 0.045) | (y > H - 0.045)
    seal = y < 0.02
    fine = _noise(TEX_N, rng, ((150, 1.0), (60, 0.4)))
    h = 0.0002 * fine
    f = 1 + 0.015 * fine
    extra = None
    if style == "sectional":
        sec = (H - 0.045) / 4
        fy = (y % sec) / sec
        joint = (np.minimum(fy, 1 - fy) * sec < 0.006) & (y > 0.05) & (y < H - 0.05)
        rib = np.abs(fy - 0.5) * sec < 0.004
        h = h - 0.006 * joint - 0.002 * rib + 0.0003 * _noise1(TEX_N, rng, 120)[:, None]
        f = f * np.where(joint, 0.75, 1.0) * np.where(rib, 0.92, 1.0)
    elif style == "updown":
        inner = (x > 0.09) & (x < W - 0.09) & (y > 0.09) & (y < H - 0.09)
        p = 0.11
        fx = ((x - 0.09) % p) / p
        rib = np.clip(np.minimum((fx - 0.1) / 0.15, (0.6 - fx) / 0.15), 0, 1) * inner
        h = h + 0.008 * rib - 0.003 * (~inner)
        f = f * (0.96 + 0.04 * rib) * np.where(inner, 1.0, 0.93)
        extra = ((np.abs(x - W / 2) < 0.09) & (np.abs(y - 1.0) < 0.025),
                 (np.abs(x - W / 2) < 0.012) & (np.abs(y - 1.07) < 0.012))
    else:                                                              # boards
        inner = (x > 0.08) & (x < W - 0.08) & (y > 0.08) & (y < H - 0.08)
        fx = (x % 0.1) / 0.1
        groove = (np.minimum(fx, 1 - fx) < 0.04) & inner
        grain = _noise1(TEX_N, rng, 140)[None, :] * (1 + 0.3 * _noise(TEX_N, rng, ((4, 1.0),)))
        var = rng.normal(0, 0.05, 30)[np.floor(x / 0.1).astype(int) % 30]
        h = h + 0.0004 * grain - 0.004 * groove - 0.004 * (~inner)
        f = (1 + 0.08 * grain + var) * np.where(groove, 0.6, 1.0) * np.where(inner, 1.0, 0.9)
        extra = ((np.abs(x - W / 2) < 0.09) & (np.abs(y - 1.0) < 0.025), np.zeros_like(fr))
    h = h + 0.004 * ~fr
    f = f * np.where(fr, 0.80, 1.0)

    def alb(c, f=f, seal=seal, extra=extra):
        out = np.asarray(c)[None, None, :] * f[..., None]
        out[seal] = (0.08, 0.08, 0.08)
        if extra is not None:
            out[extra[0]] = (0.10, 0.10, 0.11)
            out[extra[1]] = (0.60, 0.60, 0.58)
        return out
    return alb, h, (W, H)


def _image(name, rgb, non_color=False):
    img = bpy.data.images.get(name)
    if img is not None:
        return img
    hh, ww = rgb.shape[:2]
    px = np.ones((hh, ww, 4), np.float32)
    px[:, :, :3] = np.clip(rgb, 0, 1)
    img = bpy.data.images.new(name, ww, hh, alpha=False, is_data=non_color)   # (colour space first: setting it
    img.pixels.foreach_set(px.ravel())                                         #  later regenerates the image)
    img.pack()
    return img


def hexc(c):
    return "%02x%02x%02x" % tuple(int(round(min(max(v, 0), 1) * 255)) for v in c)


def material(kind, colour, rough=0.85, metal=0.0, textured=True):
    """material of a texture kind tinted with an sRGB colour (albedo + normal map), or a plain one; a kind cc0.py
    has photos for (render, brick, tiles, wood, paving ...) gets the photo material"""
    if textured and cc0.has(kind):
        return cc0.material(kind, colour, f"cc0_{kind}_{hexc(colour)}", _image)[0]
    name = f"garage_{kind}_{hexc(colour)}"
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    lc = lin(colour)
    m.diffuse_color = (*lc, 1.0)
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    nt = m.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        return m
    bsdf.inputs["Base Color"].default_value = (*lc, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if textured:
        alb, h, size = _pattern(kind)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = _image(f"garage_{kind}_{hexc(colour)}", alb(colour))
        tex.location = (-600, 200)
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if np.ptp(h) > 1e-6:
            nimg = bpy.data.images.get(f"garage_{kind}_normal") or \
                _image(f"garage_{kind}_normal", _normal(h, *size), non_color=True)
            ntex = nt.nodes.new("ShaderNodeTexImage")
            ntex.image = nimg
            ntex.location = (-600, -200)
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.location = (-300, -200)
            nt.links.new(ntex.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return m


# ----------------------------------------------------------------------------- shared materials (2026-12-08)
# One material per texture kind (and photo set), shared by every house: the colour is not baked into the image any
# more but stored on the mesh as the colour attribute TINT (linear RGB per face corner), and the material multiplies
# its texture by it. Before: one material + one image per kind AND colour (Westernstrasse test, 278 buildings:
# 1,489 materials, 1,551 images, 361 Mpx). SHARED = False brings back the old way.
SHARED = True
TINT = "tint"
HALF_LIN = 0.21404114                                   # sRGB 0.5 in linear: a texture holds the albedo at grey 0.5
# normal maps only where a surface is big enough to show them (roofs, walls, boards); doors, signs, awnings,
# shutters, basement windows, solar modules ... go without (2026-12-08: lighter)
NORMAL_KINDS = {"plaster", "plinth", "brick", "tiles", "gravel", "bitumen", "felt", "sheet", "boards", "wood"}
_TINT_PAT = {}


def _tint_pattern(kind):
    """the shared texture of a code-made kind: rgb = its albedo at grey 0.5, alpha = 1 where the colour multiplies
    it and 0 where a pixel keeps its own colour (glass, handles, joints) - or None when the kind is not a plain
    multiple of the colour (then the old per-colour material is used for it)"""
    if kind in _TINT_PAT:
        return _TINT_PAT[kind]
    alb = _pattern(kind)[0]
    half = np.asarray(alb((0.5, 0.5, 0.5)), float)
    tinted, fixed = np.ones(half.shape[:2], bool), np.ones(half.shape[:2], bool)
    for c in ((0.8, 0.3, 0.2), (0.15, 0.55, 0.9), (0.95, 0.93, 0.9)):
        c = np.asarray(c)
        x = np.asarray(alb(c), float)
        tinted &= np.abs(x - half * (c / 0.5)).max(-1) < 2e-3
        fixed &= np.abs(x - half).max(-1) < 2e-3
    odd = ~(tinted | fixed)
    if odd.mean() > 0.005:                              # (a pattern that mixes the colour in another way)
        _TINT_PAT[kind] = None
        return None
    rgba = np.ones(half.shape[:2] + (4,), np.float32)
    rgba[..., :3] = np.clip(half, 0, 1)
    rgba[..., 3] = tinted.astype(np.float32)            # odd pixels (< 0.5 %): keep their colour at grey 0.5
    _TINT_PAT[kind] = rgba
    return rgba


def _rgba_packed(name, rgba):
    """an RGBA image whose alpha is data (CHANNEL_PACKED: colour and alpha independent), packed"""
    img = bpy.data.images.get(name)
    if img is not None:
        return img
    h, w = rgba.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=True)
    img.alpha_mode = 'CHANNEL_PACKED'
    img.pixels.foreach_set(np.clip(rgba, 0, 1).astype(np.float32).ravel())
    img.pack()
    return img


def tint_nodes(nt, colour_socket, mask_socket=None, k=1.0 / HALF_LIN):
    """shader nodes: colour x tint attribute x k (where mask_socket = 1; elsewhere the colour as it is), clamped
    -> output socket"""
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = TINT
    vc.location = (-900, 500)
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
    mul.inputs[0].default_value = 1.0
    mul.location = (-650, 500)
    nt.links.new(colour_socket, mul.inputs[6])
    nt.links.new(vc.outputs["Color"], mul.inputs[7])
    sc = nt.nodes.new("ShaderNodeVectorMath")
    sc.operation = "SCALE"
    sc.inputs["Scale"].default_value = k
    sc.location = (-450, 500)
    nt.links.new(mul.outputs[2], sc.inputs[0])
    out = nt.nodes.new("ShaderNodeMix")
    out.data_type, out.blend_type = "RGBA", "MIX"
    out.clamp_result = True
    out.location = (-250, 500)
    if mask_socket is None:
        out.inputs[0].default_value = 1.0
    else:
        nt.links.new(mask_socket, out.inputs[0])
    nt.links.new(colour_socket, out.inputs[6])
    nt.links.new(sc.outputs["Vector"], out.inputs[7])
    return out.outputs[2]


def _new_material(name, kind):
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    m["kind"] = kind                                    # (weather.kind_of reads it)
    m["shared"] = 1
    return m, next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')


def _tag(rough, metal):
    return f"r{int(round(rough * 100)):02d}m{int(round(metal * 100)):02d}"


def plain_shared(kind, rough=0.85, metal=0.0):
    """a plain material whose colour is the tint attribute"""
    name = f"garage_{kind}_{_tag(rough, metal)}_plain"
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m, bsdf = _new_material(name, kind)
    nt = m.node_tree
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = TINT
    vc.location = (-400, 300)
    nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    m.diffuse_color = (0.6, 0.6, 0.6, 1.0)
    return m


def textured_shared(kind, rough=0.85, metal=0.0):
    """a code-made texture kind as one material for all colours (texture at grey 0.5 x tint), or None"""
    rgba = _tint_pattern(kind)
    if rgba is None:
        return None
    name = f"garage_{kind}_{_tag(rough, metal)}_tint"
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m, bsdf = _new_material(name, kind)
    nt = m.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = _rgba_packed(f"garage_{kind}_tint", rgba)
    tex.location = (-1150, 300)
    nt.links.new(tint_nodes(nt, tex.outputs["Color"], tex.outputs["Alpha"]), bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    alb, h, size = _pattern(kind)
    if kind in NORMAL_KINDS and np.ptp(h) > 1e-6:
        nimg = bpy.data.images.get(f"garage_{kind}_normal") or \
            _image(f"garage_{kind}_normal", _normal(h, *size), non_color=True)
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = nimg
        ntex.location = (-600, -200)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.location = (-300, -200)
        nt.links.new(ntex.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    m.diffuse_color = (0.6, 0.6, 0.6, 1.0)
    return m


def shared_material(kind, colour, rough=0.85, metal=0.0, textured=True):
    """-> (material, tinted): the shared material of kind (photo set chosen by the colour, as before) and whether
    the colour goes into the tint attribute; (the old per-colour material, False) when the kind cannot share"""
    if not textured:
        return plain_shared(kind, rough, metal), True
    if cc0.has(kind):
        return cc0.shared_material(kind, colour, _image), True
    m = textured_shared(kind, rough, metal)
    if m is not None:
        return m, True
    return material(kind, colour, rough, metal, textured), False


def is_brick(c):
    """a house colour that is brick (Klinker): darker and warm"""
    return c is not None and float(np.asarray(c) @ (0.2126, 0.7152, 0.0722)) < 0.52 and c[0] - c[2] > 0.05


# ----------------------------------------------------------------------------- mesh building

class Builder:
    def __init__(self):
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new("UVMap")
        # mat() hands out a "virtual" index per (kind, colour): the faces carry it until to_mesh(), which turns it
        # into the real (shared) material slot and writes the colour into the tint attribute
        self.mats, self.slot, self.mi = [], {}, {}      # real materials (slots) / slot by name / key -> virtual
        self.vreal, self.vcol, self.uvk, self.uvx = [], [], [], []
        self.cc = None                          # colours of their own at every corner (corner_colours)
        self.kind_map = {}                      # e.g. {"brick": "brick.Bricks082A"}: the house's own brick / stone

    def _slot(self, m):
        if m.name not in self.slot:
            self.slot[m.name] = len(self.mats)
            self.mats.append(m)
        return self.slot[m.name]

    def mat(self, kind, colour, rough=0.85, metal=0.0, textured=True, material_=None, tint=None, uvx=None):
        """material index (one per kind and colour); material_: a ready bpy material (key: its name), tint: the
        colour it multiplies by (shared materials), uvx: (u0, v0, su, sv) a face's 0..1 UVs are mapped into (atlas)"""
        kind = self.kind_map.get(kind, kind)
        key = (kind, hexc(colour), textured) if material_ is None else \
            ("bpy", material_.name, None if tint is None else hexc(tint), uvx)
        if key not in self.mi:
            self.mi[key] = len(self.vreal)
            col, uvk = None, (1.0, 1.0)
            if material_ is not None:
                m, col = material_, tint
            else:
                if SHARED:
                    m, tinted = shared_material(kind, colour, rough, metal, textured)
                    col = colour if tinted else None
                else:
                    m = material(kind, colour, rough, metal, textured) if textured else \
                        plain(f"garage_{kind}_{hexc(colour)}_plain", colour, rough, metal)
                size = cc0.variant(kind, colour)[1] if textured and cc0.has(kind) else (2.0, 2.0)
                uvk = (2.0 / size[0], 2.0 / size[1])                   # uv in metres / 2 -> per texture
            self.vreal.append(self._slot(m))
            self.vcol.append(lin(col) if col is not None else (1.0, 1.0, 1.0))
            self.uvk.append(uvk)
            self.uvx.append(uvx)
        return self.mi[key]

    def corner_colours(self, f, cols):
        """a face whose corners each have their own colour (sRGB, in the order of its loops), blended over the face - in
        the tint attribute, instead of the material's one colour (a flat roof's patches)"""
        if self.cc is None:
            self.cc = self.bm.loops.layers.float_color.new("corner_colours")
            self.uv = self.bm.loops.layers.uv["UVMap"]
        for lp, c in zip(f.loops, cols):
            lp[self.cc] = (*lin(c), 2.0)                               # (2: set - an untouched corner is white with 1)

    def to_mesh(self, me):
        """the mesh: virtual indices -> real material slots, the colours into the tint attribute (per face corner,
        stored as 8-bit sRGB - .color takes linear values; white where a material does not use it)"""
        self.bm.to_mesh(me)
        n = len(me.polygons)
        if n:
            vi = np.empty(n, np.int32)
            me.polygons.foreach_get("material_index", vi)
            lt = np.empty(n, np.int32)
            me.polygons.foreach_get("loop_total", lt)
            ls = np.empty(n, np.int32)
            me.polygons.foreach_get("loop_start", ls)
            me.polygons.foreach_set("material_index", np.asarray(self.vreal, np.int32)[vi])
            cols = np.ones((len(self.vcol), 4), np.float32)
            cols[:, :3] = np.asarray(self.vcol, np.float32)
            per_loop = np.empty((len(me.loops), 4), np.float32)
            order = np.argsort(ls)
            per_loop[:] = np.repeat(cols[vi[order]], lt[order], axis=0)
            if self.cc is not None:
                own = np.empty((len(me.loops), 4), np.float32)
                me.attributes["corner_colours"].data.foreach_get("color", own.ravel())
                set_ = own[:, 3] > 1.5
                per_loop[set_, :3] = own[set_, :3]
                me.attributes.remove(me.attributes["corner_colours"])
            attr = me.color_attributes.new(TINT, 'BYTE_COLOR', 'CORNER')  # (8-bit sRGB: 4 bytes a corner, not 16)
            attr.data.foreach_set("color", per_loop.ravel())
            me.color_attributes.active_color = attr
            me.color_attributes.render_color_index = me.color_attributes.active_color_index
        for m in self.mats:
            me.materials.append(m)

    def face(self, pts, mat, want=None, uv=None, metric=None):
        """a face; want: the direction it must face (the points are turned round if needed); uv: per point,
        else metres / 2 (top view for flat faces, along the wall for upright ones); uv in metres / 2 (metric:
        default when uv is not given) is scaled to the material's texture size (photo materials)"""
        P = np.asarray(pts, float)
        keep = [0] + [i for i in range(1, len(P)) if np.linalg.norm(P[i] - P[i - 1]) > 1e-4]
        if len(keep) > 1 and np.linalg.norm(P[keep[-1]] - P[0]) < 1e-4:
            keep.pop()
        P = P[keep]
        if uv is not None:
            uv = [uv[i] for i in keep]
        if len(P) < 3:
            return None
        n = newell(P)
        ln = float(np.linalg.norm(n))
        if ln < 1e-7:
            return None
        n /= ln
        if want is not None and float(n @ np.asarray(want, float)) < 0:
            P, n = P[::-1], -n
            if uv is not None:
                uv = uv[::-1]
        if uv is None:
            metric = True if metric is None else metric
            if abs(n[2]) > 0.75:
                uv = P[:, :2] * 0.5
            else:
                s = unit(np.array([-n[1], n[0], 0.0]))
                uv = np.stack([P @ s * 0.5, P[:, 2] * 0.5], 1)
        if metric and mat < len(self.uvk) and self.uvk[mat] != (1.0, 1.0):
            ku, kv = self.uvk[mat]
            uv = [(float(t[0]) * ku, float(t[1]) * kv) for t in uv]
        if mat < len(self.uvx) and self.uvx[mat] is not None:          # into an atlas cell (window frames)
            u0, v0, su, sv = self.uvx[mat]
            uv = [(u0 + float(t[0]) * su, v0 + float(t[1]) * sv) for t in uv]
        try:
            f = self.bm.faces.new([self.bm.verts.new(tuple(map(float, p))) for p in P])
        except ValueError:
            return None
        f.material_index = mat
        for lp, t in zip(f.loops, uv):
            lp[self.uv].uv = (float(t[0]), float(t[1]))
        return f

    def tube(self, p0, p1, section, mat, side=None, caps=False):
        """a bar / pipe from p0 to p1; section: [(s, t)] counter-clockwise round the axis (s: across, t: up)"""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        a = p1 - p0
        L = float(np.linalg.norm(a))
        if L < 1e-4:
            return
        a /= L
        s = np.cross(a, Z) if side is None else np.asarray(side, float)
        s = s - (s @ a) * a
        if np.linalg.norm(s) < 1e-6:
            s = np.array([1.0, 0.0, 0.0]) - a[0] * a
        s = unit(s)
        t = np.cross(s, a)
        if abs(a[2]) < 0.99 and t[2] < 0:
            s, t = -s, -t
        r0 = [p0 + s * x + t * y for x, y in section]
        r1 = [p1 + s * x + t * y for x, y in section]
        cs, ct = np.mean([q[0] for q in section]), np.mean([q[1] for q in section])
        per = 0.0
        for i in range(len(section)):
            j = (i + 1) % len(section)
            w = math.hypot(section[j][0] - section[i][0], section[j][1] - section[i][1])
            mid = s * ((section[i][0] + section[j][0]) / 2 - cs) + t * ((section[i][1] + section[j][1]) / 2 - ct)
            self.face([r0[i], r0[j], r1[j], r1[i]], mat, want=mid, metric=True,
                      uv=[(0, per * 0.5), (0, (per + w) * 0.5), (L * 0.5, (per + w) * 0.5), (L * 0.5, per * 0.5)])
            per += w
        if caps:
            self.face(r0, mat, want=-a)
            self.face(r1, mat, want=a)

    def box(self, c, ex, ey, ez, mat, skip=()):
        """a box round c with half-extent vectors ex, ey, ez; skip: faces left out, as (axis 0..2, +1 / -1)"""
        c = np.asarray(c, float)
        E = [np.asarray(e, float) for e in (ex, ey, ez)]
        for k in range(3):
            for sg in (1, -1):
                if (k, sg) in skip:
                    continue
                e1, e2 = E[(k + 1) % 3], E[(k + 2) % 3]
                cc = c + sg * E[k]
                self.face([cc - e1 - e2, cc + e1 - e2, cc + e1 + e2, cc - e1 + e2], mat, want=sg * E[k])


def plain(name, colour, rough=0.85, metal=0.0):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    lc = lin(colour)
    m.diffuse_color = (*lc, 1.0)
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    bsdf = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*lc, 1.0)
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metal
    return m


def round_section(r, k=8):
    return [(r * math.cos(2 * math.pi * i / k), r * math.sin(2 * math.pi * i / k)) for i in range(k)]


def rect_section(w, h, hang=False):
    lo, hi = (-h, 0.0) if hang else (-h / 2, h / 2)
    return [(-w / 2, lo), (w / 2, lo), (w / 2, hi), (-w / 2, hi)]


# ----------------------------------------------------------------------------- pieces

def wall_top(a, b, roof, flat_z, step=0.25):
    """roof height along the wall a-b, simplified: [(t, z)] with t 0..1"""
    e = b - a
    L = float(np.hypot(*e))
    if L < 1e-6:
        return [(0.0, flat_z), (1.0, flat_z)]
    nin = np.array([-e[1], e[0]]) / L                                  # left of a->b = inside (ring is ccw)
    n = max(2, int(L / step) + 1)
    pts = []
    for t in np.linspace(0, 1, n):                                      # the lower of: on the wall line, 5 cm in
        zs = [roof.z(q[0], q[1]) for q in (a + e * t, a + e * t + nin * 0.05)] if roof else []
        zs = [z for z in zs if z is not None]
        pts.append((float(t), min(zs) if zs else flat_z))
    keep = [pts[0]]                                                     # drop points on a straight run
    for i in range(1, len(pts) - 1):
        (t0, z0), (t1, z1), (t2, z2) = keep[-1], pts[i], pts[i + 1]
        if abs(z1 - (z0 + (z2 - z0) * (t1 - t0) / max(t2 - t0, 1e-9))) > 0.02:
            keep.append(pts[i])
    keep.append(pts[-1])
    return keep


def zprof(prof, t):
    return float(np.interp(t, [p[0] for p in prof], [p[1] for p in prof]))


def prof_min(prof, t0, t1):
    return min([zprof(prof, t0), zprof(prof, t1)] + [z for t, z in prof if t0 < t < t1])


class Edge:
    """one wall of the ring: a -> b (outside on the right)"""
    def __init__(self, a, b):
        self.a, self.b = np.asarray(a, float), np.asarray(b, float)
        self.e = self.b - self.a
        self.L = float(np.hypot(*self.e))
        self.u = np.array([self.e[0], self.e[1], 0.0]) / max(self.L, 1e-9)
        self.nout = np.array([self.e[1], -self.e[0], 0.0]) / max(self.L, 1e-9)

    def P(self, t, z, out=0.0):
        return np.array([self.a[0] + self.e[0] * t + self.nout[0] * out,
                         self.a[1] + self.e[1] * t + self.nout[1] * out, z])


def build_wall(B, ed, zb, prof, openings, mat):
    """the wall from zb up to the profile, with rectangular openings (t0, t1, z0, z1) cut out"""
    cuts = sorted({0.0, 1.0} | {min(max(o[k], 0.0), 1.0) for o in openings for k in (0, 1)})
    for s, f in zip(cuts[:-1], cuts[1:]):
        if f - s < 1e-4:
            continue
        ops = sorted((o for o in openings if o[0] <= s + 1e-6 and f <= o[1] + 1e-6), key=lambda o: o[2])
        pieces, z = [], zb
        for o in ops:                                                  # wall between openings above each other
            if o[2] > z + 0.01:
                pieces.append((z, o[2]))
            z = max(z, o[3])
        pieces.append((z, None))
        for zlo, ztop in pieces:
            if ztop is None:
                inner = [(t, z) for t, z in prof if s + 1e-6 < t < f - 1e-6]
                top = [(f, zprof(prof, f))] + inner[::-1] + [(s, zprof(prof, s))]
                if max(z for _, z in top) < zlo + 0.02:
                    continue
                top = [(t, max(z, zlo + 0.01)) for t, z in top]
            else:
                top = [(f, ztop), (s, ztop)]
            B.face([ed.P(s, zlo), ed.P(f, zlo)] + [ed.P(t, z) for t, z in top], mat, want=ed.nout)


def build_opening(B, ed, o, depth, zb, wall_mat, panel_mat, sill_mat=None):
    """the reveals of an opening and its door / window set depth into the wall"""
    t0, t1, z0, z1 = o
    d = -ed.nout * depth
    p00, p10, p11, p01 = ed.P(t0, z0), ed.P(t1, z0), ed.P(t1, z1), ed.P(t0, z1)
    B.face([p00, p01, p01 + d, p00 + d], wall_mat, want=ed.u)
    B.face([p10, p11, p11 + d, p10 + d], wall_mat, want=-ed.u)
    B.face([p01, p11, p11 + d, p01 + d], wall_mat, want=-Z)
    if z0 > zb + 0.01:
        B.face([p00, p10, p10 + d, p00 + d], wall_mat, want=Z)
        if sill_mat is not None:                                       # a window sill outside
            c = (p00 + p10) / 2 + ed.nout * 0.035 - Z * 0.02
            B.box(c, ed.u * ((t1 - t0) * ed.L / 2 + 0.03), ed.nout * 0.045, Z * 0.02, sill_mat, skip=((1, -1),))
    B.face([p00 + d, p10 + d, p11 + d, p01 + d], panel_mat, want=ed.nout, uv=[(0, 0), (1, 0), (1, 1), (0, 1)])


def build_plinth(B, Q, edges, shared, ground_open, zg, mat, h=PLINTH_H, out=PLINTH_OUT, holes=None, tops=None):
    """a darker base strip, out in front of the wall, broken where a door reaches the ground; holes: {wall:
    [(t0, t1, z0, z1)]} - basement windows in it (their reveals through the strip are the hole's sides); tops: {wall:
    z} a lower top there (a slope: the wall over the lower ground has a storey of its own above the plinth)"""
    n = len(Q)
    O = offset_ring(Q, [0.0 if shared[i] else out for i in range(n)])
    zlo, zhi0 = zg - 0.15, zg + h
    for i, ed in enumerate(edges):
        if shared[i]:
            continue
        zhi = min(zhi0, tops[i]) if tops and i in tops else zhi0
        spans, s = [], 0.0
        for t0, t1 in sorted(ground_open.get(i, [])):
            if t0 > s:
                spans.append((s, t0))
            s = max(s, t1)
        if s < 1:
            spans.append((s, 1.0))
        for s, f in spans:
            pa = np.array([*O[i], 0.0]) if s == 0 else ed.P(s, 0.0, out)
            pb = np.array([*O[(i + 1) % n], 0.0]) if f == 1 else ed.P(f, 0.0, out)
            wa, wb = ed.P(s, 0.0), ed.P(f, 0.0)
            at = lambda p, z: np.array([p[0], p[1], z])
            cur = pa
            for h0, h1, hz0, hz1 in sorted(q for q in (holes or {}).get(i, []) if q[0] > s + 1e-6 and q[1] < f - 1e-6):
                p0, p1 = ed.P(h0, 0.0, out), ed.P(h1, 0.0, out)
                w0, w1 = ed.P(h0, 0.0), ed.P(h1, 0.0)
                za, zb = max(hz0, zlo), min(hz1, zhi)
                B.face([at(cur, zlo), at(p0, zlo), at(p0, zhi), at(cur, zhi)], mat, want=ed.nout)
                if za > zlo + 1e-3:
                    B.face([at(p0, zlo), at(p1, zlo), at(p1, za), at(p0, za)], mat, want=ed.nout)
                    B.face([at(w0, za), at(w1, za), at(p1, za), at(p0, za)], mat, want=Z)
                if zb < zhi - 1e-3:
                    B.face([at(p0, zb), at(p1, zb), at(p1, zhi), at(p0, zhi)], mat, want=ed.nout)
                    B.face([at(w0, zb), at(w1, zb), at(p1, zb), at(p0, zb)], mat, want=-Z)
                B.face([at(w0, za), at(p0, za), at(p0, zb), at(w0, zb)], mat, want=ed.u)
                B.face([at(w1, za), at(p1, za), at(p1, zb), at(w1, zb)], mat, want=-ed.u)
                cur = p1
            B.face([at(cur, zlo), at(pb, zlo), at(pb, zhi), at(cur, zhi)], mat, want=ed.nout)
            B.face([at(wa, zhi), at(wb, zhi), at(pb, zhi), at(pa, zhi)], mat, want=Z)
            if s > 0:
                B.face([at(wa, zlo), at(pa, zlo), at(pa, zhi), at(wa, zhi)], mat, want=-ed.u)
            if f < 1:
                B.face([at(wb, zlo), at(pb, zlo), at(pb, zhi), at(wb, zhi)], mat, want=ed.u)


def fill(B, P, mat, want=Z):
    """a polygon (ring of 3D points, no repeat) as triangles: constrained Delaunay in plan (mathutils), so a long
    jagged outline cannot fold over itself - bmesh's n-gon fill folded 237 of 736 inner-city flat roofs (black
    patches seen from above, 2026-12-08); z from the ring's points (a point the CDT adds: the nearest one's z)
    -> number of triangles"""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    P = np.asarray(P, float)
    n = len(P)
    if n < 3:
        return 0
    if n <= 4:
        return int(B.face(P, mat, want=want) is not None)
    vo, _, fo, vorig, _, _ = delaunay_2d_cdt([Vector((float(x), float(y))) for x, y in P[:, :2]],
                                             [(i, (i + 1) % n) for i in range(n)], [list(range(n))], 1, 1e-5)
    zs = []
    for k, v in enumerate(vo):
        if vorig[k]:
            zs.append(float(P[vorig[k][0], 2]))
        else:
            zs.append(float(P[int(np.argmin(np.hypot(P[:, 0] - v.x, P[:, 1] - v.y))), 2]))
    cnt = 0
    for F in fo:
        if len(F) < 3:
            continue
        f = B.face([(vo[i].x, vo[i].y, zs[i]) for i in F], mat, want=want)
        if f is not None:
            f.normal_update()                                          # weather.assign finds the roof chart by it
            cnt += 1
    return cnt


def fill_colours(B, P, mat, colour_at, size=4.0):
    """fill() for a level roof with points every size m in it, each corner coloured by colour_at(x, y) -> sRGB: the
    patches a real flat roof has (membranes, gravel, moss, repairs) for ~2 triangles per size x size m
    -> number of triangles"""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    P = np.asarray(P, float)
    n = len(P)
    k = max(range(n), key=lambda i: float(np.hypot(*(P[(i + 1) % n] - P[i])[:2])))
    u = unit((P[(k + 1) % n] - P[k])[:2])
    v = np.array([-u[1], u[0]])
    A, Bv = P[:, :2] @ u, P[:, :2] @ v
    pts = [Vector((float(x), float(y))) for x, y in P[:, :2]]
    for a in np.arange(A.min() + size / 2, A.max(), size):
        for b in np.arange(Bv.min() + size / 2, Bv.max(), size):
            q = u * a + v * b
            if inside(q[0], q[1], P[:, :2]) and edge_dist(q[0], q[1], P[:, :2]) > 0.3 * size:
                pts.append(Vector((float(q[0]), float(q[1]))))
    vo, _, fo, _, _, _ = delaunay_2d_cdt(pts, [(i, (i + 1) % n) for i in range(n)], [list(range(n))], 1, 1e-5)
    z = float(np.median(P[:, 2]))
    col = [colour_at(p.x, p.y) for p in vo]
    at = {(round(p.x, 3), round(p.y, 3)): c for p, c in zip(vo, col)}
    cnt = 0
    for F in fo:
        if len(F) < 3:
            continue
        f = B.face([(vo[i].x, vo[i].y, z) for i in F], mat, want=Z)
        if f is not None:
            f.normal_update()
            B.corner_colours(f, [at.get((round(lp.vert.co.x, 3), round(lp.vert.co.y, 3)), col[F[0]]) for lp in f.loops])
            cnt += 1
    return cnt


def build_flat_roof(B, Q, zt, shared, roof_mat, cap_mat, parapet=None, inner_mat=None, colour_at=None, size=4.0):
    """parapet with a metal cap and the roof 12 cm (parapet) lower inside it; inner_mat: the parapet's inside
    (default: the roof's); colour_at(x, y): the roof's colour from place to place (fill_colours)"""
    PARAPET_ = PARAPET if parapet is None else parapet
    n = len(Q)
    O = offset_ring(Q, [0.0 if shared[i] else CAP_OUT for i in range(n)])
    I = offset_ring(Q, [-CAP_IN] * n)
    at = lambda p, z: np.array([p[0], p[1], z])
    for i in range(n):
        j = (i + 1) % n
        ed = Edge(Q[i], Q[j])
        B.face([at(O[i], zt[i]), at(O[j], zt[j]), at(I[j], zt[j]), at(I[i], zt[i])], cap_mat, want=Z)
        if not shared[i]:
            B.face([at(O[i], zt[i]), at(O[j], zt[j]), at(O[j], zt[j] - CAP_SKIRT), at(O[i], zt[i] - CAP_SKIRT)],
                   cap_mat, want=ed.nout)
        B.face([at(I[i], zt[i]), at(I[j], zt[j]), at(I[j], zt[j] - PARAPET_), at(I[i], zt[i] - PARAPET_)],
               roof_mat if inner_mat is None else inner_mat, want=-ed.nout)
    ring_ = [at(Q[i], zt[i] - PARAPET_) for i in range(n)]
    if colour_at is not None and np.ptp(np.asarray(zt, float)) < 0.05:
        try:
            if fill_colours(B, ring_, roof_mat, colour_at, size):
                return
        except (ValueError, RuntimeError):
            pass
    fill(B, ring_, roof_mat)                                           # the roof surface: on the wall ring (its
    #                                                                     edge hides under the cap; the inner ring
    #                                                                     crosses itself where an edge is shorter
    #                                                                     than the cap)


def build_slab_roof(B, roof, Q, shared, over_eaves, over_verge, thick, top_mat, fascia_mat, soffit_mat,
                    ridge_mat=None, gutter_mat=None):
    """the LoD2 roof faces as a slab: overhang at eaves / gables (none along a shared wall), a fascia round the
    edge, the soffit under it, ridge tiles on ridges and hips, gutters on the eaves.
    top_mat(slope_deg) -> material index. Returns the eaves: [(E0, E1, nout)]"""
    n = len(Q)
    ring_edges = [Edge(Q[i], Q[(i + 1) % n]) for i in range(n)]
    shared_segs = [(Q[i], Q[(i + 1) % n]) for i in range(n) if shared[i]]
    polys = roof.p
    info = []
    for k, (P, nk, dk) in enumerate(polys):
        m_ = len(P)
        cz = float(P[:, 2].mean())
        kinds, ds, partner = [], [], []
        for i in range(m_):
            a, b = P[i], P[(i + 1) % m_]
            pr = None
            for m2, (P2, _, _) in enumerate(polys):
                if m2 == k:
                    continue
                for j in range(len(P2)):
                    c, d = P2[j], P2[(j + 1) % len(P2)]
                    if (np.linalg.norm(a - d) < 0.08 and np.linalg.norm(b - c) < 0.08) or \
                            (np.linalg.norm(a - c) < 0.08 and np.linalg.norm(b - d) < 0.08):
                        pr = (m2, j)
                        break
                if pr:
                    break
            mid = (a + b) / 2
            ln = float(np.linalg.norm(b - a))
            outer = pr is None and min(seg_dist(mid, e.a, e.b) for e in ring_edges) < 0.3
            if not outer:
                kd, d = "inner", 0.0
            elif any(seg_dist(mid, s0, s1) < 0.4 for s0, s1 in shared_segs):
                kd, d = "wall", 0.0
            elif abs(b[2] - a[2]) < 0.2 * ln and mid[2] < cz - 0.05 and nk[2] < 0.99:
                kd, d = "eaves", over_eaves
            else:
                kd, d = "verge", over_verge
            kinds.append(kd)
            ds.append(d)
            partner.append(pr)
        Q2 = offset_ring(P[:, :2], ds)
        T = np.array([[q[0], q[1], (dk - nk[0] * q[0] - nk[1] * q[1]) / nk[2]] for q in Q2])
        info.append((P, nk, kinds, partner, T))
    eaves = []
    for k, (P, nk, kinds, partner, T) in enumerate(info):
        slope = math.degrees(math.acos(min(1.0, nk[2])))
        if nk[2] < 0.99:
            s = unit(np.cross(Z, nk))
            t = np.cross(nk, s)
            v0 = float((T @ t).min())
            uv = [(float(p @ s) * 0.5, (float(p @ t) - v0) * 0.5) for p in T]
        else:
            uv = None
        B.face(T, top_mat(slope), want=Z, uv=uv, metric=True)
        B.face(T - Z * thick, soffit_mat, want=-Z)
        m_ = len(T)
        for i in range(m_):
            j = (i + 1) % m_
            if kinds[i] == "inner":
                continue
            ea, eb = T[i], T[j]
            nh = unit(np.array([eb[1] - ea[1], -(eb[0] - ea[0]), 0.0]))
            end_mat = ridge_mat if kinds[i] == "wall" and ridge_mat is not None else fascia_mat
            B.face([ea, eb, eb - Z * thick, ea - Z * thick], end_mat, want=nh)   # (at a neighbour: flashing,
                                                                                # not a white line over the roof)
            if kinds[i] == "eaves" and slope >= 8 and float(np.linalg.norm(eb - ea)) > 1.0:
                eaves.append((ea, eb, nh))
                if gutter_mat is not None:
                    uu = unit(eb - ea)
                    zg_ = (ea[2] + eb[2]) / 2
                    c = (ea + eb) / 2 + nh * 0.065
                    c[2] = zg_ - 0.085
                    B.box(c, uu * (np.linalg.norm(eb - ea) / 2 - 0.01), nh * 0.06, Z * 0.055, gutter_mat,
                          skip=((1, -1),))
        if ridge_mat is None:
            continue
        for i in range(m_):                                            # ridge / hip tiles, once per pair
            pr = partner[i]
            if pr is None or pr[0] < k:
                continue
            P2, n2, _, _, _ = info[pr[0]]
            a, b = P[i], P[(i + 1) % m_]
            dirv = unit(b - a)
            sk = unit(np.cross(nk, dirv))
            mid = (a + b) / 2
            q = mid + sk * 0.3
            zk = (polys[k][2] - nk[0] * q[0] - nk[1] * q[1]) / nk[2]
            zm = (polys[pr[0]][2] - n2[0] * q[0] - n2[1] * q[1]) / n2[2]
            if zm < zk + 0.01 or float(np.linalg.norm(b - a)) < 0.5:
                continue                                               # a valley, or too short
            sm = unit(np.cross(n2, -dirv))
            nav = unit(nk + n2)
            R0, R1 = T[i], T[(i + 1) % m_]
            top0, top1 = R0 + nav * 0.06, R1 + nav * 0.06
            a0, a1 = R0 + sk * 0.13 + nk * 0.012, R1 + sk * 0.13 + nk * 0.012
            b0, b1 = R0 + sm * 0.13 + n2 * 0.012, R1 + sm * 0.13 + n2 * 0.012
            B.face([a0, a1, top1, top0], ridge_mat, want=unit(nk + nav))
            B.face([b0, b1, top1, top0], ridge_mat, want=unit(n2 + nav))
            B.face([a0, top0, b0], ridge_mat, want=-dirv)
            B.face([a1, top1, b1], ridge_mat, want=dirv)
    return eaves


def build_downpipe(B, top_plan, wall_plan, z_top, zg, mat, side):
    """a round downpipe: down from top_plan (under a gutter), a bend back to the wall, down to the ground"""
    sec = round_section(0.042)
    p0 = np.array([top_plan[0], top_plan[1], z_top])
    p1 = p0 - Z * 0.12
    off = float(np.hypot(*(np.asarray(top_plan[:2]) - np.asarray(wall_plan[:2]))))
    p2 = np.array([wall_plan[0], wall_plan[1], p1[2] - max(off, 0.05)])
    p3 = np.array([wall_plan[0], wall_plan[1], zg - 0.05])
    if off > 0.03:
        B.tube(p0, p1, sec, mat, side=side)
        B.tube(p1, p2, sec, mat, side=side)
    else:
        p2 = p0
    B.tube(p2, p3, sec, mat, side=side)


# ----------------------------------------------------------------------------- the whole set

def build(items, origin, house_colours, into, seed=0):
    """items: [{"osm", "kind", "ring" (UTM), "zg", "height", "roof_polys" (UTM, DHHN) or None, "door_dir" (unit
    vector to the street or None), "shared" [(a, b) shared wall segments, UTM], "house" (neighbour osm or None)}]
    -> (object, report)"""
    E0, N0, H0 = origin
    B = Builder()
    rep = {"walls": 0, "doors": 0, "carports": 0, "lod2_shape": 0, "box": 0, "roofs": {}, "side_doors": 0,
           "windows": 0, "downpipes": 0, "gutters": 0, "failed": 0}

    # ---- local rings, walls shared with houses and with each other (a garage court shares style and colour)
    loc = []
    for it in items:
        ring = clean_ring(ring_ccw([(x - E0, y - N0) for x, y in it["ring"][:-1]]))
        loc.append(np.array(ring, float) if len(ring) >= 3 else None)
    bbox = [None if Q is None else (Q.min(0) - 0.5, Q.max(0) + 0.5) for Q in loc]
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    shared_all = []
    for k, (it, Q) in enumerate(zip(items, loc)):
        if Q is None:
            shared_all.append(None)
            continue
        n = len(Q)
        segs = [(np.array(s0, float) - (E0, N0), np.array(s1, float) - (E0, N0)) for s0, s1 in it.get("shared", [])]
        sh = []
        for i in range(n):
            mid = (Q[i] + Q[(i + 1) % n]) / 2
            s_ = any(seg_dist(mid, s0, s1) < 0.4 for s0, s1 in segs)
            for m2, Q2 in enumerate(loc):
                if m2 == k or Q2 is None or (mid < bbox[m2][0]).any() or (mid > bbox[m2][1]).any():
                    continue
                if min(seg_dist(mid, Q2[j], Q2[(j + 1) % len(Q2)]) for j in range(len(Q2))) < 0.4:
                    s_ = True
                    parent[find(k)] = find(m2)
            sh.append(s_)
        shared_all.append(sh)
    group = {}
    for k, it in enumerate(items):
        group.setdefault(find(k), []).append(it["osm"])
    group_key = {k: min(group[find(k)]) for k in range(len(items))}

    for k, it in enumerate(items):
        Q = loc[k]
        if Q is None:
            continue
        try:
            one(B, it, Q, shared_all[k], group_key[k], origin, house_colours, seed, rep)
        except Exception as ex:                                         # noqa: BLE001  (one odd shape: skip it)
            rep["failed"] += 1
            print(f"  garage {it.get('osm')}: {ex}")
    me = bpy.data.meshes.new("garages")
    B.to_mesh(me)
    B.bm.free()
    rep["triangles"] = sum(len(p.vertices) - 2 for p in me.polygons)
    ob = bpy.data.objects.new("garages, carports, sheds (LoD2 shape)", me)
    into.objects.link(ob)
    return ob, rep


def one(B, it, Q, shared, gkey, origin, house_colours, seed, rep):
    E0, N0, H0 = origin
    n = len(Q)
    zg = it["zg"] - H0
    roof = Roof([[(x - E0, y - N0, z - H0) for x, y, z in p] for p in (it.get("roof_polys") or [])])
    kind = it["kind"]
    style = "carport" if kind in ("carport", "roof") else ("garage" if kind in ("garage", "garages") else "shed")
    flat_z = zg + (it.get("height") or (2.3 if style == "carport" else 2.6))
    rep["lod2_shape" if roof else "box"] += 1
    pitched = bool(roof) and roof.pitched()
    rep["roofs"]["pitched" if pitched else "flat"] = rep["roofs"].get("pitched" if pitched else "flat", 0) + 1
    rnd = np.random.default_rng(stable(gkey, seed) % (2 ** 32))
    rnd_own = np.random.default_rng(stable(it["osm"], seed, "own") % (2 ** 32))
    hc = house_colours.get(it.get("house")) if it.get("house") else None
    wall_c = tuple(hc[0]) if hc else PLASTER[int(rnd.integers(len(PLASTER)))]
    tiles_c = tuple(hc[1]) if hc and hc[1] else TILES[int(rnd.integers(len(TILES)))]
    edges = [Edge(Q[i], Q[(i + 1) % n]) for i in range(n)]
    cen = Q.mean(0)
    sd = np.asarray(it["door_dir"], float) if it.get("door_dir") is not None else None

    if not roof:                                                       # no LoD2: a flat roof at the OSM height
        roof = Roof([[(q[0], q[1], flat_z) for q in Q]])

    def zr(p):
        z = roof.z(p[0], p[1])
        return flat_z if z is None else z

    zinc = B.mat("zinc", ZINC, 0.45, 0.6, textured=False)
    if style == "carport":
        rep["carports"] += 1
        fascia_c = WHITE if rnd.random() < 0.4 else WOOD
        wood = B.mat("wood", WOOD, 0.75)
        fascia = B.mat("wood", fascia_c, 0.75) if fascia_c is WOOD else B.mat("plaster", WHITE, 0.6)
        sheet = B.mat("sheet", SHEET, 0.45, 0.5)
        tiles = B.mat("tiles", tiles_c, 0.75)
        T = 0.16
        build_slab_roof(B, roof, Q, shared, 0.15, 0.15, T, lambda s: tiles if s >= 8 else sheet, fascia, wood,
                        ridge_mat=B.mat("ridge", tuple(np.asarray(tiles_c) * 0.85), 0.75, textured=False),
                        gutter_mat=zinc if pitched else None)
        I = offset_ring(Q, [-0.15] * n)
        beam = rect_section(0.12, 0.20, hang=True)
        post = rect_section(0.12, 0.12)
        for i in range(n):                                             # beams (on a house wall too)
            j = (i + 1) % n
            p0 = np.array([I[i][0], I[i][1], zr(I[i]) - T])
            p1 = np.array([I[j][0], I[j][1], zr(I[j]) - T])
            B.tube(p0, p1, beam, wood, caps=True)
        spots = []
        for i in range(n):                                             # posts: corners + every <= 3 m
            if not (shared[i] and shared[i - 1]):
                spots.append((I[i], edges[i].u))
            if not shared[i]:
                j = (i + 1) % n
                L = float(np.hypot(*(I[j] - I[i])))
                k_ = int(math.ceil(L / 3.0))
                for m_ in range(1, k_):
                    spots.append((I[i] + (I[j] - I[i]) * m_ / k_, edges[i].u))
        for p, u in spots:
            B.tube(np.array([p[0], p[1], zg - 0.05]), np.array([p[0], p[1], zr(p) - T - 0.19]), post, wood, side=u)
        return

    # ---- walls with their openings
    shed = style == "shed"
    brick = (not shed) and hc is not None and is_brick(wall_c)
    if shed:
        wall_c = SHED[int(rnd.integers(len(SHED)))]
        wall_m = B.mat("boards", wall_c, 0.8)
    else:
        wall_m = B.mat("brick" if brick else "plaster", wall_c, 0.9)
    zt = [zr(q) for q in offset_ring(Q, [-0.05] * n)]                 # roof height at the corners
    if pitched:
        profs = [[(t, z - 0.03) for t, z in wall_top(e.a, e.b, roof, flat_z)] for e in edges]
    elif shed:
        profs = [[(0.0, zt[i] - 0.02), (1.0, zt[(i + 1) % n] - 0.02)] for i in range(n)]
    else:
        profs = [[(0.0, zt[i]), (1.0, zt[(i + 1) % n])] for i in range(n)]
    openings = {i: [] for i in range(n)}
    used = set()
    door_style = None
    if style == "garage":
        w = np.array([d[2] for d in DOORS], float)
        door_style = DOORS[int(rnd.choice(len(DOORS), p=w / w.sum()))]
    door_m = None
    if sd is not None or shed:                                         # the street wall: garage door(s)
        best = None
        for i, ed in enumerate(edges):
            if shared[i] or ed.L < (1.4 if shed else 2.4):
                continue
            score = float(ed.nout[:2] @ sd) if sd is not None else ed.L / 100
            if (score > 0.3 or sd is None) and (best is None or score > best[0]):
                best = (score, i)
        if best is None and shed:
            cand = [i for i in range(n) if not shared[i] and edges[i].L >= 1.4]
            best = (0, max(cand, key=lambda i: edges[i].L)) if cand else None
        if best is not None:
            i = best[1]
            ed = edges[i]
            if shed:
                ws, hmax, dep = [0.9], 1.9, 0.05
                door_m = B.mat("door_boards", (0.36, 0.25, 0.16) if wall_c != SHED[0] else (0.30, 0.20, 0.13), 0.7)
            else:
                nd = 2 if (kind == "garages" or ed.L >= 5.6) else 1
                nd = max(nd, int((ed.L + 0.3) // 3.0)) if kind == "garages" else nd
                ws, hmax, dep = [min(2.5, ed.L / nd - 0.5)] * nd, 2.125, DOOR_DEPTH
                door_m = B.mat(f"door_{door_style[0]}", door_style[1], 0.45 if door_style[0] != "boards" else 0.7)
            nd = len(ws)
            for m_, wd in enumerate(ws):
                tc = (m_ + 0.5) / nd
                t0, t1 = tc - wd / 2 / ed.L, tc + wd / 2 / ed.L
                dh = min(hmax, prof_min(profs[i], t0, t1) - zg - (0.15 if shed else 0.35))
                if dh >= (1.6 if shed else 1.8):
                    openings[i].append((t0, t1, zg, zg + dh, dep, door_m, None))
                    rep["doors"] += 0 if shed else 1
            if openings[i]:
                used.add(i)
    back = lambda i: float(edges[i].nout[:2] @ sd) if sd is not None else 0.0
    trim_c = door_style[1] if door_style and door_style[0] != "boards" else (0.36, 0.25, 0.16)
    if style == "garage" and rnd_own.random() < 0.35:                 # a side door
        cand = [i for i in range(n) if not shared[i] and i not in used and edges[i].L >= 2.6]
        if cand:
            i = min(cand, key=lambda i: abs(back(i)))
            ed = edges[i]
            ends = [ed.a, ed.b]
            far = 0 if sd is None or float((ends[0] - cen) @ sd) < float((ends[1] - cen) @ sd) else 1
            tc = (0.6 + 0.45) / ed.L if far == 0 else 1 - (0.6 + 0.45) / ed.L
            t0, t1 = tc - 0.45 / ed.L, tc + 0.45 / ed.L
            if prof_min(profs[i], t0, t1) - zg >= 2.3:
                openings[i].append((t0, t1, zg, zg + 2.0, 0.08, B.mat("sidedoor", trim_c, 0.45), None))
                used.add(i)
                rep["side_doors"] += 1
    if rnd_own.random() < (0.35 if style == "garage" else 0.5):        # a small window, at the back if it can
        cand = [i for i in range(n) if not shared[i] and i not in used and edges[i].L >= 1.6]
        if cand:
            i = min(cand, key=back)
            ed = edges[i]
            ww, wh, z0 = (0.8, 0.5, zg + 1.45) if not shed else (0.6, 0.5, zg + 1.15)
            t0, t1 = 0.5 - ww / 2 / ed.L, 0.5 + ww / 2 / ed.L
            if prof_min(profs[i], t0, t1) >= z0 + wh + 0.25:
                openings[i].append((t0, t1, z0, z0 + wh, 0.10 if not shed else 0.05,
                                    B.mat("window", WHITE if not shed else wall_c, 0.2),
                                    B.mat("plinth", PLINTH, 0.8) if not shed else None))
                rep["windows"] += 1
    for i, ed in enumerate(edges):
        ops = openings[i]
        build_wall(B, ed, zg, profs[i], [o[:4] for o in ops], wall_m)
        for o in ops:
            build_opening(B, ed, o[:4], o[4], zg, wall_m, o[5], o[6])
        rep["walls"] += 1
    ground = {i: [(o[0], o[1]) for o in openings[i] if o[2] <= zg + 0.01] for i in range(n)}
    build_plinth(B, Q, edges, shared, ground, zg, B.mat("plinth", PLINTH, 0.85), h=0.10 if shed else PLINTH_H)

    # ---- the roof
    if shed:
        wood = B.mat("wood", (0.40, 0.28, 0.17), 0.75)
        felt = B.mat("felt", FELT, 0.85)
        build_slab_roof(B, roof, Q, shared, 0.20, 0.15, 0.08, lambda s: felt, wood, wood)
        return
    if not pitched:
        roof_m = B.mat("gravel", GRAVEL, 0.95) if rnd.random() < 0.55 else B.mat("bitumen", BITUMEN, 0.8)
        build_flat_roof(B, Q, zt, shared, roof_m, B.mat("cap", (0.55, 0.57, 0.58), 0.4, 0.6, textured=False))
        # downpipe with a hopper at a back corner
        cand = [k for k in range(n) if not (shared[k] and shared[k - 1])]
        if cand and sd is not None:
            k = min(cand, key=lambda k: float((Q[k] - cen) @ sd))
        elif cand:
            k = cand[0]
        else:
            return
        i_e = k if not shared[k] else k - 1
        ed = edges[i_e]
        u_in = ed.u if i_e == k else -ed.u
        if ed.L < 1.0 or zt[k] - zg < 1.5:
            return
        base = np.array([Q[k][0], Q[k][1], 0.0]) + u_in * 0.25
        B.box(base + ed.nout * 0.11 + Z * (zt[k] - 0.27), u_in * 0.11, ed.nout * 0.09, Z * 0.09, zinc,
              skip=((1, -1),))
        p_top = base + ed.nout * 0.085
        B.tube(np.array([p_top[0], p_top[1], zt[k] - 0.36]), np.array([p_top[0], p_top[1], zg - 0.05]),
               round_section(0.042), zinc, side=ed.u)
        rep["downpipes"] += 1
        return
    if door_style and door_style[1] == DOORS[1][1]:                    # anthracite door: anthracite trim
        fascia = B.mat("plaster", door_style[1], 0.5)
    else:                                                              # white boards or wood
        fascia = B.mat("plaster", WHITE, 0.6) if rnd.random() < 0.6 else B.mat("wood", WOOD, 0.75)
    tiles = B.mat("tiles", tiles_c, 0.75)
    flat_part = B.mat("bitumen", BITUMEN, 0.8)
    eaves = build_slab_roof(B, roof, Q, shared, EAVES, VERGE, ROOF_T, lambda s: tiles if s >= 8 else flat_part,
                            fascia, fascia, ridge_mat=B.mat("ridge", tuple(np.asarray(tiles_c) * 0.85), 0.75,
                                                             textured=False), gutter_mat=zinc)
    rep["gutters"] += len(eaves)
    shared_pts = [Q[i] for i in range(n) if shared[i]] + [Q[(i + 1) % n] for i in range(n) if shared[i]]
    for ea, eb, nh in eaves:                                           # one downpipe per gutter
        best = None
        for end, other in ((ea, eb), (eb, ea)):
            dist = [float(np.hypot(*(Q[k] - end[:2]))) for k in range(n)]
            k = int(np.argmin(dist))
            if dist[k] > 0.8 or any(float(np.hypot(*(Q[k] - p))) < 0.05 for p in shared_pts):
                continue
            score = float((Q[k] - cen) @ sd) if sd is not None else 0.0
            if best is None or score < best[0]:
                best = (score, k, unit(np.array([*(other[:2] - end[:2]), 0.0])))
        if best is None:
            continue
        _, k, u_in = best
        W = np.array([Q[k][0], Q[k][1], 0.0]) + u_in * 0.25
        zgut = (ea[2] + eb[2]) / 2 - 0.14
        if zgut - zg < 1.5:
            continue
        build_downpipe(B, W + nh * (EAVES + 0.065), W + nh * 0.07, zgut, zg, zinc, side=u_in)
        rep["downpipes"] += 1


# ----------------------------------------------------------------------------- house colours

def model_colours(obj):
    """(wall colour, roof colour) of a library model, measured on its base colour texture"""
    img = None
    for slot in obj.material_slots:
        m = slot.material
        if m and m.node_tree:
            for n in m.node_tree.nodes:
                if n.type == 'TEX_IMAGE' and n.image is not None and "normal" not in n.image.name.lower() \
                        and "rough" not in n.image.name.lower():
                    img = n.image
                    break
    if img is None or not obj.data.uv_layers:
        return None
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[:, :, :3]
    me = obj.data
    uv = me.uv_layers.active.data
    lum = np.array([0.2126, 0.7152, 0.0722])
    walls, roofs = [], []
    for p in me.polygons:
        if p.area < 0.05:
            continue
        u = np.mean([uv[i].uv[:] for i in p.loop_indices], 0)
        c = px[int(np.clip(u[1] % 1 * h, 0, h - 1)), int(np.clip(u[0] % 1 * w, 0, w - 1))]
        if float(c @ lum) < 0.05:
            continue
        if abs(p.normal.z) < 0.3:
            walls.append((p.area, c))
        elif p.normal.z > 0.45:
            roofs.append((p.area, c))

    def med(rows, dark=0.18):
        rows = [r for r in rows if float(r[1] @ lum) > dark] or rows
        if not rows:
            return None
        a = np.array([r[0] for r in rows])
        cs = np.array([r[1] for r in rows])
        out = []
        for k in range(3):
            o = np.argsort(cs[:, k])
            cum = np.cumsum(a[o])
            out.append(float(cs[o, k][np.searchsorted(cum, cum[-1] / 2)]))
        return tuple(out)
    w_, r_ = med(walls), med(roofs, 0.05)
    if w_ is None:
        return None
    return w_, r_ or TILES[0]
