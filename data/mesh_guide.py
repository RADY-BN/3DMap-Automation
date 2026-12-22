r"""
mesh_guide.py - the rough 3D shape of every building of an area, read from the NRW 3D mesh (the textured model
www.dz.nrw.de shows) and cleaned of trees and small things: a guide for what OSM and LoD2 do not say (set-back
top storeys / terraces, lower parts, flat levels, roof kind, the wall height on each side).

    python data\mesh_guide.py InnerRing                       -> areas\InnerRing\mesh_dsm.npz (once) + mesh_guide.json
    python data\mesh_guide.py InnerRing --obj                 also mesh_guide.obj: the guide as blocks, to import into
                                                              a place_area scene (File > Import > Wavefront, Forward Y,
                                                              Up Z: it lines up with the houses)
    python data\mesh_guide.py InnerRing --show way/211119624  print one building's guide
    python data\mesh_guide.py InnerRing --sheet way/1 way/2   picture per building: mesh | heights + trees | guide
                                                              (needs matplotlib; -> TRELLIS.2\Claude outputs\)
    --refresh   make mesh_dsm.npz again        --only way/1 way/2   just these buildings

How
  1 surface  every mesh triangle sampled on a lattice (points <= 0.35 m apart): the highest point per 0.5 m cell and
             its colour from the texture -> areas\<area>\mesh_dsm.npz. Mesh pieces: areas\<area>\_mesh_cache
             (mesh_colours.py downloads them).
  2 cleaning per building: the cells of its outline and 2.5 m around it (not inside a neighbour), heights over the DGM
             trees   green in the texture AND rough (not a plane) -> left out; under the outline filled from the roof
                     around them
             small   a median over 2.5 x 2.5 m: chimneys, aerials, railings, small roof plant are no shapes
  3 zones    flat cells joined where neighbours differ by < 0.35 m (a step splits them), sloped cells by the side
             of the building they face and only where they are a plane -> regions >= 15 m2 (flat) / 12 m2 (sloped);
             their outline as a polygon, simplified to 0.5 m. Smaller things are left out on purpose: the guide is
             the rough shape, not every detail.
  4 sides    per outline edge (>= 3 m), the height profile inwards (0 - 12 m, not near another side, where a
             neighbour's wall drapes in): the wall height on that side, and a step where the height jumps up >= 2 m
             within 1 m, after a flat strip >= 1.5 m (>= 2.5 m over the ground) and onto a flat region, on at least
             half of the edge: a set-back top storey (a terrace) when the jump is <= 4.5 m and reaches the top, else
             a lower part in front of a higher one. Also where the mesh's wall stands on that side (shift). Bays and
             oriels are not read: the mesh drapes over roof edges and blurs walls by 1-2 m.

Out per building (mesh_guide.json): cover (share of the outline the mesh shows), trees (share under trees), h_top,
h_main, roof (flat / pitched / mixed), shape_share (how much of the outline the zones explain), levels [{h, area}],
zones [{kind, h, area, ring (UTM), pitch, aspect}], edges [{i (simplified outline), len, h_wall, setback / lower,
shift}], setback / lower (summaries), empty (the mesh shows nothing there), confidence (high / medium / low: low =
little mesh, trees, or the zones explain little - then trust OSM and LoD2), lod2 (h_top, h_eaves of the census).
Heights are metres over the DGM ground.
numpy + Pillow (Windows Python); matplotlib only for --sheet.
Data: Geobasis NRW 3D-Mesh and DGM1, Datenlizenz Deutschland - Zero - 2.0.
"""
import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]                         # the Automation folder (this script is in data)
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]   # (scripts in procedural\, data\, trellis\)

CELL = 0.5                 # m, the surface grid
STEP = 0.35                # m, sample spacing on the mesh triangles
PAD = 3.0                  # m around an outline (window per building)
AROUND = 2.5               # m outside the outline that still belong to it (bays, porches)
FLAT_DEG = 12.0            # slope under this = flat
MAX_PITCH = 65.0           # a sloped region steeper than this is a wall / step between levels, not a roof face
LEVEL_GAP = 1.2            # m: flat levels closer than this are one level
FLAT_TOL = 0.35            # m: neighbouring flat cells with a smaller difference belong to one flat region
MED_R = 2                  # cells: the median square is (2 * MED_R + 1) * CELL = 2.5 m wide
MIN_FLAT = 15.0            # m2
MIN_SLOPE = 12.0           # m2
PLANE_RMS = 0.5            # m: a sloped region must be a plane (roof face), not a heap (plant, trees, noise)
SETBACK_MAX = 4.5          # m: a jump up to this is a set-back storey; higher = a lower part of the building
SET_JUMP = 2.0             # m: a set-back is a jump up of at least this ...
SET_SHARP = 1.0            # m ... within this distance
SET_MIN_D = 1.25           # m: and at least this far in from the wall


def log(*a):
    print(*a, flush=True)


def read_json(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


# ----------------------------------------------------------------------------- 1 the surface grid

def read_piece(cache, n):
    """-> triangles (T, 3, 3) EPSG:25832 + height, uv (T, 3, 2), texture (h, w, 3) uint8 or None"""
    r = n["mesh"]["geometry"]["resource"]
    g, t = cache / f"{r}.geo", cache / f"{r}.jpg"
    if not g.exists():
        return None
    buf = g.read_bytes()
    vc = struct.unpack_from("<I", buf, 0)[0]
    m = (vc // 3) * 3
    pos = np.frombuffer(buf, "<f4", vc * 3, 8).reshape(-1, 3).astype(np.float64)[:m] + np.array(n["obb"]["center"])
    uv = np.frombuffer(buf, "<f4", vc * 2, 8 + vc * 12).reshape(-1, 2)[:m].astype(np.float64)
    img = None
    if t.exists():
        from PIL import Image
        img = np.asarray(Image.open(t).convert("RGB"))
    return pos.reshape(-1, 3, 3), uv.reshape(-1, 3, 2), img


_LAT = {}


def lattice(s):
    """barycentric weights of a triangular lattice with s steps per side ((s+1)(s+2)/2 points)"""
    if s not in _LAT:
        p = np.array([(i / s, j / s) for i in range(s + 1) for j in range(s + 1 - i)])
        _LAT[s] = np.column_stack([1 - p[:, 0] - p[:, 1], p[:, 0], p[:, 1]])
    return _LAT[s]


def build_dsm(adir, log=log):
    """the highest mesh point per 0.5 m cell and its colour -> areas\\<area>\\mesh_dsm.npz"""
    cache = adir / "_mesh_cache"
    d = read_json(cache / "index.json")
    if d is None:
        log(f"mesh guide: no {cache / 'index.json'} - run  python mesh_colours.py {adir.name}  first (downloads the mesh)")
        return False
    t0 = time.time()
    x0, y0, x1, y1 = (float(v) for v in d["key"][:4])
    x0, y0 = float(np.floor(x0)), float(np.floor(y0))
    W, H = int(np.ceil((x1 - x0) / CELL)) + 1, int(np.ceil((y1 - y0) / CELL)) + 1
    Z = np.full(H * W, -np.inf, np.float32)
    C = np.zeros((H * W, 3), np.uint8)
    used = 0
    for k, n in enumerate(d["nodes"]):
        got = read_piece(cache, n)
        if got is None:
            continue
        T, UV, img = got
        L = np.max(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2), axis=1)
        s = np.clip(np.ceil(L / STEP), 1, 24).astype(int)
        pts, uvs = [], []
        for sv in np.unique(s):
            sel = s == sv
            B = lattice(int(sv))
            pts.append(np.einsum("kc,tcd->tkd", B, T[sel]).reshape(-1, 3))
            uvs.append(np.einsum("kc,tcd->tkd", B, UV[sel]).reshape(-1, 2))
        P, U = np.concatenate(pts), np.concatenate(uvs)
        ii = np.floor((P[:, 0] - x0) / CELL).astype(np.int64)
        jj = np.floor((P[:, 1] - y0) / CELL).astype(np.int64)
        ok = (ii >= 0) & (ii < W) & (jj >= 0) & (jj < H)
        P, U, cid = P[ok], U[ok], jj[ok] * W + ii[ok]
        if not len(cid):
            continue
        o = np.lexsort((P[:, 2], cid))                                   # per cell: the highest point of this piece
        co = cid[o]
        last = o[np.r_[co[1:] != co[:-1], True]]
        c, z = cid[last], P[last, 2].astype(np.float32)
        up = z > Z[c]
        c, z, last = c[up], z[up], last[up]
        Z[c] = z
        if img is not None:
            th, tw = img.shape[:2]
            u = U[last]
            tx = np.clip(((u[:, 0] % 1.0) * tw).astype(int), 0, tw - 1)
            ty = np.clip(((u[:, 1] % 1.0) * th).astype(int), 0, th - 1)
            C[c] = img[ty, tx]
        used += 1
        if (k + 1) % 50 == 0:
            log(f"  surface: {k + 1}/{len(d['nodes'])} mesh pieces ({time.time() - t0:.0f} s)")
    Z[~np.isfinite(Z)] = np.nan
    meta = {"x0": x0, "y0": y0, "cell": CELL, "w": W, "h": H, "rows": "south to north (row j = (N - y0) / cell)",
            "pieces": used, "filled": round(float(np.isfinite(Z).mean()), 3),
            "source": "Geobasis NRW 3D-Mesh: highest point per cell and its texture colour, DHHN2016; "
                      "Datenlizenz Deutschland - Zero - 2.0", "made": time.strftime("%Y-%m-%d %H:%M")}
    np.savez_compressed(adir / "mesh_dsm.npz", z=Z.reshape(H, W), rgb=C.reshape(H, W, 3), meta=json.dumps(meta))
    log(f"mesh guide: surface {W} x {H} cells of {CELL} m from {used} mesh pieces ({time.time() - t0:.0f} s) -> "
        f"{adir / 'mesh_dsm.npz'}")
    return True


class Dsm:
    def __init__(self, path):
        f = np.load(path)
        self.z, self.rgb = f["z"], f["rgb"]
        m = json.loads(str(f["meta"]))
        self.x0, self.y0, self.cell = m["x0"], m["y0"], m["cell"]
        self.h, self.w = self.z.shape

    def window(self, lo, hi):
        i0 = max(int(np.floor((lo[0] - self.x0) / self.cell)), 0)
        j0 = max(int(np.floor((lo[1] - self.y0) / self.cell)), 0)
        i1 = min(int(np.ceil((hi[0] - self.x0) / self.cell)), self.w)
        j1 = min(int(np.ceil((hi[1] - self.y0) / self.cell)), self.h)
        if i1 - i0 < 3 or j1 - j0 < 3:
            return None
        X = self.x0 + (np.arange(i0, i1) + 0.5) * self.cell
        Y = self.y0 + (np.arange(j0, j1) + 0.5) * self.cell
        X, Y = np.meshgrid(X, Y)
        return X, Y, self.z[j0:j1, i0:i1].astype(np.float64), self.rgb[j0:j1, i0:i1].astype(np.float64) / 255.0


# ----------------------------------------------------------------------------- small grid tools (numpy only)

def shift(a, dj, di, fill):
    out = np.full_like(a, fill)
    h, w = a.shape
    out[max(dj, 0):h + min(dj, 0), max(di, 0):w + min(di, 0)] = a[max(-dj, 0):h + min(-dj, 0), max(-di, 0):w + min(-di, 0)]
    return out


def filt(a, r, op, fill):
    """min / max / sum over the (2r+1)^2 square"""
    out = a.copy() if op != "sum" else np.zeros_like(a)
    for dj in range(-r, r + 1):
        for di in range(-r, r + 1):
            s = shift(a, dj, di, fill)
            if op == "min":
                out = np.minimum(out, s)
            elif op == "max":
                out = np.maximum(out, s)
            else:
                out = out + s
    return out


def labels(mask, H=None, tol=None):
    """4-connected regions -> label array (-1 outside), number of regions; with H and tol neighbours join only
    where their heights differ by less than tol (a gently sloping roof stays one region, a step splits it)"""
    h, w = mask.shape
    L = np.where(mask, np.arange(h * w).reshape(h, w), h * w)
    big = h * w
    nbr = (((1, 0), (-1, 0), (0, 1), (0, -1)))
    join = {d: (np.abs(H - shift(H, d[0], d[1], np.inf)) < tol) if H is not None else True for d in nbr}
    while True:
        m = L
        for dj, di in nbr:
            m = np.minimum(m, np.where(join[(dj, di)], shift(L, dj, di, big), big))
        m = np.where(mask, m, big)
        if np.array_equal(m, L):
            break
        L = m
    u, inv = np.unique(L[mask], return_inverse=True)
    out = np.full((h, w), -1, int)
    out[mask] = inv
    return out, len(u)


def ring_ccw(R):
    R = np.asarray(R, float)[:, :2]
    if len(R) > 1 and np.allclose(R[0], R[-1], rtol=0, atol=1e-6):
        R = R[:-1]
    a = 0.5 * np.sum(R[:, 0] * np.roll(R[:, 1], -1) - np.roll(R[:, 0], -1) * R[:, 1])
    return R if a > 0 else R[::-1]


def inside(X, Y, rings):
    """even-odd over all rings (outer rings and courtyards)"""
    res = np.zeros(X.shape, bool)
    for R in rings:
        R = np.asarray(R, float)
        for a, b in zip(R, np.roll(R, -1, 0)):
            c = (a[1] > Y) != (b[1] > Y)
            xi = (b[0] - a[0]) * (Y - a[1]) / ((b[1] - a[1]) if b[1] != a[1] else 1e-12) + a[0]
            res ^= c & (X < xi)
    return res


def dist_rings(X, Y, rings):
    d = np.full(X.shape, np.inf)
    for R in rings:
        R = np.asarray(R, float)
        for a, b in zip(R, np.roll(R, -1, 0)):
            e = b - a
            L2 = float(e @ e) or 1e-12
            t = np.clip(((X - a[0]) * e[0] + (Y - a[1]) * e[1]) / L2, 0, 1)
            d = np.minimum(d, np.hypot(X - a[0] - t * e[0], Y - a[1] - t * e[1]))
    return d


def simplify(P, tol):
    """Douglas-Peucker on a closed ring (list of points) -> points"""
    P = np.asarray(P, float)
    if len(P) < 4:
        return P

    def dp(pts):
        if len(pts) < 3:
            return pts
        a, b = pts[0], pts[-1]
        e = b - a
        L = np.hypot(*e)
        if L < 1e-9:
            d = np.hypot(*(pts - a).T)
        else:
            d = np.abs(e[0] * (pts[:, 1] - a[1]) - e[1] * (pts[:, 0] - a[0])) / L
        k = int(np.argmax(d))
        if d[k] <= tol:
            return np.array([a, b])
        return np.vstack([dp(pts[:k + 1])[:-1], dp(pts[k:])])

    far = int(np.argmax(np.hypot(*(P - P[0]).T)))                      # split the ring at its farthest point
    out = np.vstack([dp(np.vstack([P[:far + 1]]))[:-1], dp(np.vstack([P[far:], P[:1]]))[:-1]])
    return out if len(out) >= 3 else P


def trace(mask):
    """the outer boundary of a region as cell-corner points (the longest loop); (row, col) corner coordinates"""
    h, w = mask.shape
    m = np.pad(mask, 1)
    nxt = {}
    # directed edges with the region on the left, on the corner grid of the padded mask
    for j, i in zip(*np.nonzero(m)):
        if not m[j - 1, i]:
            nxt[(j, i + 1)] = nxt.get((j, i + 1), []) + [(j, i)]          # bottom edge, going west... region north
        if not m[j + 1, i]:
            nxt[(j + 1, i)] = nxt.get((j + 1, i), []) + [(j + 1, i + 1)]  # top edge, going east
        if not m[j, i - 1]:
            nxt[(j, i)] = nxt.get((j, i), []) + [(j + 1, i)]              # west edge, going north
        if not m[j, i + 1]:
            nxt[(j + 1, i + 1)] = nxt.get((j + 1, i + 1), []) + [(j, i + 1)]   # east edge, going south
    best = []
    while nxt:
        start = next(iter(nxt))
        loop, p = [start], start
        while True:
            q = nxt[p].pop()
            if not nxt[p]:
                del nxt[p]
            if q == start:
                break
            loop.append(q)
            p = q
            if p not in nxt:
                break
        if len(loop) > len(best):
            best = loop
    return [(j - 1, i - 1) for j, i in best]


def region_ring(mask, X0, Y0, tol=0.5):
    """a region of the window -> its outline in UTM (counter-clockwise, simplified)"""
    pts = trace(mask)
    if len(pts) < 4:
        return None
    P = np.array([(X0 + i * CELL, Y0 + j * CELL) for j, i in pts])
    P = simplify(P, tol)
    P = ring_ccw(P)
    return [[round(float(x), 2), round(float(y), 2)] for x, y in P]


# ----------------------------------------------------------------------------- 2-4 one building

def guide_one(f, dsm, terr, others):
    outer = [ring_ccw(r) for r in f["outer"]]
    rings = outer + [np.asarray(r, float)[:, :2] for r in (f.get("inner") or [])]
    allp = np.vstack(outer)
    lo, hi = allp.min(0) - PAD, allp.max(0) + PAD
    win = dsm.window(lo, hi)
    if win is None:
        return {"cover": 0.0, "note": "outside the mesh"}
    X, Y, Zm, RGB = win
    ins = inside(X, Y, rings)
    if ins.sum() < 8:
        return {"cover": 0.0, "note": "too small"}
    dout = dist_rings(X, Y, rings)
    nb = np.zeros(X.shape, bool)
    for o in others:
        if o["hi"][0] < lo[0] or o["lo"][0] > hi[0] or o["hi"][1] < lo[1] or o["lo"][1] > hi[1]:
            continue
        nb |= inside(X, Y, o["rings"])
    nb &= ~ins
    G = terr.z(X, Y) if terr is not None else np.full(X.shape, float(f.get("z_ground") or np.nanmin(Zm)))
    Hraw = Zm - G
    fin = np.isfinite(Hraw)
    H0 = np.where(fin, Hraw, 0.0)

    # trees: green in the texture and rough (second differences), judged over 2.5 m
    r, g, b = RGB[..., 0], RGB[..., 1], RGB[..., 2]
    green = (2 * g - r - b > 0.05) & (g > r + 0.01)
    lap = np.abs(shift(H0, 0, 1, 0) + shift(H0, 0, -1, 0) - 2 * H0) + np.abs(shift(H0, 1, 0, 0) + shift(H0, -1, 0, 0) - 2 * H0)
    curvy = (lap > 0.5).astype(float)
    n25 = filt(np.ones(X.shape), 2, "sum", 0.0)
    curv_f = filt(curvy, 2, "sum", 0.0) / n25
    green_f = filt(green.astype(float), 2, "sum", 0.0) / n25
    tree = fin & (H0 > 1.0) & ((green & (curv_f > 0.25)) | ((green_f > 0.45) & (curv_f > 0.35)))
    tree |= filt(tree.astype(float), 1, "max", 0.0).astype(bool) & green      # its green edge too

    good = fin & ~tree
    cover = float((ins & fin).sum() / ins.sum())
    trees_in = float((ins & tree).sum() / ins.sum())
    # inside: holes (trees, no mesh) filled from the good cells around them
    Hf = np.where(good, H0, np.nan)
    hole = ins & ~good
    for _ in range(60):
        if not (hole & np.isnan(Hf)).any():
            break
        acc = np.zeros(X.shape)
        cnt = np.zeros(X.shape)
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                s = shift(Hf, dj, di, np.nan)
                ok = np.isfinite(s)
                acc += np.where(ok, s, 0)
                cnt += ok
        new = hole & np.isnan(Hf) & (cnt > 0)
        Hf[new] = acc[new] / cnt[new]
    near = (dout <= AROUND) & ~ins & ~nb & good
    Hs = np.where(ins, np.nan_to_num(Hf, nan=0.0), np.where(near, H0, 0.0))
    Hs = np.maximum(Hs, 0.0)
    # small things go: a median over 2.5 x 2.5 m drops what covers less than about half of that (chimneys,
    # aerials, railings, small plant, mesh noise) and keeps ridges, roof edges and anything bigger
    Ho = np.median(np.stack([shift(Hs, dj, di, 0.0) for dj in range(-MED_R, MED_R + 1)
                             for di in range(-MED_R, MED_R + 1)]), axis=0)

    hin = Ho[ins]
    lod2 = {"h_top": f.get("h_top"), "h_eaves": f.get("h_eaves")}
    out = {"cover": round(cover, 2), "trees": round(trees_in, 2), "lod2": lod2}
    if cover < 0.3:
        out["note"] = "the mesh shows little of it"
        return out
    hs_in = Hs[ins]                                                     # (before the median: small houses count)
    h_top = float(np.percentile(hin, 98))
    out["h_top"] = round(h_top, 1)
    out["empty"] = bool(np.percentile(hs_in, 80) < 1.5)
    if out["empty"]:
        return out

    gy, gx = np.gradient(Ho, CELL)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.degrees(np.arctan2(-gx, -gy)) % 360                     # the way a slope faces (0 = north)
    flat = ins & (slope < FLAT_DEG) & (Ho > 1.0)
    sloped = ins & ~flat & (Ho > 1.0)

    # flat regions: flat cells joined where neighbours differ by < FLAT_TOL (steps / walls split them)
    zones = []
    X0, Y0 = X[0, 0] - CELL / 2, Y[0, 0] - CELL / 2
    lab, nl = labels(flat, Ho, FLAT_TOL)
    for q in range(nl):
        mm = lab == q
        if mm.sum() * CELL ** 2 < MIN_FLAT or not filt(mm.astype(float), 1, "min", 0.0).any():
            continue                                                    # too small or too thin (< 1.5 m)
        zones.append({"kind": "flat", "h": round(float(np.median(Ho[mm])), 1),
                      "area": round(float(mm.sum() * CELL ** 2), 1), "ring": region_ring(mm, X0, Y0), "_m": mm})
    ax = float(f.get("axis_deg") or 0.0)                                # faces by side of the building (4)
    abin = (np.round(((aspect - ax) % 360) / 90.0) % 4).astype(int)
    for k in range(4):
        lab, nl = labels(sloped & (abin == k))
        for q in range(nl):
            mm = lab == q
            if mm.sum() * CELL ** 2 < MIN_SLOPE:
                continue
            A = np.column_stack([X[mm], Y[mm], np.ones(int(mm.sum()))])
            co, *_ = np.linalg.lstsq(A, Ho[mm], rcond=None)
            pitch = float(np.degrees(np.arctan(np.hypot(co[0], co[1]))))
            if pitch < FLAT_DEG or pitch > MAX_PITCH:                  # steeper: a wall / step between levels
                continue
            if float(np.sqrt(np.mean((A @ co - Ho[mm]) ** 2))) > PLANE_RMS:
                continue                                                # not a plane: plant, a tree, noise
            zones.append({"kind": "slope", "h": round(float(np.percentile(Ho[mm], 90)), 1),
                          "h_low": round(float(np.percentile(Ho[mm], 10)), 1), "pitch": round(pitch),
                          "aspect": int(round(float(np.degrees(np.arctan2(-co[0], -co[1])) % 360))),
                          "area": round(float(mm.sum() * CELL ** 2), 1), "ring": region_ring(mm, X0, Y0), "_m": mm})
    a_in = float(ins.sum() * CELL ** 2)
    a_flat = sum(z["area"] for z in zones if z["kind"] == "flat")
    a_slope = sum(z["area"] for z in zones if z["kind"] == "slope")
    a_z = max(a_flat + a_slope, 1e-6)
    out["roof"] = "flat" if a_flat >= 0.75 * a_z else ("pitched" if a_slope >= 0.6 * a_z else "mixed")
    out["shape_share"] = round(min(a_z / a_in, 1.0), 2)                # how much of the outline the zones explain
    big = [z for z in zones if z["kind"] == "flat" and z["area"] >= max(12.0, 0.08 * a_in)]
    lv_big = sorted({z["h"] for z in big})
    tiers = []
    for h in lv_big:
        if tiers and h - tiers[-1][0] < LEVEL_GAP:
            continue
        tiers.append([h, sum(z["area"] for z in big if abs(z["h"] - h) < LEVEL_GAP)])
    out["levels"] = [{"h": round(h, 1), "area": round(a, 1)} for h, a in tiers]
    main = max(zones, key=lambda z: z["area"]) if zones else None
    out["h_main"] = main["h"] if main else round(float(np.median(hin)), 1)

    # 4 the sides: profile inwards / outwards per outline edge
    def at(P):
        i = np.floor((P[..., 0] - X0) / CELL).astype(int)
        j = np.floor((P[..., 1] - Y0) / CELL).astype(int)
        ok = (i >= 0) & (i < X.shape[1]) & (j >= 0) & (j < X.shape[0])
        i, j = np.clip(i, 0, X.shape[1] - 1), np.clip(j, 0, X.shape[0] - 1)
        return ok, j, i

    edges = []
    flat_m = np.zeros(X.shape, bool)
    for z in zones:
        if z["kind"] == "flat":
            flat_m |= z["_m"]
    R = simplify(outer[0], 0.3)
    R = ring_ccw(R)
    din = np.arange(0.25, 12.01, 0.5)
    dou = np.array([0.75, 1.25, 1.75, 2.25])
    for k in range(len(R)):
        a, b_ = R[k], R[(k + 1) % len(R)]
        L = float(np.hypot(*(b_ - a)))
        if L < 3.0:
            continue
        u = (b_ - a) / L
        n_in = np.array([-u[1], u[0]])
        ts = np.arange(0.75, L - 0.74, 0.5)
        base = a[None, :] + ts[:, None] * u[None, :]
        Pin = base[:, None, :] + din[None, :, None] * n_in[None, None, :]
        ok, j, i = at(Pin)
        prof = np.where(ok & ins[j, i], Ho[j, i], np.nan)               # (t, d)
        far_side = (dout[j, i] < 1.0) & (din[None, :] >= 1.5)           # near another side: its wall drapes in
        prof[far_side] = np.nan
        e = {"i": k, "len": round(L, 1)}
        wall = prof[:, :3]
        if np.isfinite(wall).mean() < 0.5:
            continue
        h_wall = float(np.nanmedian(wall))
        e["h_wall"] = round(h_wall, 1)
        # a step up: a sharp jump >= SET_JUMP (within SET_SHARP) after a flat strip >= 1.5 m wide, on >= half the edge
        steps = []
        for row in prof:
            near_h = np.nanmedian(row[:3]) if np.isfinite(row[:3]).any() else np.nan
            got = np.nan
            if np.isfinite(near_h) and near_h >= 2.5:                   # a terrace is up a storey, not the ground
                for q in range(2, len(din) - 2):
                    if din[q] < SET_MIN_D or not np.isfinite(row[q]):
                        continue
                    k_back = q - int(round(SET_SHARP / 0.5))
                    if k_back < 0 or not np.isfinite(row[k_back]):
                        continue
                    if row[q] >= near_h + SET_JUMP and row[q] - row[k_back] >= SET_JUMP * 0.75 and \
                            np.all(row[q:q + 3][np.isfinite(row[q:q + 3])] >= near_h + SET_JUMP * 0.75):
                        strip = row[:k_back + 1]
                        strip = strip[np.isfinite(strip)]
                        top = row[q + 1:q + 5]
                        top = top[np.isfinite(top)]
                        if len(strip) >= 3 and float(strip.max() - strip.min()) < 0.8 and \
                                len(top) >= 2 and float(top.max() - top.min()) < 1.0:
                            got = din[q] - 0.25
                        break
            steps.append(got)
        steps = np.array(steps)
        if np.isfinite(steps).mean() >= 0.5:
            dmed = float(np.nanmedian(steps))
            agree = float((np.abs(steps - dmed) <= 1.0).mean())
            Pt = base + (dmed + 1.5) * n_in[None, :]                    # the higher side: a flat region?
            okt, jt, it = at(Pt)
            top_flat = float((okt & flat_m[jt, it]).mean())
            if agree >= 0.45 and top_flat >= 0.5:
                q = int(np.searchsorted(din, dmed + 1.0))
                h_hi = float(np.nanmedian(prof[:, min(q, len(din) - 1)]))
                st = {"depth": round(dmed, 1), "h_low": round(h_wall, 1), "h_high": round(h_hi, 1),
                      "agree": round(agree, 2)}
                if h_hi - h_wall <= SETBACK_MAX and h_hi >= h_top - 2.0:
                    e["setback"] = st                                   # the top storey stands back (a terrace)
                else:
                    e["lower"] = st                                     # a lower part in front of a higher one
        # where the wall really is on this side (signed: + = the mesh's wall stands outside the OSM line; the mesh
        # drapes over roof edges, so 0.5-1.5 m out is normal). Bays / oriels are not read: the drape hides them.
        xs = np.r_[-dou[::-1], din[:6]]                                 # -2.25 .. +2.75 m (minus = outside)
        Pw = base[:, None, :] + xs[None, :, None] * n_in[None, None, :]
        ok, j, i = at(Pw)
        hw = np.where(ok & (ins[j, i] | (~nb[j, i] & ~tree[j, i])), Ho[j, i], np.nan)
        if h_wall >= 2.0:
            hit = np.nan_to_num(hw) >= 0.6 * h_wall
            wpos = np.array([-xs[np.argmax(r_)] if r_.any() else np.nan for r_ in hit])   # first hit from outside
            if np.isfinite(wpos).mean() >= 0.5:
                wmed = float(np.nanmedian(wpos))
                if abs(wmed) >= 2.0:                                     # (0.5-1.5 m: eaves, the drape)
                    e["shift"] = round(wmed, 1)
        edges.append(e)
    out["edges"] = edges
    low = [e for e in edges if "lower" in e]
    if low:
        out["lower"] = {"edges": [e["i"] for e in low], "h_low": round(float(np.median([e["lower"]["h_low"] for e in low])), 1)}
    sh = [e for e in edges if "shift" in e]
    out["shifted_sides"] = round(len(sh) / max(len(edges), 1), 2)
    ss = out.get("shape_share", 0.0)
    if cover >= 0.9 and trees_in <= 0.1 and ss >= 0.6 and out["shifted_sides"] <= 0.5:
        out["confidence"] = "high"
    elif cover < 0.6 or trees_in > 0.25 or ss < 0.35:
        out["confidence"] = "low"                                       # trees, little mesh: trust OSM / LoD2
    else:
        out["confidence"] = "medium"
    sb = [e for e in edges if "setback" in e]
    if sb:
        per = sum(e["len"] for e in edges)
        out["setback"] = {"edges": [e["i"] for e in sb], "share": round(sum(e["len"] for e in sb) / per, 2),
                          "depth": round(float(np.median([e["setback"]["depth"] for e in sb])), 1),
                          "h_low": round(float(np.median([e["setback"]["h_low"] for e in sb])), 1),
                          "h_high": round(float(np.median([e["setback"]["h_high"] for e in sb])), 1)}
    out["zones"] = [{k: v for k, v in z.items() if k != "_m"} for z in sorted(zones, key=lambda z: -z["area"])]
    out["_win"] = (X, Y, Hraw, RGB, tree, ins, Ho, zones, R)
    return out


def others_of(cen):
    out = []
    for f in cen["buildings"]:
        rings = [ring_ccw(r) for r in f["outer"]] + [np.asarray(r, float)[:, :2] for r in (f.get("inner") or [])]
        P = np.vstack(rings)
        out.append({"osm": f["osm"], "rings": rings, "lo": P.min(0), "hi": P.max(0)})
    return out


def run(area, only=None, refresh=False, keep_win=False, log=log):
    adir = HERE / "areas" / area
    cen = read_json(adir / "census.json")
    if cen is None:
        log(f"mesh guide: no {adir / 'census.json'} (python mapgen_area.py {area} --bbox ... first)")
        return None
    if refresh or not (adir / "mesh_dsm.npz").exists():
        if not build_dsm(adir, log=log):
            return None
    dsm = Dsm(adir / "mesh_dsm.npz")
    try:
        import terrain
        terr = terrain.load(adir)
    except Exception:                                                  # noqa: BLE001  (no DGM: the census ground)
        terr = None
    allo = others_of(cen)
    t0 = time.time()
    res = {}
    todo = [f for f in cen["buildings"] if not only or f["osm"] in only]
    for k, f in enumerate(todo):
        oth = [o for o in allo if o["osm"] != f["osm"]]
        try:
            g = guide_one(f, dsm, terr, oth)
        except Exception as ex:                                        # noqa: BLE001  (one bad outline: go on)
            g = {"error": str(ex)}
        if not keep_win:
            g.pop("_win", None)
        res[f["osm"]] = g
        if (k + 1) % 200 == 0:
            log(f"  {k + 1}/{len(todo)} buildings ({time.time() - t0:.0f} s)")
    log(f"mesh guide: {len(res)} buildings in {time.time() - t0:.0f} s")
    return res, cen, dsm, terr


def summary(res, log=log):
    v = [g for g in res.values() if "h_top" in g]
    sb = [g for g in v if "setback" in g]
    tiers = [g for g in v if len(g.get("levels", [])) >= 2]
    log(f"  shapes for {len(v)} of {len(res)} (others: little mesh / errors); empty in the mesh: "
        f"{sum(1 for g in v if g.get('empty'))}; under trees > 20 %: {sum(1 for g in v if g.get('trees', 0) > 0.2)}")
    log(f"  roofs: flat {sum(1 for g in v if g.get('roof') == 'flat')}, pitched "
        f"{sum(1 for g in v if g.get('roof') == 'pitched')}, mixed {sum(1 for g in v if g.get('roof') == 'mixed')}")
    log(f"  set-back top storeys on {len(sb)} buildings, lower parts on {sum(1 for g in v if 'lower' in g)}, "
        f"2+ flat levels on {len(tiers)}")
    log("  confidence: " + ", ".join(f"{c} {sum(1 for g in v if g.get('confidence') == c)}" for c in ("high", "medium", "low")))
    d = [g["h_top"] - g["lod2"]["h_top"] for g in v if not g.get("empty") and (g.get("lod2") or {}).get("h_top")]
    if d:
        d = np.array(d)
        log(f"  top height mesh - LoD2: median {np.median(d):+.1f} m, |diff| > 3 m on {int((np.abs(d) > 3).sum())}")


# ----------------------------------------------------------------------------- 3D: the guide as blocks

def export_obj(res, cen, terr, path, log=log):
    """every zone as a block (flat: up to its height; sloped: up to half way up the slope) in the frame of the
    place_area.py scenes (0,0,0 = the middle of the area box at the median LoD2 ground; X east, Y north, Z up) ->
    .obj + .mtl; colour = confidence (blue high, yellow medium, red low). Blender: File > Import > Wavefront (.obj),
    Forward Y, Up Z."""
    ring = cen["utm"][:-1]
    E0 = sum(p[0] for p in ring) / len(ring)
    N0 = sum(p[1] for p in ring) / len(ring)
    zs = sorted(f["z_ground"] for f in cen["buildings"] if f.get("z_ground") is not None)
    H0 = zs[len(zs) // 2] if zs else 0.0
    zg = {f["osm"]: f.get("z_ground") for f in cen["buildings"]}
    path = Path(path)
    mtl = path.with_suffix(".mtl")
    mtl.write_text("".join(f"newmtl guide_{n}\nKd {c}\nd 1.0\n\n" for n, c in
                           (("high", "0.35 0.55 0.85"), ("medium", "0.90 0.78 0.30"), ("low", "0.85 0.35 0.30"))))
    lines, nv, nb = [f"mtllib {mtl.name}"], 0, 0
    for osm, g in res.items():
        zones = [z for z in g.get("zones", []) if z.get("ring") and len(z["ring"]) >= 3]
        if not zones:
            continue
        lines.append(f"o {osm.replace('/', '_')} guide")
        lines.append(f"usemtl guide_{g.get('confidence', 'low')}")
        nb += 1
        for z in zones:
            R = np.asarray(z["ring"], float)
            if terr is not None:
                base = float(np.min(terr.z(R[:, 0], R[:, 1])))
                top = float(terr.z(np.array([R[:, 0].mean()]), np.array([R[:, 1].mean()]))[0])
            else:
                base = top = float(zg.get(osm) or H0)
            h = z["h"] if z["kind"] == "flat" else (z["h"] + z.get("h_low", z["h"])) / 2
            zt = top + h - H0
            zb = base - H0
            n = len(R)
            for x, y in R:
                lines.append(f"v {x - E0:.2f} {y - N0:.2f} {zb:.2f}")
            for x, y in R:
                lines.append(f"v {x - E0:.2f} {y - N0:.2f} {zt:.2f}")
            lines.append("f " + " ".join(str(nv + n + k + 1) for k in range(n)))            # top
            for k in range(n):
                a, b = nv + k + 1, nv + (k + 1) % n + 1
                lines.append(f"f {a} {b} {b + n} {a + n}")                                  # walls
            nv += 2 * n
    path.write_text("\n".join(lines) + "\n")
    log(f"  3D guide: {nb} buildings -> {path} (+ {mtl.name}); scene 0,0,0 = UTM32 {E0:.2f} E {N0:.2f} N, "
        f"height {H0:.2f} m - the same as place_area.py's")


# ----------------------------------------------------------------------------- picture

def sheet(res, cen, ids, path, log=log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as Poly
    names = {f["osm"]: (f["tags"].get("name") or " ".join(x for x in (f["tags"].get("addr:street"), f["tags"].get(
        "addr:housenumber")) if x) or f["osm"]) for f in cen["buildings"]}
    ids = [i for i in ids if "_win" in res.get(i, {})]
    if not ids:
        log("sheet: none of these buildings has a guide")
        return
    fig, axs = plt.subplots(len(ids), 3, figsize=(15, 5 * len(ids)), squeeze=False)
    cmap = plt.get_cmap("viridis")
    for row, osm in zip(axs, ids):
        g = res[osm]
        X, Y, Hraw, RGB, tree, ins, Ho, zones, R = g["_win"]
        ext = (X[0, 0] - CELL / 2, X[0, -1] + CELL / 2, Y[0, 0] - CELL / 2, Y[-1, 0] + CELL / 2)
        vmax = max(3.0, g.get("h_top", 10) + 2)
        f = next(b for b in cen["buildings"] if b["osm"] == osm)
        oring = np.vstack([ring_ccw(f["outer"][0]), ring_ccw(f["outer"][0])[:1]])
        row[0].imshow(np.clip(RGB * 1.15, 0, 1), origin="lower", extent=ext)
        row[0].set_title(f"{osm}  {names.get(osm, '')[:40]}\nNRW mesh from above (texture)", fontsize=9)
        row[1].imshow(np.where(np.isfinite(Hraw), Hraw, np.nan), origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=vmax)
        tr = np.ma.masked_where(~tree, np.ones_like(Hraw))
        row[1].imshow(tr, origin="lower", extent=ext, cmap="autumn", alpha=0.55, vmin=0, vmax=1)
        row[1].set_title(f"height over the ground (0 - {vmax:.0f} m); orange = tree, left out\n"
                         f"cover {g['cover']:.0%}, under trees {g['trees']:.0%}", fontsize=9)
        Hs = np.ma.masked_where(Ho <= 0.3, Ho)
        row[2].imshow(Hs, origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=vmax, alpha=0.25)
        for z in zones:
            if z["ring"]:
                col = cmap(min(z["h"] / vmax, 1.0))
                row[2].add_patch(Poly(z["ring"], closed=True, fc=col, ec="k", lw=0.8, alpha=0.85,
                                      hatch="//" if z["kind"] == "slope" else None))
                cx, cy = np.mean(np.array(z["ring"]), 0)
                lab = f"{z['h']:.1f}" + (f"\n{z['pitch']}°" if z["kind"] == "slope" else "")
                row[2].text(cx, cy, lab, ha="center", va="center", fontsize=7, color="w",
                            bbox=dict(fc="k", alpha=0.45, lw=0, pad=1))
        RR = np.vstack([R, R[:1]])
        for e in g.get("edges", []):
            a, b = RR[e["i"]], RR[e["i"] + 1]
            if "setback" in e:
                row[2].plot([a[0], b[0]], [a[1], b[1]], color="red", lw=3.5)
                m = (a + b) / 2
                row[2].text(m[0], m[1], f"set back {e['setback']['depth']} m", color="red", fontsize=7, ha="center")
            if "lower" in e:
                row[2].plot([a[0], b[0]], [a[1], b[1]], color="orange", lw=3.5)
                m = (a + b) / 2
                row[2].text(m[0], m[1], f"lower part {e['lower']['h_low']} m", color="darkorange", fontsize=7,
                            ha="center")
        for ax in row:
            ax.plot(oring[:, 0], oring[:, 1], color="yellow" if ax is row[0] else "w", lw=1.2, ls="--")
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        lv = ", ".join(f"{x['h']} m" for x in g.get("levels", []))
        l2 = g["lod2"]
        sbt = (f"set-back {g['setback']['depth']} m: {g['setback']['h_low']} -> {g['setback']['h_high']} m"
               if "setback" in g else "no set-back")
        row[2].set_title(f"guide: roof {g.get('roof')}, top {g.get('h_top')} m (LoD2 {l2.get('h_top') or '-'}), "
                         f"flat levels {lv or '-'}; confidence {g.get('confidence')}\n{sbt}; red = set-back, orange = lower "
                         f"part",
                         fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    log(f"sheet: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("area")
    ap.add_argument("--refresh", action="store_true", help="make mesh_dsm.npz again")
    ap.add_argument("--only", nargs="+", default=[], metavar="WAY")
    ap.add_argument("--show", nargs="+", default=[], metavar="WAY")
    ap.add_argument("--sheet", nargs="+", default=[], metavar="WAY")
    ap.add_argument("--obj", action="store_true", help="also write areas\\<area>\\mesh_guide.obj: the guide as blocks")
    ap.add_argument("--out", help="--sheet: the picture's path (default TRELLIS.2\\Claude outputs\\<area> mesh guide.png)")
    a = ap.parse_args()
    norm = lambda v: v if "/" in v else f"way/{v}"                    # noqa: E731
    only = {norm(v) for v in a.only + a.show + a.sheet}
    got = run(a.area, only=only or None, refresh=a.refresh, keep_win=bool(a.sheet))
    if got is None:
        return 1
    res, cen, _, terr = got
    adir = HERE / "areas" / a.area
    if not only:
        (adir / "mesh_guide.json").write_text(json.dumps({"area": a.area, "made": time.strftime("%Y-%m-%d %H:%M"),
                                                          "cell": CELL, "buildings": res}, separators=(",", ":")),
                                              encoding="utf-8")
        log(f"  -> {adir / 'mesh_guide.json'}")
        summary(res)
        if a.obj:
            export_obj(res, cen, terr, adir / "mesh_guide.obj")
    for osm in map(norm, a.show):
        g = {k: v for k, v in res.get(osm, {}).items() if k != "_win"}
        log(f"{osm}: " + json.dumps({k: v for k, v in g.items() if k != "zones"}, indent=1))
        for z in g.get("zones", []):
            log(f"   zone {z['kind']:5} h {z['h']:5.1f} m  {z['area']:7.1f} m2" +
                (f"  pitch {z['pitch']} deg facing {z['aspect']} deg" if z["kind"] == "slope" else ""))
    if a.sheet:
        path = Path(a.out) if a.out else HERE.parent / "TRELLIS.2" / "Claude outputs" / f"{a.area} mesh guide.png"
        sheet(res, cen, [norm(v) for v in a.sheet], path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
