r"""
mesh_heights.py - the top of the NRW 3D mesh (the textured model www.dz.nrw.de shows) on a 1 m grid over an area:
areas\<area>\mesh_top.npy + mesh_top.json (the highest mesh point in each 1 x 1 m cell, metres DHHN2016; NaN where
the mesh has no point). house.py checks the LoD2 roof heights against it (2026-12-18):
    - a LoD2 roof height that was not measured (entered by hand / a standard value, see describe.lod2_sources) and
      that the mesh contradicts is replaced by the mesh's height; a clearly higher block inside (a tower) becomes a
      part of its own
    - a measured (laser) height that the mesh contradicts is only reported (areas\<area>\lod2_check.json): the
      building may have changed since the scan, or trees stand over it

    python data\mesh_heights.py InnerRing
The mesh pieces come from areas\<area>\_mesh_cache (python mesh_colours.py InnerRing downloads them and then writes
the grid too). numpy only (Windows Python, or inside Blender: load()).
Data: Geobasis NRW 3D-Mesh, Datenlizenz Deutschland - Zero - 2.0.
"""
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]                         # the Automation folder (this script is in data)
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]   # (scripts in procedural\, data\, trellis\)


def log(*a):
    print(*a, flush=True)


def _box(n):
    x, y, z, w = n["obb"]["quaternion"]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    ext = np.abs(R) @ np.array(n["obb"]["halfSize"])
    c = np.array(n["obb"]["center"])
    return c - ext, c + ext


def write(adir, log=log):
    """the grid from the area's mesh cache -> True when written"""
    adir = Path(adir)
    cache = adir / "_mesh_cache"
    idx = cache / "index.json"
    if not idx.exists():
        log(f"mesh heights: no {idx} (python mesh_colours.py {adir.name} downloads the mesh first)")
        return False
    t0 = time.time()
    d = json.loads(idx.read_text())
    x0, y0, x1, y1 = (float(v) for v in d["key"])
    x0, y0 = float(np.floor(x0)), float(np.floor(y0))
    W, H = int(np.ceil(x1 - x0)) + 1, int(np.ceil(y1 - y0)) + 1
    G = np.full((H, W), -np.inf, np.float32)
    used = 0
    for n in d["nodes"]:
        g = cache / f"{n['mesh']['geometry']['resource']}.geo"
        if not g.exists():
            continue
        buf = g.read_bytes()
        vc = struct.unpack_from("<I", buf, 0)[0]
        P = np.frombuffer(buf, "<f4", vc * 3, 8).reshape(-1, 3).astype(np.float64) + np.array(n["obb"]["center"])
        i = np.floor(P[:, 0] - x0).astype(np.int64)
        j = np.floor(P[:, 1] - y0).astype(np.int64)
        ok = (i >= 0) & (i < W) & (j >= 0) & (j < H)
        np.maximum.at(G, (j[ok], i[ok]), P[ok, 2].astype(np.float32))
        used += 1
    G[~np.isfinite(G)] = np.nan
    np.save(adir / "mesh_top.npy", G)
    (adir / "mesh_top.json").write_text(json.dumps(
        {"x0": x0, "y0": y0, "w": W, "h": H, "cell": 1.0, "rows": "south to north (row j = N - y0)",
         "pieces": used, "filled": round(float(np.isfinite(G).mean()), 3),
         "source": "Geobasis NRW 3D-Mesh (highest point per 1 m cell), DHHN2016; Datenlizenz Deutschland - Zero - 2.0",
         "made": time.strftime("%Y-%m-%d %H:%M")}, indent=1))
    log(f"mesh heights: {W} x {H} m grid from {used} mesh pieces ({time.time() - t0:.0f} s) -> {adir / 'mesh_top.npy'}")
    return True


class MeshTop:
    """the grid: cells(ring) -> the cells inside an outline (E, N centres, z), z(E, N)"""
    def __init__(self, G, meta):
        self.G, self.x0, self.y0 = G, float(meta["x0"]), float(meta["y0"])
        self.h, self.w = G.shape

    def z(self, E, N):
        i = np.floor(np.asarray(E, float) - self.x0).astype(np.int64)
        j = np.floor(np.asarray(N, float) - self.y0).astype(np.int64)
        ok = (i >= 0) & (i < self.w) & (j >= 0) & (j < self.h)
        out = np.full(np.shape(i), np.nan, np.float32)
        out[ok] = self.G[j[ok], i[ok]]
        return out

    def cells(self, ring, inset=0.8):
        """cells whose centre lies inside the ring (UTM [(E, N), ...]) at least `inset` m from its edge
        -> (E (k,), N (k,), z (k,)) with NaN where the mesh has nothing"""
        R = np.asarray(ring, float)[:, :2]
        if len(R) > 1 and np.allclose(R[0], R[-1], rtol=0, atol=1e-6):
            R = R[:-1]
        lo, hi = R.min(0), R.max(0)
        xs = np.arange(np.floor(lo[0]) + 0.5, hi[0], 1.0)
        ys = np.arange(np.floor(lo[1]) + 0.5, hi[1], 1.0)
        if not len(xs) or not len(ys):
            return np.zeros(0), np.zeros(0), np.zeros(0)
        X, Y = np.meshgrid(xs, ys)
        X, Y = X.ravel(), Y.ravel()
        ins = np.zeros(len(X), bool)
        dmin = np.full(len(X), np.inf)
        for k in range(len(R)):
            a, b = R[k], R[(k + 1) % len(R)]
            ins ^= ((a[1] > Y) != (b[1] > Y)) & (X < (b[0] - a[0]) * (Y - a[1]) / ((b[1] - a[1]) + 1e-12) + a[0])
            e = b - a
            L2 = float(e @ e) or 1e-12
            t = np.clip(((X - a[0]) * e[0] + (Y - a[1]) * e[1]) / L2, 0, 1)
            dmin = np.minimum(dmin, np.hypot(X - a[0] - t * e[0], Y - a[1] - t * e[1]))
        m = ins & (dmin >= inset)
        return X[m], Y[m], self.z(X[m], Y[m])


def load(adir):
    """-> MeshTop, or None when the area has no mesh_top.npy"""
    adir = Path(adir)
    p, js = adir / "mesh_top.npy", adir / "mesh_top.json"
    if not p.exists() or not js.exists():
        return None
    return MeshTop(np.load(p), json.loads(js.read_text()))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    ok = write(HERE / "areas" / sys.argv[1])
    sys.exit(0 if ok else 1)
