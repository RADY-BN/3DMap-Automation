"""terrain.py - the ground of an area: NRW DGM1 (digital terrain model, 1 m grid, Geobasis NRW, Datenlizenz
Deutschland - Zero - 2.0). Used by place_area.py / house.py: a building on a slope gets its ground floor at street
level (LoD2 only gives one ground height per building: its lowest point), and the Blender scene gets the terrain as
a surface, so a building standing too high or too low shows.

    python terrain.py InnerRing              -> areas\\InnerRing\\dgm1.npy + dgm1.json   (once; ~5 MB per km2)
    python terrain.py InnerRing --refresh    download again
mapgen_area.py runs it at the end of its census step (no network: skipped, the houses are built as before).

WCS https://www.wcs.nrw.de/geobasis/wcs_nw_dgm (COVERAGEID nw_dgm, uncompressed float32 GeoTIFF), tiles of at most
1000 x 1000 m. Windows Python + numpy; load() also works inside Blender (numpy only, no network).
"""
import argparse
import json
import math
import os
import ssl
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WCS = "https://www.wcs.nrw.de/geobasis/wcs_nw_dgm"
UA = "MapGen terrain.py (research, Paderborn University)"
MARGIN = 80.0                 # m around the area box
TILE = 1000.0                 # m per WCS request
CELL = 1.0                    # m (DGM1)


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- download
def read_tiff(data):
    """uncompressed float32 GeoTIFF -> (array rows north -> south, x of the west edge, y of the north edge, cell)"""
    bo = {b"II": "<", b"MM": ">"}.get(data[:2])
    if bo is None or struct.unpack(bo + "H", data[2:4])[0] != 42:
        raise ValueError("not a TIFF (the server sent: %r)" % data[:160])
    off = struct.unpack(bo + "I", data[4:8])[0]
    n = struct.unpack(bo + "H", data[off:off + 2])[0]
    size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 11: 4, 12: 8, 16: 8}
    code = {1: "B", 3: "H", 4: "I", 5: "II", 11: "f", 12: "d", 16: "Q"}
    tags = {}
    for i in range(n):
        tag, typ, cnt = struct.unpack(bo + "HHI", data[off + 2 + 12 * i: off + 10 + 12 * i])
        nb = size.get(typ, 1) * cnt
        p = off + 10 + 12 * i if nb <= 4 else struct.unpack(bo + "I", data[off + 10 + 12 * i: off + 14 + 12 * i])[0]
        if typ in code:
            fmt = bo + code[typ] * cnt
            tags[tag] = struct.unpack(fmt, data[p:p + struct.calcsize(fmt)])
    w, h = tags[256][0], tags[257][0]
    if tags.get(259, (1,))[0] != 1:
        raise ValueError("compressed TIFF (ask the WCS with GEOTIFF:COMPRESSION=None)")
    if tags.get(258, (32,))[0] != 32 or tags.get(339, (3,))[0] != 3:
        raise ValueError("not float32")
    raw = b"".join(data[o:o + c] for o, c in zip(tags[273], tags[279]))
    a = np.frombuffer(raw[:4 * w * h], dtype=bo + "f4").reshape(h, w).astype(np.float32)
    tie, scale = tags.get(33922), tags.get(33550)
    if not tie or not scale:
        raise ValueError("no georeference in the TIFF")
    return a, float(tie[3]), float(tie[4]), float(scale[0])


def fetch(e0, n0, e1, n1, tries=3, timeout=120):
    url = (f"{WCS}?SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage&COVERAGEID=nw_dgm&FORMAT=image/tiff"
           f"&GEOTIFF:COMPRESSION=None&SUBSET=x({e0:.0f},{e1:.0f})&SUBSET=y({n0:.0f},{n1:.0f})")
    ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE") or None)
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
                return read_tiff(r.read())
        except Exception as ex:                                          # noqa: BLE001
            last = ex
            time.sleep(2 + 3 * k)
    raise RuntimeError(f"DGM download failed: {last}")


def box_of(adir):
    """the area box in UTM 32 (from area.json, else from the census) + MARGIN, on whole metres"""
    area = json.loads((adir / "area.json").read_text(encoding="utf-8"))
    ring = np.asarray(area["utm"], float)
    e0, n0 = np.floor(ring.min(0) - MARGIN)
    e1, n1 = np.ceil(ring.max(0) + MARGIN)
    return float(e0), float(n0), float(e1), float(n1)


def download(adir, log=log):
    e0, n0, e1, n1 = box_of(adir)
    W, H = int(round((e1 - e0) / CELL)), int(round((n1 - n0) / CELL))
    out = np.full((H, W), np.nan, np.float32)                          # rows north -> south
    k = 0
    for te in np.arange(e0, e1, TILE):
        for tn in np.arange(n0, n1, TILE):
            a, x0, y0, cs = fetch(te, tn, min(te + TILE, e1), min(tn + TILE, n1))
            k += 1
            c0, r0 = int(round((x0 - e0) / CELL)), int(round((n1 - y0) / CELL))
            h, w = a.shape
            rr, cc = slice(max(r0, 0), min(r0 + h, H)), slice(max(c0, 0), min(c0 + w, W))
            out[rr, cc] = a[rr.start - r0:rr.stop - r0, cc.start - c0:cc.stop - c0]
    bad = ~np.isfinite(out) | (out < -100) | (out > 3000)
    if bad.any():                                                      # (no data: take the nearest value)
        out[bad] = np.nan
        for _ in range(200):
            m = np.isnan(out)
            if not m.any():
                break
            pad = np.pad(out, 1, mode="edge")
            nb = np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
            fill = np.nanmean(np.where(np.isnan(nb), np.nan, nb), axis=0) if np.isfinite(nb).any() else None
            out[m] = fill[m]
        out[np.isnan(out)] = float(np.nanmedian(out))
    np.save(adir / "dgm1.npy", out)
    meta = {"x0": e0, "y0": n1, "cell": CELL, "w": W, "h": H, "rows": "north to south",
            "z_min": round(float(out.min()), 2), "z_max": round(float(out.max()), 2),
            "source": "DGM1 Geobasis NRW (WCS wcs_nw_dgm, nw_dgm), terrain height DHHN2016; Datenlizenz Deutschland - Zero - 2.0",
            "made": time.strftime("%Y-%m-%d %H:%M")}
    (adir / "dgm1.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(f"terrain: {W} x {H} m from {k} WCS tile(s), {meta['z_min']} - {meta['z_max']} m -> {adir / 'dgm1.npy'}")
    return meta


def ensure(adir, refresh=False, log=log):
    """download the DGM for the area unless it is there; -> True when there is one"""
    adir = Path(adir)
    if not refresh and (adir / "dgm1.npy").is_file() and (adir / "dgm1.json").is_file():
        return True
    try:
        download(adir, log)
        return True
    except Exception as ex:                                              # noqa: BLE001
        log(f"terrain: not downloaded ({ex}) - houses are built without it")
        return False


# ----------------------------------------------------------------------------- use (also inside Blender)
class Terrain:
    """the DGM of an area: z(E, N) bilinear (UTM 32, DHHN2016 heights)"""

    def __init__(self, a, meta):
        self.a, self.x0, self.y0, self.cell = a, float(meta["x0"]), float(meta["y0"]), float(meta["cell"])
        self.h, self.w = a.shape

    def z(self, E, N):
        E, N = np.asarray(E, float), np.asarray(N, float)
        fx = (E - self.x0) / self.cell - 0.5                           # cell centres
        fy = (self.y0 - N) / self.cell - 0.5
        x0 = np.clip(np.floor(fx).astype(int), 0, self.w - 2)
        y0 = np.clip(np.floor(fy).astype(int), 0, self.h - 2)
        tx, ty = np.clip(fx - x0, 0, 1), np.clip(fy - y0, 0, 1)
        a = self.a
        return ((a[y0, x0] * (1 - tx) + a[y0, x0 + 1] * tx) * (1 - ty) +
                (a[y0 + 1, x0] * (1 - tx) + a[y0 + 1, x0 + 1] * tx) * ty)

    def covers(self, E, N, pad=2.0):
        return (self.x0 + pad <= E <= self.x0 + self.w * self.cell - pad and
                self.y0 - self.h * self.cell + pad <= N <= self.y0 - pad)

    def around(self, ring, out=1.2, step=1.0):
        """terrain heights just outside an outline ring [(E, N), ...] (counter-clockwise or not) -> array"""
        R = np.asarray(ring, float)[:, :2]
        if len(R) > 1 and np.allclose(R[0], R[-1]):
            R = R[:-1]
        s = 1.0 if 0.5 * np.sum(R[:, 0] * np.roll(R[:, 1], -1) - np.roll(R[:, 0], -1) * R[:, 1]) > 0 else -1.0
        pts = []
        for a, b in zip(R, np.roll(R, -1, 0)):
            L = float(np.hypot(*(b - a)))
            if L < 1e-6:
                continue
            u = (b - a) / L
            nout = s * np.array([u[1], -u[0]])
            for t in np.linspace(0.0, L, max(2, int(L / step) + 1)):
                pts.append(a + u * t + nout * out)
        P = np.asarray(pts)
        return self.z(P[:, 0], P[:, 1])


def load(adir):
    """the area's Terrain, or None when it has no dgm1.npy"""
    adir = Path(adir)
    if not (adir / "dgm1.npy").is_file() or not (adir / "dgm1.json").is_file():
        return None
    meta = json.loads((adir / "dgm1.json").read_text(encoding="utf-8"))
    return Terrain(np.load(adir / "dgm1.npy"), meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("area")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    adir = HERE / "areas" / a.area
    if not (adir / "area.json").is_file():
        sys.exit(f"no {adir / 'area.json'} - run mapgen_area.py {a.area} ... first")
    ok = ensure(adir, refresh=a.refresh)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
