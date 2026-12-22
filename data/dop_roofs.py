r"""
dop_roofs.py - the roof colour of every building of an area, measured on the NRW aerial photo (DOP, 10 cm, straight
down, fetched at 20 cm) - 2026-12-21. house.py uses it in its colour chain for roofs:  OSM roof:colour -> this photo -> the NRW mesh
(mesh_colours.py) -> the palette; a clear photo also overrules an OSM colour that contradicts it (an OSM "red" on a
slate roof). Python 3 with numpy + Pillow - or Blender's own Python (the bats do that; Blender then reads the photo):

    python data\dop_roofs.py InnerRing            -> areas\InnerRing\dop_roofs.json (+ the photo in _dop_cache\)
    python data\dop_roofs.py lieth --refresh      (download the photo again)
    "%BLENDER%" -b --factory-startup -P data\dop_roofs.py -- lieth

How: the photo (WMS nw_dop_rgb, 0.2 m pixels, 400 m tiles) under each OSM outline, 1 m in from its edges; pixels
left out: shadow (dark), glare (very light), solar panels (dark blue-black), trees (green). The median of the rest
is the roof's colour. The photo is hazy (pale): its colourfulness (CIE Lab chroma C of the median) decides, with
thresholds fitted on the OSM-tagged roofs of Lieth + the inner ring (2026-12-21: OSM red n=529 median C 15, 90 % > 6;
brown n=24 median 5; black / grey n=39 median 2, 90 % < 7.2):
    warm   >= 25 % of the pixels clearly red-brown (C >= 9, hue < 75 deg: red-orange-brown) and not half as many olive/green ones (sedum) - solar panels and dormers on a
           tiled roof cannot fake that; or the median C >= 9 with that hue (tone red if C >= 12, else brown)  clear
    grey   median C < 3.5 and < 8 % clearly red-brown pixels (anthracite, slate, gravel, metal)            clear
    green  a blue-green hue (140-230 deg: copper patina ~206; grass and trees ~100-130), C >= 6         clear
    else   not clear (dark brown, faded or mixed roofs - red tiles with grey dormers): house.py leaves them to OSM /
           the mesh. Clear also needs >= 100 pixels. Buildings over 20 m are left out: the photo is not a true
           orthophoto, tall roofs lean off their outline.
Data: Geobasis NRW DOP, Datenlizenz Deutschland - Zero - 2.0.
"""
import argparse
import io
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
try:
    from PIL import Image
except ImportError:                       # Blender's Python: no Pillow, Blender reads the JPEG
    Image = None

HERE = Path(__file__).resolve().parents[1]
WMS = "https://www.wms.nrw.de/geobasis/wms_nw_dop"
RES, TILE = 0.2, 400                      # m a pixel, m a tile
INSET = 1.0                               # m in from the outline
TALL = 20.0                               # m: taller buildings lean in the photo -> not measured
CLEAR_N = 100
C_GREY, C_WARM, C_RED, C_GREEN = 3.5, 9.0, 12.0, 6.0
VERSION = 3
WARM_H = 75          # red / brown tiles are 20-50 deg in Lab; sedum, moss and grass are olive, 80-130 deg


def log(*a):
    print(*a, flush=True)


def to_lab(c):
    """sRGB 0-1 (..., 3) -> CIE Lab (D65)"""
    c = np.asarray(c, float)
    lin = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def families(P):
    """pixels (n, 3) -> family per pixel: 0 grey, 1 warm, 2 green"""
    lab = to_lab(P)
    C = np.hypot(lab[:, 1], lab[:, 2])
    h = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360
    fam = np.ones(len(P), int)
    fam[(C < 8) | ((h >= 200) & (h < 330))] = 0
    fam[(C >= 8) & (h >= 100) & (h < 200)] = 2
    return fam


def read_rgb(f):
    """JPEG -> float32 (rows top-down, cols, 3) 0-1, sRGB as stored"""
    if Image is not None:
        return np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0
    import bpy                                                          # noqa: PLC0415
    img = bpy.data.images.load(str(f), check_existing=False)
    w, h = img.size
    a = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(a)                                           # byte image: the stored values / 255, bottom row first
    bpy.data.images.remove(img)
    return a.reshape(h, w, 4)[::-1, :, :3].copy()


class Photo:
    """the DOP of a box, in 400 m tiles (downloaded once into cache)"""
    def __init__(self, box, cache, refresh=False):
        x0, y0, x1, y1 = box
        self.tiles = []
        cache.mkdir(parents=True, exist_ok=True)
        for tx in range(int(math.floor(x0 / TILE) * TILE), int(x1) + 1, TILE):
            for ty in range(int(math.floor(y0 / TILE) * TILE), int(y1) + 1, TILE):
                f = cache / f"dop_{tx}_{ty}.jpg"
                if refresh or not f.exists():
                    url = (f"{WMS}?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=nw_dop_rgb&STYLES=&CRS=EPSG:25832"
                           f"&BBOX={tx},{ty},{tx + TILE},{ty + TILE}&WIDTH={int(TILE / RES)}&HEIGHT={int(TILE / RES)}"
                           f"&FORMAT=image/jpeg")
                    for k in range(4):
                        try:
                            data = urllib.request.urlopen(url, timeout=120).read()
                            if Image is not None:
                                Image.open(io.BytesIO(data)).verify()
                            elif data[:2] != b"\xff\xd8" or len(data) < 10000:
                                raise ValueError(f"not a JPEG: {data[:120]!r}")
                            break
                        except Exception as ex:                          # noqa: BLE001
                            if k == 3:
                                raise
                            log(f"  retry {f.name}: {ex}")
                            time.sleep(3 + 3 * k)
                    f.write_bytes(data)
                    log(f"  photo {f.name}")
                self.tiles.append((tx, ty, read_rgb(f)))

    def sample(self, X, Y):
        out = np.full((len(X), 3), np.nan, np.float32)
        for x0, y0, im in self.tiles:
            m = (X >= x0) & (X < x0 + TILE) & (Y >= y0) & (Y < y0 + TILE)
            if m.any():
                c = ((X[m] - x0) / RES).astype(int)
                r = ((y0 + TILE - Y[m]) / RES).astype(int)
                ok = (c >= 0) & (c < im.shape[1]) & (r >= 0) & (r < im.shape[0])
                idx = np.nonzero(m)[0][ok]
                out[idx] = im[r[ok], c[ok]]
        return out


def inside(X, Y, R):
    c = np.zeros(X.shape, bool)
    for k in range(len(R) - 1):
        (ax, ay), (bx, by) = R[k], R[k + 1]
        m = (ay > Y) != (by > Y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = ax + (Y - ay) * (bx - ax) / (by - ay)
        c ^= m & (X < xi)
    return c


def ring_dist(X, Y, R):
    d = np.full(X.shape, np.inf)
    for k in range(len(R) - 1):
        a, b = R[k], R[k + 1]
        e = b - a
        L2 = float(e @ e) or 1e-12
        t = np.clip(((X - a[0]) * e[0] + (Y - a[1]) * e[1]) / L2, 0, 1)
        d = np.minimum(d, np.hypot(X - a[0] - t * e[0], Y - a[1] - t * e[1]))
    return d


def measure(photo, ring, step=RES):
    """one outline -> {"n", "share": [grey, warm, green], "fam", "colour", "clear"} or None"""
    R = np.asarray(ring, float)[:, :2]
    if not np.allclose(R[0], R[-1]):
        R = np.vstack([R, R[:1]])
    lo, hi = R.min(0), R.max(0)
    X, Y = np.meshgrid(np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step))
    X, Y = X.ravel(), Y.ravel()
    m = inside(X, Y, R)
    X, Y = X[m], Y[m]
    m = ring_dist(X, Y, R) >= INSET
    if m.sum() < 30:
        return None
    P = photo.sample(X[m], Y[m])
    P = P[np.isfinite(P).all(1)]
    lum = P @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    r, g, b = P[:, 0], P[:, 1], P[:, 2]
    keep = (lum >= 0.13) & (lum <= 0.92)                                   # shadow, glare
    keep &= ~((b > r - 0.01) & (lum < 0.40) & (b > g - 0.03))              # solar panels
    keep &= ~((g > r + 0.03) & (g > b + 0.03) & (lum < 0.75))              # trees / grass
    P = P[keep]
    if len(P) < 30:
        return None
    lab = to_lab(P)
    Cp = np.hypot(lab[:, 1], lab[:, 2])
    hp_ = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360
    strong = (Cp >= C_WARM) & ((hp_ < WARM_H) | (hp_ >= 330))          # clearly red-brown pixels (not olive sedum / grass)
    sw = float(strong.mean())
    veg = float(((Cp >= C_WARM) & (hp_ >= WARM_H) & (hp_ < 200)).mean())  # olive / green: sedum, moss, grass
    col = np.median(P, 0)
    L, a, b = (float(v) for v in to_lab(col))
    C, h = float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)) % 360)
    warm_h = h < WARM_H or h >= 330
    if 140 <= h < 230 and C >= C_GREEN:
        fam, clear = "green", True
    elif sw >= 0.25 and veg < 0.5 * sw:                                # tiles (with panels / dormers on them)
        fam, clear = "warm", True
        col = np.median(P[strong], 0)
        L, a, b = (float(v) for v in to_lab(col))
        C, h = float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)) % 360)
    elif C < C_GREY and sw < 0.08:
        fam, clear = "grey", True
    elif C >= C_WARM and warm_h:
        fam, clear = "warm", True
    else:
        fam, clear = ("warm" if warm_h and C >= 5.5 else "grey"), False
    share = np.bincount(families(P), minlength=3) / len(P)
    return {"n": int(len(P)), "fam": fam, "tone": ("red" if C >= C_RED else "brown") if fam == "warm" else fam,
            "clear": bool(clear and len(P) >= CLEAR_N), "colour": [round(float(v), 3) for v in col],
            "L": round(L, 1), "C": round(C, 1), "h": round(h), "red_share": round(sw, 3), "green_share": round(veg, 3),
            "share": [round(float(s), 3) for s in share]}


def run(area, refresh=False):
    adir = HERE / "areas" / area
    cen = json.loads((adir / "census.json").read_text(encoding="utf-8"))
    rings = [np.asarray(f["outer"][0], float)[:, :2] for f in cen["buildings"]]
    lo = np.min([R.min(0) for R in rings], 0) - 10
    hi = np.max([R.max(0) for R in rings], 0) + 10
    t0 = time.time()
    photo = Photo((lo[0], lo[1], hi[0], hi[1]), adir / "_dop_cache", refresh)
    out, n_tall, n_none = {}, 0, 0
    for f in cen["buildings"]:
        if (f.get("h_top") or 0) > TALL:
            n_tall += 1
            continue
        r = measure(photo, f["outer"][0])
        if r is None:
            n_none += 1
            continue
        out[f["osm"]] = r
    res = {"version": VERSION, "made": time.strftime("%Y-%m-%d %H:%M"), "res_m": RES, "inset_m": INSET,
           "clear": {"n": CLEAR_N, "grey_below_C": C_GREY, "warm_from_C": C_WARM, "red_from_C": C_RED, "green_from_C": C_GREEN},
           "tall_m": TALL,
           "source": "Geobasis NRW DOP (WMS nw_dop_rgb), Datenlizenz Deutschland - Zero - 2.0", "roofs": out}
    (adir / "dop_roofs.json").write_text(json.dumps(res, indent=0), encoding="utf-8")
    fams = {}
    for r in out.values():
        if r["clear"]:
            fams[r["fam"]] = fams.get(r["fam"], 0) + 1
    log(f"{area}: {len(out)} roofs measured on the photo ({sum(fams.values())} clear: " +
        ", ".join(f"{k} {v}" for k, v in sorted(fams.items())) + f"), {n_tall} taller than {TALL:g} m left out, "
        f"{n_none} too small / hidden; {time.time() - t0:.0f} s -> {adir / 'dop_roofs.json'}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("area")
    ap.add_argument("--refresh", action="store_true", help="download the photo again")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    if not (HERE / "areas" / a.area / "census.json").exists():
        sys.exit(f"no areas\\{a.area}\\census.json")
    run(a.area, a.refresh)


if __name__ == "__main__":
    main()
