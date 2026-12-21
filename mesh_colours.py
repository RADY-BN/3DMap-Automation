r"""
mesh_colours.py - the real colours of every house of an area, measured on the NRW 3D mesh (the textured model
www.dz.nrw.de shows: aerial photos draped over the city, 10 cm texture): roof, walls, ground floor and upper floors
apart (a clinker ground floor under render shows).

    python mesh_colours.py lieth                 -> areas\lieth\mesh_colours.json
    python mesh_colours.py lieth --nrw-script ..\3DMap\nrw_mesh.py
then  blender -b -P place_area.py -- lieth --procedural ...  (house.style_plan takes the colours: each house's wall
and roof get the closest colour of the palette, brick walls clinker, a clinker ground floor where measured)

How, per house (census outline = OSM, heights = NRW LoD2 via census.json):
    roof   mesh triangles facing up (normal z > 0.4) inside the outline (30 cm in), above the eaves - 0.5 m
    walls  upright triangles (|normal z| < 0.3) within 1.5 m of the outline, facing out of it, between 30 cm over
           the ground and 20 cm under the eaves, not inside a neighbour; ground floor (< 2.4 m) and upper (> 2.8 m)
    colour 4 texture samples per triangle (by area); leaves (green) and deep shadow left out; the lighter part (above
           the 35th percentile) -> median colour, per facade direction (8) / roof slope direction (4); the colour is
           the SUNLIT side's (the lightest direction with enough samples: walls in shade read dark and blue); a gain
           for the whole area brings the lightest walls (white render) to ~0.90
The mesh pieces (finest level, ~55 m; Lieth: 203 pieces, ~72 MB) are kept in areas\<area>\_mesh_cache.
Needs numpy, Pillow (pip install pillow) and nrw_mesh.py (next to this script, or ..\3DMap\nrw_mesh.py).
At the end it also writes areas\<area>\mesh_top.npy (mesh_heights.py: the mesh's top on a 1 m grid, for the heights).
Data: Geobasis NRW 3D-Mesh, Datenlizenz Deutschland - Zero - 2.0.
"""
import argparse
import concurrent.futures as cf
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]   # (scripts in procedural\, data\, trellis\)


def log(*a):
    print(*a, flush=True)


def load_nrw(path=None):
    cands = [path] if path else [HERE / "nrw_mesh.py", HERE.parent / "3DMap" / "nrw_mesh.py"]
    for c in cands:
        if c and Path(c).is_file():
            spec = importlib.util.spec_from_file_location("nrw_mesh", str(c))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    sys.exit("nrw_mesh.py not found (looked in: " + ", ".join(str(c) for c in cands) + ") - give it with --nrw-script")


def decode_jpeg(jpg):
    """jpeg bytes -> uint8 array (rows top-down)"""
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))


def inside(px, py, R):
    """points inside the closed ring R (even-odd), vectorised"""
    R = np.asarray(R, float)
    res = np.zeros(len(px), bool)
    for (ax, ay), (bx, by) in zip(R[:-1], R[1:]):
        c = (ay > py) != (by > py)
        xi = (bx - ax) * (py - ay) / np.where(by - ay == 0, 1e-12, by - ay) + ax
        res ^= c & (px < xi)
    return res


def edge_dist(px, py, R):
    """distance to the ring and the outward normal (ring counter-clockwise) of the nearest edge"""
    R = np.asarray(R, float)
    best = np.full(len(px), 1e9)
    nrm = np.zeros((len(px), 2))
    for (ax, ay), (bx, by) in zip(R[:-1], R[1:]):
        ex, ey = bx - ax, by - ay
        L2 = ex * ex + ey * ey
        if L2 < 1e-6:
            continue
        t = np.clip(((px - ax) * ex + (py - ay) * ey) / L2, 0, 1)
        d = np.hypot(px - (ax + t * ex), py - (ay + t * ey))
        m = d < best
        best[m] = d[m]
        L = np.sqrt(L2)
        nrm[m] = (ey / L, -ex / L)
    return best, nrm


def lum3(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def ccw(R):
    R = [tuple(p) for p in R]
    if R[0] != R[-1]:
        R.append(R[0])
    a = sum(R[i][0] * R[i + 1][1] - R[i + 1][0] * R[i][1] for i in range(len(R) - 1))
    return R if a > 0 else R[::-1]


def robust(rgb, w, keep_from=0.35):
    """the colour of a surface from its samples: no leaves, no deep shadow, the sunlit part, weighted median"""
    if len(rgb) < 12:
        return None
    r, g_, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    lum = 0.2126 * r + 0.7152 * g_ + 0.0722 * b
    green = (g_ > r + 0.025) & (g_ > b + 0.01)
    ok = ~green & (lum > 0.06)
    if ok.sum() < 10:
        return None
    rgb, w, lum = rgb[ok], w[ok], lum[ok]
    lit = lum >= np.quantile(lum, keep_from)
    rgb, w = rgb[lit], w[lit]
    out = []
    for k in range(3):
        o = np.argsort(rgb[:, k])
        cw = np.cumsum(w[o])
        out.append(float(rgb[o[np.searchsorted(cw, cw[-1] / 2)], k]))
    return [round(v, 4) for v in out], int(len(rgb))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("area")
    ap.add_argument("--nrw-script")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", help="mesh pieces folder (default areas\\<area>\\_mesh_cache)")
    a = ap.parse_args()
    adir = HERE / "areas" / a.area
    cen = json.loads((adir / "census.json").read_text(encoding="utf-8"))
    nm = load_nrw(a.nrw_script)
    houses = [f for f in cen["buildings"] if f["type"] != "G" and f.get("z_ground") is not None]
    U = np.asarray(cen["utm"], float)
    area = (U[:, 0].min() - 30, U[:, 1].min() - 30, U[:, 0].max() + 30, U[:, 1].max() + 30)
    cache = Path(a.cache) if a.cache else adir / "_mesh_cache"
    cache.mkdir(parents=True, exist_ok=True)
    idx_file = cache / "index.json"
    key = [round(v, 1) for v in area]
    picked = None
    if idx_file.exists():
        saved = json.loads(idx_file.read_text())
        if saved.get("key") == key:
            picked = saved["nodes"]
    if picked is None:
        log("reading the mesh index ...")
        picked = nm.select(nm.Tree(a.workers), area, 0.0)
        idx_file.write_text(json.dumps({"key": key, "nodes": picked}))
    log(f"{len(picked)} mesh pieces; downloading the missing ones into {cache} ...")
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda n: nm.download_piece(str(cache), n), picked))
    log(f"  ready ({time.time() - t0:.0f} s)")

    # every building's outline (for "inside a neighbour"), houses with their heights
    every = []
    for f in cen["buildings"]:
        R = np.asarray(ccw(f["outer"][0]), float)
        every.append((f["osm"], R, R.min(0), R.max(0)))
    H = []
    for f in houses:
        R = np.asarray(ccw(f["outer"][0]), float)
        zg = f["z_ground"]
        eaves = zg + (f.get("h_eaves") or 3.0)
        H.append({"f": f, "R": R, "lo": R.min(0) - 2, "hi": R.max(0) + 2, "zg": zg, "eaves": eaves,
                  "roof": [], "low": [], "up": []})
    log(f"sampling {len(H)} houses ...")
    t0 = time.time()
    for k, n in enumerate(picked):
        lo, hi = nm.box(n)
        mine = [h for h in H if h["lo"][0] < hi[0] and h["hi"][0] > lo[0] and h["lo"][1] < hi[1] and h["hi"][1] > lo[1]]
        if not mine:
            continue
        pos, uv, jpg = nm.read_piece(str(cache), n)
        img = decode_jpeg(jpg).astype(np.float32) / 255
        th, tw = img.shape[:2]
        P = pos.reshape(-1, 3, 3)
        UV = np.asarray(uv, np.float64).reshape(-1, 3, 2)
        C = P.mean(1)
        nr = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        area_ = np.linalg.norm(nr, axis=1) / 2
        nz = nr[:, 2] / np.maximum(2 * area_, 1e-12)
        nxy = nr[:, :2] / np.maximum(2 * area_, 1e-12)[:, None]

        def colours(sel):
            """4 texture samples per triangle: the centre and half way to each corner"""
            uvc = UV[sel].mean(1)
            pts = [uvc] + [(uvc + UV[sel][:, j]) / 2 for j in range(3)]
            out = []
            for q in pts:
                x = np.clip((q[:, 0] % 1.0) * tw, 0, tw - 1).astype(int)
                y = np.clip((q[:, 1] % 1.0) * th, 0, th - 1).astype(int)
                out.append(img[y, x])
            return np.concatenate(out), np.tile(area_[sel] / 4, 4)

        for h in mine:
            m = (C[:, 0] > h["lo"][0]) & (C[:, 0] < h["hi"][0]) & (C[:, 1] > h["lo"][1]) & (C[:, 1] < h["hi"][1])
            if not m.any():
                continue
            ids = np.nonzero(m)[0]
            cx, cy, cz = C[ids, 0], C[ids, 1], C[ids, 2]
            ins = inside(cx, cy, h["R"])
            d, on = edge_dist(cx, cy, h["R"])
            roof = ins & (d > 0.3) & (nz[ids] > 0.4) & (cz > h["eaves"] - 0.5)
            out_dot = (nxy[ids] * on).sum(1)
            wall = (np.abs(nz[ids]) < 0.3) & (d < 1.5) & (out_dot > 0.4) & (cz > h["zg"] + 0.3) & (cz < h["eaves"] - 0.2)
            if wall.any():                                             # not inside another building
                wi = np.nonzero(wall)[0]
                for osm, R2, lo2, hi2 in every:
                    if osm == h["f"]["osm"] or hi2[0] < cx[wi].min() or lo2[0] > cx[wi].max() or \
                            hi2[1] < cy[wi].min() or lo2[1] > cy[wi].max():
                        continue
                    ii = inside(cx[wi], cy[wi], R2)
                    if ii.any():
                        dd, _ = edge_dist(cx[wi][ii], cy[wi][ii], R2)
                        bad = wi[ii][dd > 0.3]
                        wall[bad] = False
            if roof.any():                                             # by slope direction (4 bins)
                rb = (np.round(np.degrees(np.arctan2(nxy[ids][:, 0], nxy[ids][:, 1])) / 90) % 4).astype(int)
                for b in np.unique(rb[roof]):
                    h["roof"].append((b, colours(ids[roof & (rb == b)])))
            wb = (np.round(np.degrees(np.arctan2(on[:, 0], on[:, 1])) / 45) % 8).astype(int)   # facade direction
            for band, zlo, zhi in (("low", h["zg"] + 0.3, h["zg"] + 2.4), ("up", h["zg"] + 2.8, h["eaves"] - 0.2)):
                s = wall & (cz >= zlo) & (cz < zhi)
                for b in np.unique(wb[s]):
                    h[band].append((b, colours(ids[s & (wb == b)])))
        if (k + 1) % 25 == 0:
            log(f"  {k + 1}/{len(picked)} pieces ({time.time() - t0:.0f} s)")

    def by_bin(items):
        """{direction bin: (colour, n)} for the samples of each facade / slope direction"""
        out = {}
        for b in sorted({b for b, _ in items}):
            rgb = np.concatenate([c for bb, (c, _) in items if bb == b])
            w = np.concatenate([w for bb, (_, w) in items if bb == b])
            got = robust(rgb, w)
            if got:
                out[int(b)] = got
        return out

    def lit(bins, need):
        """the sunlit side: the lightest direction with enough samples (shaded sides read dark and blue)"""
        ok = {b: v for b, v in bins.items() if v[1] >= need} or bins
        if not ok:
            return None, None
        b = max(ok, key=lambda k: lum3(ok[k][0]))
        return b, ok[b]

    res = {}
    for h in H:
        rec = {}
        rb = by_bin(h["roof"])
        b, got = lit(rb, 30)
        if got:
            rec["roof"], rec["roof_n"] = got
            rec["roof_sides"] = {str(k): v[0] for k, v in rb.items()}
        lo_b, up_b = by_bin(h["low"]), by_bin(h["up"])
        allb = by_bin(h["low"] + h["up"])
        b, got = lit(allb, 20)
        if got:
            rec["wall"], rec["wall_n"] = got
            rec["wall_dir_deg"] = b * 45
            for key_, bins in (("low", lo_b), ("up", up_b)):              # the same side, ground floor / upper
                if b in bins and bins[b][1] >= 8:
                    rec[key_], rec[key_ + "_n"] = bins[b]
            rec["wall_sides"] = {str(k * 45): v[0] for k, v in allb.items()}
        res[h["f"]["osm"]] = rec
    # one gain for the area: the lightest walls (white render; 90th percentile of the walls' lightness) -> 0.90
    lw = [lum3(r["wall"]) for r in res.values() if "wall" in r]
    gain = float(np.clip(0.90 / np.quantile(lw, 0.9), 1.0, 2.0)) if lw else 1.0
    out = {"area": a.area, "made": time.strftime("%Y-%m-%d %H:%M"), "gain": round(gain, 3),
           "source": "Geobasis NRW 3D-Mesh (" + nm.SERVICE + "), Datenlizenz Deutschland - Zero - 2.0",
           "note": "measured colours, sRGB 0-1, before the gain; house.style_plan multiplies by gain and picks the closest "
                   "palette colour", "houses": res}
    (adir / "mesh_colours.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    n_roof = sum(1 for r in res.values() if "roof" in r)
    n_wall = sum(1 for r in res.values() if "wall" in r)
    log(f"{len(res)} houses: roof colour {n_roof}, wall colour {n_wall}; gain {gain:.2f} -> {adir / 'mesh_colours.json'}")
    try:                                                              # the mesh's heights too (mesh_heights.py: roof
        import mesh_heights                                           # heights LoD2 did not measure, 2026-12-18)
        mesh_heights.write(adir, log=log)
    except Exception as ex:                                           # noqa: BLE001
        log(f"mesh heights not written: {ex}  (later: python data\\mesh_heights.py {a.area})")


if __name__ == "__main__":
    main()
