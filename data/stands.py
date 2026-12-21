r"""
stands.py - does a building really stand on this OSM outline, and is it worth a model of its own?
Used by mapgen_auto.py (step prepare, before any picture is made). Pure Python, no numpy.

Why: OSM (and the cadastre) map many things as "building" that are no building in a driving simulator: a glass
canopy or a balcony stack on the back of a house, the flat roof of a half-sunk garage, a container, a carport.
The NRW 3D mesh cut-out of such an outline is a blob (a neighbour's eaves, trees, the slope), and its "height"
(top of everything in the cut-out and its 2.5 m strip, above the lowest ground at the walls) was 4.5-9.7 m for
things that are 2.4-4.5 m high - so they passed the old 2 m test, and Qwen + TRELLIS drew a whole house there.

How: the nDOM of Geobasis NRW (normalised surface model = height above the terrain, 0.5 m grid, summer flight;
WCS www.wcs.nrw.de/geobasis/wcs_nw_ndom, Datenlizenz Deutschland - Zero - 2.0) is read for the outline and the
buildings it shares walls with. Height = median of the cells at least 1 m inside the outline (all cells if fewer
than 8 are), so a taller neighbour's wall or eaves next to the line does not count.

Verdict (only for outlines OSM gives no identity: no name, address, shop, amenity, ...):
  nothing stands   height < 2.0 m                                   a yard, a ramp, gone, covered at ground level
  low and small    height < 3.0 m and area < 60 m2                  garage, carport, shed, container, low roof
  annex            area <= 40 m2, <= 4.5 m deep, shares a wall with a building at least 2.5x its area and
                   at least 1 m higher                              canopy, balcony stack, conservatory, porch
mapgen_auto.py --keep way/<id> makes one anyway. A low and small one that is a garage / carport in OSM or stands
against a neighbour gets a plain low block instead (filler.py), so a row of houses has no hole.

    python data\stands.py way/261755009 way/261754960         measure, print the verdict, keep it in building.json
    python data\stands.py --all                               every building in the buildings folder
    python data\stands.py --all --refresh                     measure again (else the kept measure is used)
"""
import argparse
import json
import math
import os
import struct
import sys
import urllib.request
import ssl

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the Automation folder (this script is in data)
sys.path[:0] = [p for p in (os.path.normpath(os.path.join(HERE, d)) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]
VERSION = 1
WCS = "https://www.wcs.nrw.de/geobasis/wcs_nw_ndom"
UA = "mapgen-automation/1.0 (one building per request; Uni Paderborn research)"
RES = 0.5                       # m: nDOM grid
INSET = 1.0                     # m: cells this far inside the outline give the height
MIN_CELLS = 8
NOTHING = 2.0                   # m
LOW, SMALL = 3.0, 60.0          # m, m2
ANNEX_AREA, ANNEX_DEPTH = 40.0, 4.5
ANNEX_BIGGER, ANNEX_HIGHER = 2.5, 1.0
IDENTITY = ("name", "addr:housenumber", "shop", "amenity", "tourism", "historic", "office", "craft", "leisure",
            "man_made", "railway", "public_transport", "heritage")
KINDS_KEPT = {"kiosk", "church", "chapel", "cathedral", "shrine", "temple", "mosque", "synagogue", "train_station",
              "transportation", "toilets", "service"}


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- ETRS89 / UTM zone 32N (EPSG:25832)

def to_utm32(lat, lon):
    """Krueger series (GRS80), mm-exact in the zone"""
    a, f = 6378137.0, 1 / 298.257222101
    k0, lon0, E_off = 0.9996, math.radians(9.0), 500000.0
    n = f / (2 - f)
    A = a / (1 + n) * (1 + n * n / 4 + n ** 4 / 64)
    al = [n / 2 - 2 * n * n / 3 + 5 * n ** 3 / 16, 13 * n * n / 48 - 3 * n ** 3 / 5, 61 * n ** 3 / 240]
    phi, lam = math.radians(lat), math.radians(lon) - lon0
    e = math.sqrt(f * (2 - f))
    t = math.sinh(math.atanh(math.sin(phi)) - e * math.atanh(e * math.sin(phi)))
    xi, eta = math.atan2(t, math.cos(lam)), math.atanh(math.sin(lam) / math.sqrt(1 + t * t))
    x = xi + sum(al[j] * math.sin(2 * (j + 1) * xi) * math.cosh(2 * (j + 1) * eta) for j in range(3))
    y = eta + sum(al[j] * math.cos(2 * (j + 1) * xi) * math.sinh(2 * (j + 1) * eta) for j in range(3))
    return E_off + k0 * A * y, k0 * A * x


# ----------------------------------------------------------------------------- nDOM grid

class Grid:
    def __init__(self, x0, y0, w, h, vals):
        self.x0, self.y0, self.w, self.h, self.v = x0, y0, w, h, vals         # (x0, y0) = top-left corner

    def cells_in(self, ring, inset=0.0):
        """values of the cells whose centre is inside ring (list of (E, N)) and >= inset from its edge"""
        xs, ys = [p[0] for p in ring], [p[1] for p in ring]
        c0 = max(0, int((min(xs) - self.x0) / RES))
        c1 = min(self.w - 1, int((max(xs) - self.x0) / RES) + 1)
        r0 = max(0, int((self.y0 - max(ys)) / RES))
        r1 = min(self.h - 1, int((self.y0 - min(ys)) / RES) + 1)
        segs = list(zip(ring, ring[1:] + ring[:1]))
        out = []
        for r in range(r0, r1 + 1):
            py = self.y0 - (r + 0.5) * RES
            for c in range(c0, c1 + 1):
                px = self.x0 + (c + 0.5) * RES
                inside = False
                for (ax, ay), (bx, by) in segs:
                    if (ay > py) != (by > py) and px < ax + (py - ay) * (bx - ax) / (by - ay):
                        inside = not inside
                if not inside:
                    continue
                if inset > 0 and min(seg_dist(px, py, s) for s in segs) < inset:
                    continue
                v = self.v[r * self.w + c]
                if v == v and -3.0 < v < 400.0:                                   # NaN / no data
                    out.append(v)
        return out


def seg_dist(px, py, seg):
    (ax, ay), (bx, by) = seg
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def read_tiff(data):
    """uncompressed float32 GeoTIFF (what the WCS sends) -> Grid"""
    bo = {b"II": "<", b"MM": ">"}.get(data[:2])
    if bo is None or struct.unpack(bo + "H", data[2:4])[0] != 42:
        raise ValueError("not a TIFF (the server sent: %r)" % data[:120])
    off = struct.unpack(bo + "I", data[4:8])[0]
    n = struct.unpack(bo + "H", data[off:off + 2])[0]
    size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 11: 4, 12: 8, 16: 8}
    code = {1: "B", 2: "c", 3: "H", 4: "I", 5: "II", 11: "f", 12: "d", 16: "Q"}
    tags = {}
    for i in range(n):
        tag, typ, cnt = struct.unpack(bo + "HHI", data[off + 2 + 12 * i: off + 10 + 12 * i])
        nb = size.get(typ, 1) * cnt
        p = off + 10 + 12 * i if nb <= 4 else struct.unpack(bo + "I", data[off + 10 + 12 * i: off + 14 + 12 * i])[0]
        if typ in code and typ != 2:
            fmt = bo + code[typ] * cnt
            tags[tag] = struct.unpack(fmt, data[p:p + struct.calcsize(fmt)])
    w, h = tags[256][0], tags[257][0]
    if tags.get(259, (1,))[0] != 1:
        raise ValueError("compressed TIFF (not handled)")
    if tags.get(258, (32,))[0] != 32 or tags.get(339, (3,))[0] != 3:
        raise ValueError("not float32")
    raw = b"".join(data[o:o + c] for o, c in zip(tags[273], tags[279]))
    vals = struct.unpack(bo + "%df" % (w * h), raw[:4 * w * h])
    tie, scale = tags.get(33922), tags.get(33550)
    if not tie or not scale:
        raise ValueError("no georeference in the TIFF")
    return Grid(tie[3], tie[4], w, h, vals)


def fetch(e0, n0, e1, n1, cache=None, timeout=60):
    e0, n0 = math.floor(e0 / RES) * RES, math.floor(n0 / RES) * RES
    e1, n1 = math.ceil(e1 / RES) * RES, math.ceil(n1 / RES) * RES
    path = os.path.join(cache, "ndom_%.1f_%.1f_%.1f_%.1f.tif" % (e0, n0, e1, n1)) if cache else None
    if path and os.path.isfile(path):
        with open(path, "rb") as fh:
            return read_tiff(fh.read())
    url = (f"{WCS}?SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage&COVERAGEID=nw_ndom"
           f"&SUBSET=x({e0:.1f},{e1:.1f})&SUBSET=y({n0:.1f},{n1:.1f})&FORMAT=image/tiff")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE") or None)
    with urllib.request.urlopen(req, context=ctx, timeout=timeout) as r:
        data = r.read()
    g = read_tiff(data)
    if path:
        os.makedirs(cache, exist_ok=True)
        with open(path + ".part", "wb") as fh:
            fh.write(data)
        os.replace(path + ".part", path)
    return g


# ----------------------------------------------------------------------------- measure

def pct(vals, q):
    s = sorted(vals)
    if not s:
        return None
    k = (len(s) - 1) * q / 100.0
    i = int(k)
    return s[i] + (s[min(i + 1, len(s) - 1)] - s[i]) * (k - i)


def area(ring):
    return abs(sum(ax * by - bx * ay for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]))) / 2


def open_ring(r):
    r = [tuple(map(float, p)) for p in r]
    return r[:-1] if len(r) > 1 and r[0] == r[-1] else r


def height_of(grid, ring):
    inner = grid.cells_in(ring, INSET)
    vals = inner if len(inner) >= MIN_CELLS else grid.cells_in(ring)
    if not vals:
        return None
    return {"height_m": round(pct(vals, 50), 2), "high_m": round(pct(vals, 90), 2),
            "share_over_2_5_m": round(sum(v > 2.5 for v in vals) / len(vals), 2), "cells": len(vals),
            "inset_m": INSET if vals is inner else 0.0}


def measure(work, cache=None):
    """work = <building>\\work; reads building.json + osm.json, returns the 'stands' dict (None if no data)"""
    info = json.load(open(os.path.join(work, "building.json"), encoding="utf-8"))
    E0, N0 = info["place"]["origin_utm32"]
    ol = info["outline"]
    outer = [open_ring([(E0 + x, N0 + y) for x, y in r]) for r in ol["outer_m"]]
    inner = [open_ring([(E0 + x, N0 + y) for x, y in r]) for r in ol.get("inner_m") or []]
    me_area = sum(area(r) for r in outer) - sum(area(r) for r in inner)
    nbs = []
    osm_file = os.path.join(work, "osm.json")
    osm = json.load(open(osm_file, encoding="utf-8")) if os.path.isfile(osm_file) else {"elements": []}
    els = {f"{e['type']}/{e['id']}": e for e in osm.get("elements", [])}
    for w in info.get("shared_walls") or []:
        e = els.get(w.get("neighbour"))
        if e and e.get("geometry"):
            r = open_ring([to_utm32(p["lat"], p["lon"]) for p in e["geometry"] if p])
            if len(r) >= 3:
                nbs.append((w["neighbour"], r, float(w.get("length") or 0)))
    pts = [p for r in outer for p in r]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    e0, n0, e1, n1 = min(xs) - 3, min(ys) - 3, max(xs) + 3, max(ys) + 3
    for _, r, _ in nbs:                                              # neighbours: up to 40 m around this one
        e0 = max(min(e0, min(p[0] for p in r)), min(xs) - 40)
        n0 = max(min(n0, min(p[1] for p in r)), min(ys) - 40)
        e1 = min(max(e1, max(p[0] for p in r)), max(xs) + 40)
        n1 = min(max(n1, max(p[1] for p in r)), max(ys) + 40)
    grid = fetch(e0, n0, e1, n1, cache)
    me = None
    for r in outer:                                                  # (courtyards: ignored, the roof is what counts)
        h = height_of(grid, r)
        if h and (me is None or h["cells"] > me["cells"]):
            me = h
    if me is None:
        return None
    me.update(version=VERSION, area_m2=round(me_area, 1), short_side_m=ol.get("short_side_m"),
              long_side_m=ol.get("long_side_m"),
              source="nDOM50 Geobasis NRW (WCS wcs_nw_ndom), height above the terrain; Datenlizenz Deutschland - Zero - 2.0",
              neighbours=[])
    for key, r, length in nbs:
        h = height_of(grid, r)
        me["neighbours"].append({"key": key, "area_m2": round(area(r), 1), "shared_m": round(length, 2),
                                 "height_m": h["height_m"] if h else None})
    return me


FILL_KINDS = {"garage", "garages", "carport"}


def verdict(tags, st):
    """(True, why) = make it; (False, why) = not a building of its own"""
    kind, why = classify(tags, st)
    return kind == "make", why


def filler_wanted(tags, st, info):
    """a plain low block instead (filler.py)? For an outline left out as low and small that is a garage / carport
    in OSM or stands against a neighbour (a gap in a row of houses) - not for a free-standing shed or container"""
    kind, _ = classify(tags, st)
    return kind == "low" and ((tags.get("building") in FILL_KINDS) or bool(info.get("shared_walls")))


def classify(tags, st):
    """('make' | 'nothing' | 'low' | 'annex', why)"""
    if not st or st.get("height_m") is None:
        return "make", "no nDOM measure"
    kind = tags.get("building") or tags.get("building:part") or "yes"
    named = [k for k in IDENTITY if tags.get(k)] + ([f"building={kind}"] if kind in KINDS_KEPT else [])
    h, ar = st["height_m"], st.get("area_m2") or 0
    hh = f"{h:.1f} m high (nDOM, median {'>= %g m inside' % st['inset_m'] if st.get('inset_m') else 'of the outline'})"
    if h < NOTHING:
        return "nothing", f"nothing building-high stands there: {hh}"
    if named:
        return "make", f"{hh}; OSM gives it {named[0]}"
    if h < LOW and ar < SMALL:
        return "low", f"too low and small for a model of its own: {hh}, {ar:.0f} m2 (garage, carport, shed, container)"
    depth = st.get("short_side_m") or 99
    if ar <= ANNEX_AREA and depth <= ANNEX_DEPTH:
        for nb in st.get("neighbours") or []:
            nh = nb.get("height_m")
            if nh is not None and nb["area_m2"] >= ANNEX_BIGGER * ar and nh >= h + ANNEX_HIGHER:
                return "annex", (f"a {depth:.1f} m deep strip on the wall of {nb['key']} ({ar:.0f} m2, {h:.1f} m high, "
                               f"that building {nh:.1f} m): canopy, balconies, porch or conservatory - part of it, "
                               f"not a building of its own")
    return "make", hh


def ensure(work, cache=None, refresh=False):
    """the kept measure from building.json, else measure now and keep it there; None if the nDOM did not answer"""
    f = os.path.join(work, "building.json")
    info = json.load(open(f, encoding="utf-8"))
    st = info.get("stands")
    if st and st.get("version") == VERSION and not refresh:
        return st
    st = measure(work, cache)
    if st:
        info["stands"] = st
        with open(f + ".part", "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=2, ensure_ascii=False)
        os.replace(f + ".part", f)
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="*", help="way/<id>, an id, a building folder name or a building.json")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="measure again")
    ap.add_argument("--root", default=os.path.join(HERE, "buildings"))
    a = ap.parse_args()
    index = {}
    if os.path.isfile(os.path.join(a.root, "index.json")):
        index = json.load(open(os.path.join(a.root, "index.json"), encoding="utf-8"))
    names = []
    for t in a.targets + (sorted(set(index.values())) if a.all else []):
        if t.endswith(".json") or os.path.isdir(t):
            names.append(os.path.dirname(os.path.abspath(t)) if t.endswith(".json") else os.path.join(os.path.abspath(t), "work"))
            continue
        key = t if "/" in t else f"way/{t}" if t.isdigit() else None
        name = index.get(key) if key else t
        if not name or not os.path.isdir(os.path.join(a.root, name)):
            log(f"{t}: not found in {a.root}")
            continue
        names.append(os.path.join(a.root, name, "work"))
    if not names:
        ap.error("give buildings (way/<id>) or --all")
    bad = 0
    for work in names:
        name = os.path.basename(os.path.dirname(work))
        try:
            st = ensure(work, os.path.join(a.root, "_nrw_cache"), a.refresh)
        except Exception as ex:                                   # (network, server)
            log(f"{name:<44} nDOM not read: {ex}")
            continue
        tags = (json.load(open(os.path.join(work, "building.json"), encoding="utf-8")).get("osm") or {}).get("tags", {})
        ok, why = verdict(tags, st)
        bad += not ok
        log(f"{name:<44} {'make' if ok else 'SKIP':<5} {why}")
    log(f"\n{bad} of {len(names)} would not be made")


if __name__ == "__main__":
    main()
