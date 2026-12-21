r"""
mapgen_area.py - a whole AREA from latitude / longitude: every building in it is sorted into a type, a few of them
are made as models (the library) with mapgen_auto.py, the rest will reuse those models; special buildings get
their own model.

    python mapgen_area.py lieth --bbox 51.714632 8.795259 8.804066 51.709786
                     the 4 numbers of openstreetmap.org's Export panel (top, left, right, bottom), in any order
    python mapgen_area.py dom --center 51.7186 8.7547 --size 1000          a square around a point, metres
    python mapgen_area.py lieth --models 12            sort the buildings (census) + pick 12 library models
    python mapgen_area.py lieth --steps generate       make those models (and the unique buildings): mapgen_auto.py
    python mapgen_area.py lieth --style postwar        one building style for the whole area (kept for it); default:
                                                       each building's era (describe.py: Zensus 2022), see mapgen_auto
    python mapgen_area.py lieth --models 20 --repick   more models later (the ones already made are kept)
    python mapgen_area.py --list                       the areas made so far

Single buildings by coordinates go straight to mapgen_auto.py:  python mapgen_auto.py 51.71235,8.79991

Windows Python (numpy), in the Automation folder. Results in areas\<name>\:
    area.json          the box (lat/lon + UTM 32), your --unique / --not-unique / --exclude choices
    census.json        every building: OSM id + tags, outline (UTM 32), NRW LoD2 heights / roof / use, type, row
    census.svg         map: colour = family, code = type, black = unique (open in a browser, zoom in)
    library.json       models per type and the building each one is made from (+ the unique buildings)
    library.svg        the same map with the source buildings ringed and named (A2-1 ...)
Downloads are kept: areas\<name>\osm.json, areas\_lod2\LoD2_32_<E>_<N>_1_NW.gml (1 km tiles), areas\<name>\alkis.json
(NRW cadastre ALKIS: use, arcades, overhanging upper floors, passages - use_profile.py adds census "use" per
building at the end of the census step).

Steps (default: census / pick when they are not there yet or something changed; generate only when asked -
it takes ~12 min per model on the GPU)
  census    OSM (openstreetmap.org API, the box + 80 m, in tiles) + NRW 3D building model LoD2 (opengeodata.nrw.de:
            measured height, eaves, roof shape, ALKIS use) joined by footprint. Types:
              A1-A3 attached house (row / pair), 1 storey + roof / 2 / 3+ storeys, pitched roof
              A4 A5 attached house, flat roof, 1-2 / 3+ storeys     A6 attached house, mono-pitch roof
              D1 D2 detached house, 1 storey + roof / 2+ storeys    B1 B2 apartment block, pitched / flat or mono
              G     garage, carport, shed (no model: plain block)   U  unique (own model)
            storeys = building:levels, else from the eaves height; roof = roof:shape, else LoD2. A row (houses
            wall to wall, or same-type houses < 4 m apart on one street) gets ONE type and later ONE model.
            Unique: public use in LoD2 (ALKIS 3xxx: school, church, town hall, kindergarten, station ...),
            church / school / station / museum ... tags, wikidata / wikipedia, historic + a name, or >= 3 shops /
            offices inside (a local centre). Change it: --unique way/1 way/2  --not-unique way/3 (kept in area.json).
  pick      --models N library models over the types: at least 1 per type, the rest by how many rows /
            buildings a type has (fewer than the types: the smallest types borrow from a near one). Per model the
            most typical building of its type is taken (size, height, clean outline, OSM levels + address, end
            house of a row, not at the box edge), each from another row / street. --exclude way/<id> drops a
            source you don't like (bad picture, trees) and picks the next one (--repick).
  generate  mapgen_auto.py on the sources + unique buildings (all its options: --gen-args "--quality high").
            After that: the placement step (every building -> its model, turned, scaled) comes next.
"""
import argparse
import collections
import gzip
import hashlib
import json
import math
import os
import re
import shlex
import ssl
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]   # (scripts in procedural\, data\, trellis\)
try:
    import numpy as np                                                # noqa: E402
except ImportError:
    sys.exit("numpy is missing in this Python:  python -m pip install numpy")
import nrw_building as nrw                                            # noqa: E402  (next to this script)
from stands import to_utm32                                           # noqa: E402
nrw.np = np                                                           # nrw_building imports numpy inside main()

API = "https://api.openstreetmap.org/api/0.6"
LOD2_URL = "https://www.opengeodata.nrw.de/produkte/geobasis/3dg/lod2_gml/lod2_gml/LoD2_32_{e}_{n}_1_NW.gml"
UA = "mapgen-automation/1.0 (area census; Uni Paderborn research)"
MARGIN = 80.0                    # m around the box: neighbours of edge buildings, streets for the front side
STEPS = ["census", "pick", "generate"]
SMALL = {"garage", "garages", "carport", "shed", "roof", "hut", "greenhouse", "kiosk_roof", "shelter"}
TYPES = {
    "A1": "attached house, 1 storey + roof, pitched", "A2": "attached house, 2 storeys, pitched",
    "A3": "attached house, 3+ storeys, pitched", "A4": "attached house, flat roof, 1-2 storeys",
    "A5": "attached house, flat roof, 3+ storeys", "A6": "attached house, mono-pitch roof",
    "D1": "detached house, 1 storey + roof, pitched", "D2": "detached house, 2+ storeys, pitched",
    "B1": "apartment block, pitched", "B2": "apartment block / office, flat or mono-pitch",
    "G": "garage / carport / shed (plain block, no model)", "U": "unique (own model)"}
BORROW = [("A5", "A4"), ("A3", "A2"), ("B2", "B1"), ("D2", "D1"), ("A6", "A2"), ("A4", "A2"), ("A1", "A2"),
          ("D1", "A1"), ("B1", "A2")]                 # merged in this order when there are fewer models than types
UNIQUE_BUILDING = {"church", "cathedral", "chapel", "mosque", "synagogue", "temple", "shrine", "monastery",
                   "school", "university", "college", "kindergarten", "train_station", "transportation", "public",
                   "civic", "government", "hospital", "museum", "stadium", "sports_hall", "sports_centre",
                   "fire_station", "townhall", "castle", "palace", "grandstand", "supermarket"}
UNIQUE_AMENITY = {"place_of_worship", "school", "university", "college", "kindergarten", "townhall", "library",
                  "community_centre", "theatre", "cinema", "arts_centre", "hospital", "fire_station", "police",
                  "courthouse", "social_centre", "events_venue", "conference_centre", "music_school", "planetarium",
                  "marketplace", "exhibition_centre"}
NOT_A_SHOP = {"parking", "bicycle_parking", "charging_station", "parcel_locker", "waste_basket", "bench",
              "recycling", "vending_machine", "post_box", "telephone", "atm", "parking_entrance", "motorcycle_parking"}
FAMILY = {"A": "#257de0", "D": "#f47230", "B": "#00b894"}


def log(*a):
    print(*a, flush=True)


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(p, data):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def fetch(url, timeout=120, tries=3):
    ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE") or None)
    err = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, context=ctx, timeout=timeout) as r:
                raw = r.read()
            return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
        except Exception as ex:                                       # noqa: BLE001  (retry, then report)
            err = ex
            if "404" in str(ex):
                raise
            time.sleep(2 + 3 * k)
    raise RuntimeError(f"{url}: {err}")


# ----------------------------------------------------------------------------- the box

def parse_box(vals):
    """4 numbers in any order (openstreetmap.org Export panel: top, left, right, bottom) -> (S, W, N, E).
    Latitudes and longitudes are told apart by size (Germany: lat 47-55, lon 5-15)."""
    lat = sorted(v for v in vals if abs(v) > 30)
    lon = sorted(v for v in vals if abs(v) <= 30)
    if len(lat) != 2 or len(lon) != 2:
        s, w, n, e = vals                                             # plain S W N E
        lat, lon = sorted((s, n)), sorted((w, e))
    return lat[0], lon[0], lat[1], lon[1]


def box_from_center(lat, lon, size):
    dla = size / 2 / 111320.0
    dlo = size / 2 / (111320.0 * math.cos(math.radians(lat)))
    return lat - dla, lon - dlo, lat + dla, lon + dlo


def box_utm(box):
    s, w, n, e = box
    return [to_utm32(s, w), to_utm32(s, e), to_utm32(n, e), to_utm32(n, w), to_utm32(s, w)]


# ----------------------------------------------------------------------------- OSM

def osm_download(box, path, margin=MARGIN):
    """openstreetmap.org map call over the box + margin, in tiles (the API answers <= 50,000 nodes per call)"""
    s, w, n, e = box
    lat = (s + n) / 2
    dla, dlo = margin / 111320.0, margin / (111320.0 * math.cos(math.radians(lat)))
    s, w, n, e = s - dla, w - dlo, n + dla, e + dlo
    nla, nlo = max(1, math.ceil((n - s) / 0.004)), max(1, math.ceil((e - w) / 0.006))
    els = {}
    for i in range(nla):
        for j in range(nlo):
            s0, s1 = s + (n - s) * i / nla, s + (n - s) * (i + 1) / nla
            w0, w1 = w + (e - w) * j / nlo, w + (e - w) * (j + 1) / nlo
            log(f"  OSM tile {i * nlo + j + 1}/{nla * nlo} ...")
            d = json.loads(fetch(f"{API}/map.json?bbox={w0:.7f},{s0:.7f},{w1:.7f},{s1:.7f}"))
            for el in d["elements"]:
                els[f"{el['type']}/{el['id']}"] = el
    write_json(path, {"box_with_margin": [s, w, n, e], "elements": list(els.values()), "from": API,
                      "time": time.strftime("%Y-%m-%d %H:%M")})
    return read_json(path)


def osm_objects(osm):
    """-> buildings [{osm, tags, outer, inner (UTM rings), entrances}], streets [(kind, line, name)], pois"""
    nodes = {e["id"]: e for e in osm["elements"] if e["type"] == "node"}
    ways = {e["id"]: e for e in osm["elements"] if e["type"] == "way"}
    utm = {}

    def pt(i):
        if i not in utm:
            utm[i] = to_utm32(nodes[i]["lat"], nodes[i]["lon"])
        return utm[i]

    def ring(w):
        ids = [i for i in w["nodes"] if i in nodes]
        return [pt(i) for i in ids] if len(ids) == len(w["nodes"]) else None

    blds, streets, pois = [], [], []
    for w in ways.values():
        t = w.get("tags", {})
        if "building" in t:
            r = ring(w)
            if r and len(r) >= 4 and r[0] == r[-1]:
                ent = [(nodes[i]["tags"].get("entrance") or "door", pt(i)) for i in w["nodes"]
                       if i in nodes and ("entrance" in nodes[i].get("tags", {}) or "door" in nodes[i].get("tags", {}))]
                blds.append({"osm": f"way/{w['id']}", "tags": t, "outer": [r], "inner": [], "entrances": ent})
        elif "highway" in t:
            r = ring(w)
            if r and len(r) >= 2:
                streets.append((t["highway"], r, t.get("name")))
    for rel in (e for e in osm["elements"] if e["type"] == "relation"):
        t = rel.get("tags", {})
        if t.get("type") != "multipolygon" or "building" not in t:
            continue
        parts = {"outer": [], "inner": []}
        for m in rel.get("members", []):
            if m["type"] == "way" and m["ref"] in ways:
                r = ring(ways[m["ref"]])
                if r:
                    parts["inner" if m.get("role") == "inner" else "outer"].append(r)
        outer, inner = nrw.stitch(parts["outer"]), nrw.stitch(parts["inner"])
        if outer:
            blds.append({"osm": f"relation/{rel['id']}", "tags": t, "outer": outer, "inner": inner, "entrances": []})
    for nd in nodes.values():
        t = nd.get("tags", {})
        if any(k in t for k in ("amenity", "shop", "office", "craft", "tourism", "healthcare", "name")) \
                and "entrance" not in t and "highway" not in t:
            pois.append({"osm": f"node/{nd['id']}", "tags": t, "xy": pt(nd["id"])})
    return blds, streets, pois


def building_at(lat, lon):
    """the OSM building at a point (smallest outline that contains it, else the nearest one within 5 m)"""
    d = 0.0003
    osm = json.loads(fetch(f"{API}/map.json?bbox={lon - d * 1.6:.7f},{lat - d:.7f},{lon + d * 1.6:.7f},{lat + d:.7f}"))
    blds, _, _ = osm_objects(osm)
    x, y = to_utm32(lat, lon)
    px, py = np.array([x]), np.array([y])
    inside = [(ring_area(b["outer"], b["inner"]), b["osm"]) for b in blds
              if nrw.inside_outline(px, py, b["outer"], b["inner"])[0]]
    if inside:
        return min(inside)[1]
    near = [(float(nrw.dist_outline(px, py, b["outer"])[0]), b["osm"]) for b in blds]
    near = [n for n in near if n[0] <= 5.0]
    return min(near)[1] if near else None


# ----------------------------------------------------------------------------- NRW LoD2

NS = {"gml": "http://www.opengis.net/gml", "bldg": "http://www.opengis.net/citygml/building/1.0"}
B_ = "{%s}" % NS["bldg"]
G_ = "{%s}" % NS["gml"]


def lod2_tiles(utm_ring, margin=MARGIN):
    xs, ys = [p[0] for p in utm_ring], [p[1] for p in utm_ring]
    return [(e, n) for e in range(int((min(xs) - margin) // 1000), int((max(xs) + margin) // 1000) + 1)
            for n in range(int((min(ys) - margin) // 1000), int((max(ys) + margin) // 1000) + 1)]


def lod2_file(e, n, cache):
    p = Path(cache) / f"LoD2_32_{e}_{n}_1_NW.gml"
    if p.is_file() and p.stat().st_size > 500:
        return p
    log(f"  NRW LoD2 tile {e}_{n} ...")
    try:
        data = fetch(LOD2_URL.format(e=e, n=n), timeout=300)
    except Exception as ex:                                           # noqa: BLE001
        log(f"    not there ({ex}) - heights from OSM levels only in that tile")
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _pos(el, kind):
    out = []
    for s in el.findall(f"bldg:boundedBy/bldg:{kind}", NS):
        for pl in s.iter(G_ + "posList"):
            v = [float(x) for x in pl.text.split()]
            out.append([tuple(v[i:i + 3]) for i in range(0, len(v) - 2, 3)])
    return out


def _piece(el):
    t = lambda k: (el.find(f"bldg:{k}", NS).text if el.find(f"bldg:{k}", NS) is not None else None)
    gr, rf = _pos(el, "GroundSurface"), _pos(el, "RoofSurface")
    zg = [p[2] for r in gr for p in r] or [p[2] for r in _pos(el, "WallSurface") for p in r]
    zr = [p[2] for r in rf for p in r]
    return {"function": t("function"), "roof": t("roofType"), "rings": [[(p[0], p[1]) for p in r] for r in gr],
            "zg": min(zg) if zg else None, "top": max(zr) if zr else None, "eaves": min(zr) if zr else None}


def lod2_read(path, box):
    """buildings of a tile whose footprint touches box (x0, y0, x1, y1)"""
    out = []
    for _, el in ET.iterparse(str(path), events=("end",)):
        if el.tag != B_ + "Building":
            continue
        pieces = [_piece(el)] + [_piece(p) for p in el.findall("bldg:consistsOfBuildingPart/bldg:BuildingPart", NS)]
        bid = el.get(G_ + "id")                                       # (before clear(): it empties the attributes too)
        el.clear()
        rings = [r for p in pieces for r in p["rings"] if len(r) >= 4]
        if not rings:
            continue
        xs = [q[0] for r in rings for q in r]
        ys = [q[1] for r in rings for q in r]
        if max(xs) < box[0] or min(xs) > box[2] or max(ys) < box[1] or min(ys) > box[3]:
            continue
        big = max(pieces, key=lambda p: sum(abs(poly_area(r)) for r in p["rings"]))
        zg = min(p["zg"] for p in pieces if p["zg"] is not None) if any(p["zg"] is not None for p in pieces) else None
        tops = [p["top"] for p in pieces if p["top"] is not None]
        out.append({"id": bid, "function": pieces[0]["function"] or big["function"],
                    "roof": big["roof"] or pieces[0]["roof"], "rings": rings,
                    "bbox": (min(xs), min(ys), max(xs), max(ys)),
                    "area": sum(abs(poly_area(r)) for r in rings), "zg": zg,
                    "h_top": (max(tops) - zg) if (tops and zg is not None) else None,
                    "h_eaves": (big["eaves"] - big["zg"]) if (big["eaves"] is not None and big["zg"] is not None) else None})
    return out


# ----------------------------------------------------------------------------- geometry helpers

def poly_area(r):
    x, y = np.asarray([p[0] for p in r], float), np.asarray([p[1] for p in r], float)
    x, y = x - x[0], y - y[0]                                         # UTM numbers are big: work near 0
    return 0.5 * float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))


def ring_area(outer, inner):
    return sum(abs(poly_area(r)) for r in outer) - sum(abs(poly_area(r)) for r in inner)


def centroid(r):
    x, y = np.asarray([p[0] for p in r], float), np.asarray([p[1] for p in r], float)
    ox, oy = x[0], y[0]                                               # UTM numbers are big: work near 0
    x, y = x - ox, y - oy
    c = x[:-1] * y[1:] - x[1:] * y[:-1]
    a = c.sum() / 2
    if abs(a) < 1e-9:
        return float(x.mean() + ox), float(y.mean() + oy)
    return float(((x[:-1] + x[1:]) * c).sum() / (6 * a) + ox), float(((y[:-1] + y[1:]) * c).sum() / (6 * a) + oy)


def bbox_of(rings, pad=0.0):
    xs = [p[0] for r in rings for p in r]
    ys = [p[1] for r in rings for p in r]
    return min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad


def overlaps(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def grid_inside(outer, inner, step=0.5):
    x0, y0, x1, y1 = bbox_of(outer)
    gx, gy = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    px, py = gx.ravel(), gy.ravel()
    m = nrw.inside_outline(px, py, outer, inner)
    return px[m], py[m]


def boundary_samples(rings, step=0.25):
    pts = []
    for r in rings:
        for a, b in zip(r[:-1], r[1:]):
            a, b = np.asarray(a, float), np.asarray(b, float)
            n = max(1, int(np.hypot(*(b - a)) / step))
            pts.append(a + (b - a) * ((np.arange(n) + 0.5) / n)[:, None])
    p = np.concatenate(pts) if pts else np.zeros((0, 2))
    return p[:, 0], p[:, 1]


# ----------------------------------------------------------------------------- census

def roof_kind(tags, lod2_roof):
    r = tags.get("roof:shape")
    if r in ("gabled", "half-hipped", "hipped", "gambrel", "mansard", "pyramidal", "saltbox", "side_hipped"):
        return "pitched"
    if r in ("flat", "round", "dome"):
        return "flat"
    if r in ("skillion", "lean_to"):
        return "mono"
    return {"1000": "flat", "2100": "mono", "2200": "mono"}.get(lod2_roof or "", "pitched")


def storeys(tags, eaves):
    try:
        return max(1, int(float(str(tags.get("building:levels")).replace(",", "."))))
    except ValueError:
        return 1 if eaves is None or eaves < 4.6 else (2 if eaves < 7.6 else 3)


def unique_reason(f, pois_in):
    t = f["tags"]
    if t.get("building") in UNIQUE_BUILDING:
        return f"building={t['building']}"
    if t.get("amenity") in UNIQUE_AMENITY:
        return f"amenity={t['amenity']}"
    if t.get("tourism") in ("museum", "attraction", "gallery") or t.get("railway") == "station" \
            or t.get("public_transport") == "station" or t.get("shop") in ("mall", "department_store"):
        return "tourism / station / mall"
    if t.get("wikidata") or t.get("wikipedia"):
        return "wikidata"
    if (t.get("historic") or t.get("heritage")) and t.get("name"):
        return "historic + name"
    fn = f.get("fn") or ""
    if re.fullmatch(r"31001_3\d{3}", fn) and f["area"] >= 60:
        return f"LoD2 public use {fn}"
    for p in pois_in:
        if p.get("amenity") in UNIQUE_AMENITY or p.get("wikidata") or p.get("tourism") in ("museum", "attraction"):
            return f"inside: {p.get('name') or p.get('amenity') or p.get('tourism')}"
    shops = [p for p in pois_in if (p.get("shop") or p.get("office") or p.get("healthcare") or p.get("amenity"))
             and p.get("amenity") not in NOT_A_SHOP]
    if len(shops) >= 3:
        return f"{len(shops)} shops / offices inside"
    return None


def unit_type(f):
    t = f["tags"].get("building")
    if t in SMALL or (f["area"] < 25 and (f.get("h_top") or 0) < 3.5):
        return "G"
    s, r = storeys(f["tags"], f.get("h_eaves")), roof_kind(f["tags"], f.get("roof_l2"))
    if t in ("apartments", "office", "industrial", "commercial", "retail", "warehouse", "hotel", "dormitory") \
            or f["area"] > 200:
        return "B1" if r == "pitched" else "B2"
    if f["row_n"] >= 2 or r == "flat":
        if r == "mono":
            return "A6"
        if r == "flat":
            return "A5" if s >= 3 else "A4"
        return "A1" if s == 1 else ("A2" if s == 2 else "A3")
    return "D1" if s == 1 else "D2"


def census(area, adir, refresh=False):
    box, ring = area["box"], [tuple(p) for p in area["utm"]]
    osm_path = adir / "osm.json"
    osm = read_json(osm_path) if (osm_path.is_file() and not refresh) else None
    if osm is None:
        log("OSM: downloading the box ...")
        osm = osm_download(box, osm_path)
    blds, streets, pois = osm_objects(osm)
    log(f"  {len(blds)} OSM buildings, {len(streets)} streets / paths, {len(pois)} points with a name or use")
    ax0, ay0, ax1, ay1 = bbox_of([ring], MARGIN)
    l2 = []
    for e, n in lod2_tiles(ring):
        p = lod2_file(e, n, HERE / "areas" / "_lod2")
        if p:
            l2 += lod2_read(p, (ax0, ay0, ax1, ay1))
    log(f"  {len(l2)} NRW LoD2 buildings around the box")
    rx, ry = np.array([p[0] for p in ring]), np.array([p[1] for p in ring])
    for b in blds:
        b["area"] = ring_area(b["outer"], b["inner"])
        big = max(b["outer"], key=lambda r: abs(poly_area(r)))
        b["c"] = centroid(big)
        b["bbox"] = bbox_of(b["outer"])
    inside = [b for b in blds if b["area"] > 1.0
              and nrw.in_ring(np.array([b["c"][0]]), np.array([b["c"][1]]), list(zip(rx, ry)))[0]]
    log(f"  {len(inside)} buildings inside the box")
    feats = []
    for b in inside:
        t = b["tags"]
        f = {"osm": b["osm"], "tags": t, "area": round(b["area"], 1), "cx": round(b["c"][0], 2),
             "cy": round(b["c"][1], 2), "outer": [[[round(x, 2), round(y, 2)] for x, y in r] for r in b["outer"]],
             "inner": [[[round(x, 2), round(y, 2)] for x, y in r] for r in b["inner"]]}
        pts = np.array([p for r in b["outer"] for p in r])
        bear, L, W = nrw.min_rect(pts)
        f.update(axis_deg=round(bear, 1), len=round(L, 2), wid=round(W, 2), rect=round(b["area"] / (L * W), 3) if L * W else 0)
        # LoD2 by footprint overlap (0.5 m grid inside the OSM outline)
        gx, gy = grid_inside(b["outer"], b["inner"], 0.5 if b["area"] > 6 else 0.2)
        cell = 0.25 if b["area"] > 6 else 0.04
        m = []
        for d in l2:
            if not overlaps(d["bbox"], b["bbox"]):
                continue
            ins = np.zeros(len(gx), bool)
            for r in d["rings"]:
                if len(gx):
                    ins |= nrw.in_ring(gx, gy, r)
            a = float(ins.sum()) * cell
            if a > 0.4 * d["area"] or a > 0.4 * b["area"]:
                m.append((a, d))
        m.sort(key=lambda x: -x[0])
        f["lod2_n"] = len(m)
        if m:
            d0 = m[0][1]
            f.update(lod2=d0["id"], fn=d0["function"], roof_l2=d0["roof"], z_ground=d0["zg"],
                     lod2_cover=round(sum(a for a, _ in m) / max(b["area"], 1e-6), 2))
            hs = [d["h_top"] for _, d in m if d["h_top"]]
            es = sorted(d["h_eaves"] for _, d in m if d["h_eaves"] is not None)
            f["h_top"] = round(max(hs), 2) if hs else None
            f["h_eaves"] = round(es[len(es) // 2], 2) if es else None
        # walls shared with neighbours (0.35 m), garages apart
        sx, sy = boundary_samples(b["outer"])
        per = len(sx) * 0.25
        shared = np.zeros(len(sx), bool)
        shared_small = np.zeros(len(sx), bool)
        nbrs = []
        for o in blds:
            if o is b or not overlaps(o["bbox"], bbox_of(b["outer"], 1.0)):
                continue
            close = nrw.dist_outline(sx, sy, o["outer"]) < 0.35
            if not close.any():
                continue
            if o["tags"].get("building") in SMALL:
                shared_small |= close
            else:
                shared |= close
                if close.sum() * 0.25 > 1.0:
                    nbrs.append(o["osm"])
        f.update(shared=round(float(shared.sum()) * 0.25 / max(per, 1e-6), 3),
                 shared_small=round(float(shared_small.sum()) * 0.25 / max(per, 1e-6), 3), nbrs=nbrs)
        pin = [p["tags"] for p in pois
               if nrw.inside_outline(np.array([p["xy"][0]]), np.array([p["xy"][1]]), b["outer"], b["inner"])[0]
               or float(nrw.dist_outline(np.array([p["xy"][0]]), np.array([p["xy"][1]]), b["outer"])[0]) < 1.0]
        f["pois"] = [{k: v for k, v in p.items() if k in ("name", "amenity", "shop", "office", "tourism",
                                                          "healthcare", "craft", "wikidata")} for p in pin]
        # front side (as nrw_building: main entrance, street of the address, other entrance, nearest street)
        near = [(k, np.asarray(l), nm) for k, l, nm in streets
                if overlaps(bbox_of([l]), bbox_of(b["outer"], 60.0))]
        try:
            fb, how = nrw.find_front([np.asarray(r) for r in b["outer"]], [np.asarray(r) for r in b["inner"]],
                                     [(k, np.asarray(p)) for k, p in b["entrances"]], near, t.get("addr:street"),
                                     church=t.get("building") in nrw.CHURCHES)
        except Exception as ex:                                       # noqa: BLE001
            fb, how = None, f"front not found ({ex})"
        f["front_deg"], f["front_how"] = (round(fb, 1) if fb is not None else None), how
        f["edge_m"] = round(float(nrw.dist_ring(np.array([f["cx"]]), np.array([f["cy"]]), ring)[0]), 1)
        f["unique_reason"] = unique_reason(f, pin)
        feats.append(f)
    # rows: houses wall to wall (a garage between does not join them)
    idx = {f["osm"]: i for i, f in enumerate(feats)}
    par = list(range(len(feats)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i, f in enumerate(feats):
        if f["tags"].get("building") in SMALL:
            continue
        for nb in f["nbrs"]:
            if nb in idx and feats[idx[nb]]["tags"].get("building") not in SMALL:
                par[find(i)] = find(idx[nb])
    comp = collections.defaultdict(list)
    for i in range(len(feats)):
        comp[find(i)].append(i)
    for members in comp.values():
        for i in members:
            feats[i]["row_n"] = len(members)
            feats[i]["row"] = feats[members[0]]["osm"] if len(members) > 1 else None
    for f in feats:
        f["unit_type"] = unit_type(f)
    classify(feats, area)
    out = {"area": area["name"], "box": box, "utm": area["utm"], "made": time.strftime("%Y-%m-%d %H:%M"),
           "streets": [{"kind": k, "name": nm, "line": [[round(x, 1), round(y, 1)] for x, y in l]}
                       for k, l, nm in streets if overlaps(bbox_of([l]), (ax0, ay0, ax1, ay1))],
           "buildings": feats}
    try:                                                              # what each building is used for, floor by
        import use_profile                                            # floor (OSM + ALKIS + LoD2): census "use"
        use_profile.add(out, adir, log=log, refresh=refresh)
    except Exception as ex:                                           # noqa: BLE001  (the census works without)
        log(f"  use profile not made: {ex}  (later: python use_profile.py {area['name']})")
    write_json(adir / "census.json", out)
    try:                                                              # the ground (NRW DGM1): ground floors on slopes
        import terrain                                                # at street level (place_area.py / house.py)
        terrain.ensure(adir, refresh=refresh, log=log)
    except Exception as ex:                                           # noqa: BLE001  (no network: built as before)
        log(f"  terrain not downloaded: {ex}  (later: python terrain.py {area['name']})")
    return out


def classify(feats, area):
    """type per building: rows / pairs / ensembles one type (majority); unique from rules + your choices"""
    for f in feats:                                                   # (again after --unique / --not-unique)
        f.pop("type", None)
    by = {f["osm"]: f for f in feats}
    group = {f["osm"]: (f.get("row") or f["osm"]) for f in feats}

    def gfind(k):
        while group[k] != k:
            group[k] = group[group[k]]
            k = group[k]
        return k

    def union(a, b):
        ra, rb = gfind(a), gfind(b)
        if ra != rb:
            group[ra] = rb
    for k in list(group):                                            # rows were stored as their first member
        if group[k] != k and group[k] not in group:
            group[k] = k
    att = [f for f in feats if f["unit_type"][0] == "A"]
    for f in feats:                                                   # house - garage - house
        if f["unit_type"] != "G":
            continue
        touch = [by[n] for n in f["nbrs"] if n in by and by[n]["unit_type"][0] == "A"]
        for a in touch[1:]:
            if a["unit_type"] == touch[0]["unit_type"]:
                union(a["osm"], touch[0]["osm"])
    for i, f in enumerate(att):                                       # same-type ensemble on one street, < 4 m
        sx, sy = boundary_samples(f["outer"], 0.5)
        for g in att[i + 1:]:
            if g["unit_type"] != f["unit_type"] or not nrw.same_street(g["tags"].get("addr:street"), f["tags"].get("addr:street")):
                continue
            if abs(g["cx"] - f["cx"]) > 40 or abs(g["cy"] - f["cy"]) > 40:
                continue
            if float(nrw.dist_outline(sx, sy, g["outer"]).min()) < 4.0:
                union(f["osm"], g["osm"])
    add, rem = set(area.get("unique", [])), set(area.get("not_unique", []))
    for f in feats:
        f["unique"] = (f["osm"] in add) or (f.get("unique_reason") is not None and f["osm"] not in rem
                                             and f["unit_type"] != "G")
        if f["osm"] in add and not f.get("unique_reason"):
            f["unique_reason"] = "your choice (--unique)"
    rows = collections.defaultdict(list)
    for f in feats:
        f["group"] = gfind(f["osm"])
        if f["unit_type"][0] == "A" and not f["unique"]:
            rows[f["group"]].append(f)
    for m in rows.values():
        maj = collections.Counter(f["unit_type"] for f in m).most_common(1)[0][0]
        for f in m:
            f["type"] = maj
    for f in feats:
        if f["unique"]:
            f["type"] = "U"
        elif "type" not in f:
            f["type"] = f["unit_type"]
        if f["type"][0] != "A":
            f["group"] = f["osm"]


def census_table(feats):
    c = collections.Counter(f["type"] for f in feats)
    g = collections.defaultdict(set)
    for f in feats:
        g[f["type"]].add(f["group"])
    return c, g


# ----------------------------------------------------------------------------- pick

def allocate(n, groups):
    """n models over the types (dict type -> number of groups): >= 1 each, the rest by groups (largest
    remainder); fewer models than types: small types borrow from a near one first"""
    types = {t: g for t, g in groups.items() if t not in ("G", "U") and g > 0}
    merged = {}
    for small, into in BORROW:
        if len(types) <= max(n, 1):
            break
        if small in types and small != into:
            tgt = into
            while tgt not in types and tgt in merged:
                tgt = merged[tgt]
            if tgt not in types:
                tgt = max(types, key=types.get) if max(types, key=types.get) != small else None
            if tgt:
                types[tgt] += types.pop(small)
                merged[small] = tgt
    alloc = {t: 1 for t in types}
    rest = n - len(alloc)
    if rest > 0:
        tot = sum(types.values())
        share = {t: rest * g / tot for t, g in types.items()}
        for t in types:
            alloc[t] += int(share[t])
        left = rest - sum(int(v) for v in share.values())
        for t in sorted(types, key=lambda t: -(share[t] - int(share[t])))[:left]:
            alloc[t] += 1
    for t in alloc:                                                   # never more models than groups
        alloc[t] = min(alloc[t], types[t])
    return alloc, merged


def pick(cen, area, n, keep=()):
    feats = [f for f in cen["buildings"]]
    c, g = census_table(feats)
    alloc, merged = allocate(n, {t: len(v) for t, v in g.items()})
    excl = set(area.get("exclude", []))
    by_type = collections.defaultdict(list)
    for f in feats:
        t = merged.get(f["type"], f["type"])
        while t in merged:
            t = merged[t]
        by_type[t].append(f)
    models = []
    keep = {m["source"]: m for m in keep}
    for t, k in sorted(alloc.items()):
        mem = [f for f in by_type[t] if f["osm"] not in excl]
        if not mem:
            continue
        med = lambda key: float(np.median([f[key] for f in mem if f.get(key)])) if any(f.get(key) for f in mem) else None
        m_area, m_len, m_wid, m_h = med("area"), med("len"), med("wid"), med("h_top")

        def score(f):
            s = abs(math.log(max(f["area"], 1) / m_area))
            s += 0.5 * abs(math.log(max(f["len"], 0.5) / m_len)) + 0.5 * abs(math.log(max(f["wid"], 0.5) / m_wid))
            s += abs(math.log(f["h_top"] / m_h)) if (f.get("h_top") and m_h) else 0.6
            s += 0.6 if f["rect"] < 0.85 else 0.0
            s += 0.4 if (not f.get("lod2") or f.get("lod2_cover", 0) < 0.7) else 0.0
            s += 0.3 if not f["tags"].get("building:levels") else 0.0
            s += 0.3 if not f["tags"].get("addr:street") else 0.0
            s += 0.5 if f.get("front_deg") is None else 0.0
            s += 1.0 if (len(f["outer"]) > 1 or f["inner"]) else 0.0
            s += 0.5 if f.get("edge_m", 99) < 15 else 0.0
            if t[0] == "A":
                nn = len(f["nbrs"])
                s += 0.0 if nn == 1 else (0.25 if nn == 2 else 0.5)    # end house of a row: one gable shows
            return s
        ranked = sorted(mem, key=score)
        chosen = [keep[f["osm"]] for f in mem if f["osm"] in keep][:k]
        used_groups = {by_osm["group"] for by_osm in (next(x for x in mem if x["osm"] == m["source"]) for m in chosen)}
        while len(chosen) < k and ranked:
            def penalty(f):
                p = score(f)
                for m in chosen:
                    src = next(x for x in mem if x["osm"] == m["source"])
                    if nrw.same_street(src["tags"].get("addr:street"), f["tags"].get("addr:street")):
                        p += 0.4
                    if math.hypot(src["cx"] - f["cx"], src["cy"] - f["cy"]) < 60:
                        p += 0.3
                return p
            cand = [f for f in ranked if f["group"] not in used_groups and f["osm"] not in [m["source"] for m in chosen]]
            if not cand:
                break
            f = min(cand, key=penalty)
            used_groups.add(f["group"])
            chosen.append({"source": f["osm"], "score": round(score(f), 2)})
        for i, m in enumerate(chosen):
            f = next(x for x in mem if x["osm"] == m["source"])
            models.append({"model": f"{t}-{i + 1}", "type": t, "source": f["osm"], "score": m.get("score"),
                           "street": " ".join(filter(None, (f["tags"].get("addr:street"), f["tags"].get("addr:housenumber")))),
                           "area": f["area"], "len": f["len"], "wid": f["wid"], "h_top": f.get("h_top"),
                           "row_n": f["row_n"], "made": m.get("made")})
    uniques = [{"source": f["osm"], "why": f.get("unique_reason"),
                "name": f["tags"].get("name") or ", ".join(filter(None, [p.get("name") for p in f["pois"]][:3]))
                or " ".join(filter(None, (f["tags"].get("addr:street"), f["tags"].get("addr:housenumber"))))}
               for f in feats if f["type"] == "U"]
    return {"area": cen["area"], "models_asked": n, "allocation": alloc, "borrowed": merged, "models": models,
            "uniques": uniques, "made": time.strftime("%Y-%m-%d %H:%M")}


# ----------------------------------------------------------------------------- map (SVG, no extra packages)

def svg_map(cen, path, lib=None, scale=2.0):
    ring = cen["utm"]
    x0, y0, x1, y1 = bbox_of([ring], 6)
    W, H = (x1 - x0) * scale, (y1 - y0) * scale
    LW = 560
    X = lambda x: (x - x0) * scale
    Y = lambda y: (y1 - y) * scale
    esc = lambda s: (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W + LW:.0f}" height="{max(H, 760):.0f}" '
         f'viewBox="0 0 {W + LW:.0f} {max(H, 760):.0f}" font-family="Segoe UI, Arial, sans-serif">',
         f'<rect width="100%" height="100%" fill="#ffffff"/>']
    for s in cen["streets"]:
        if s["kind"] in nrw.NO_STREET:
            continue
        w = 6 if s["kind"] in nrw.DRIVABLE and s["kind"] != "service" else 2.5
        o.append('<polyline fill="none" stroke="#dedede" stroke-linecap="round" stroke-linejoin="round" '
                 f'stroke-width="{w}" points="' + " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in s["line"]) + '"/>')
    o.append('<polygon fill="none" stroke="#666" stroke-dasharray="8 5" points="' +
             " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in ring) + '"/>')
    src = {m["source"]: m["model"] for m in (lib or {}).get("models", [])}
    groups = collections.defaultdict(list)
    for f in cen["buildings"]:
        t = f["type"]
        fc = "#d4d4d4" if t == "G" else ("#191919" if t == "U" else FAMILY[t[0]])
        op = "1" if t in ("G", "U") else "0.55"
        for r in f["outer"]:
            o.append(f'<polygon fill="{fc}" fill-opacity="{op}" stroke="#fff" stroke-width="0.8" points="' +
                     " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in r) + f'"><title>{esc(f["osm"])} {t} '
                     f'{esc(f["tags"].get("addr:street", ""))} {esc(f["tags"].get("addr:housenumber", ""))} '
                     f'h={f.get("h_top")} m</title></polygon>')
        if t[0] == "A":
            groups[f["group"]].append(f)
    for gm in groups.values():                                        # rows: one dark outline per house
        if len(gm) > 1:
            for f in gm:
                for r in f["outer"]:
                    o.append('<polygon fill="none" stroke="#0e3d7e" stroke-width="1.1" points="' +
                             " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in r) + '"/>')
    for f in cen["buildings"]:
        t = f["type"]
        if t == "G":
            continue
        cx, cy = X(f["cx"]), Y(f["cy"])
        if t == "U":
            name = f["tags"].get("name") or next((p.get("name") for p in f["pois"] if p.get("name")), None) or \
                " ".join(filter(None, (f["tags"].get("addr:street"), f["tags"].get("addr:housenumber"))))
            anchor = "start" if cx < 160 else ("end" if cx > W - 160 else "middle")
            o.append(f'<text x="{cx:.1f}" y="{cy - 10:.1f}" font-size="11" font-weight="700" text-anchor="{anchor}" '
                     f'fill="#191919" stroke="#fff" stroke-width="3" paint-order="stroke">{esc(name)}</text>')
        else:
            o.append(f'<text x="{cx:.1f}" y="{cy + 2:.1f}" font-size="5.5" text-anchor="middle" fill="#191919">{t}</text>')
        if f["osm"] in src:
            for r in f["outer"]:
                o.append('<polygon fill="none" stroke="#ec4647" stroke-width="3" points="' +
                         " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in r) + '"/>')
            o.append(f'<text x="{cx:.1f}" y="{cy - 9:.1f}" font-size="12" font-weight="700" text-anchor="middle" '
                     f'fill="#191919" stroke="#fff" stroke-width="3.5" paint-order="stroke">{src[f["osm"]]}</text>')
    o.append(f'<line x1="{X(x0 + 10):.0f}" y1="{H - 10:.0f}" x2="{X(x0 + 110):.0f}" y2="{H - 10:.0f}" stroke="#191919" stroke-width="3"/>'
             f'<text x="{X(x0 + 116):.0f}" y="{H - 6:.0f}" font-size="12" fill="#191919">100 m</text>')
    # legend
    c, g = census_table(cen["buildings"])
    alloc = (lib or {}).get("allocation", {})
    bor = (lib or {}).get("borrowed", {})
    lx, ly = W + 24, 34
    s0, w0, n0, e0 = cen["box"]
    o.append(f'<text x="{lx}" y="{ly}" font-size="18" font-weight="700" fill="#191919">{esc(cen["area"])} - building census</text>')
    o.append(f'<text x="{lx}" y="{ly + 22}" font-size="11.5" fill="#666">lat {s0:.6f}-{n0:.6f}, lon {w0:.6f}-{e0:.6f}; '
             f'{len(cen["buildings"])} buildings; OSM + NRW LoD2</text>')
    y = ly + 60
    for xx, h in ((0, "type"), (40, "what"), (370, "bldgs"), (425, "rows"), (480, "models")):
        o.append(f'<text x="{lx + xx}" y="{y}" font-size="12" font-weight="700" fill="#191919">{h}</text>')
    y += 24
    for k in list(TYPES):
        if not c.get(k):
            continue
        fc = "#d4d4d4" if k == "G" else ("#191919" if k == "U" else FAMILY[k[0]])
        op = "1" if k in ("G", "U") else "0.55"
        mdl = alloc.get(k, "") if k not in ("G", "U") else ("-" if k == "G" else c.get("U", 0))
        if k in bor:
            mdl = f"-> {bor[k]}"
        o.append(f'<rect x="{lx}" y="{y - 11}" width="14" height="14" fill="{fc}" fill-opacity="{op}"/>'
                 f'<text x="{lx + 20}" y="{y}" font-size="12" font-weight="700" fill="#191919">{k}</text>'
                 f'<text x="{lx + 40}" y="{y}" font-size="12" fill="#191919">{esc(TYPES[k])}</text>'
                 f'<text x="{lx + 405}" y="{y}" font-size="12" text-anchor="end" fill="#191919">{c[k]}</text>'
                 f'<text x="{lx + 455}" y="{y}" font-size="12" text-anchor="end" fill="#191919">'
                 f'{len(g[k]) if k[0] == "A" else "-"}</text>'
                 f'<text x="{lx + 520}" y="{y}" font-size="12" text-anchor="end" font-weight="700" fill="#191919">{mdl}</text>')
        y += 22
    if lib:
        tot = sum(alloc.values()) + c.get("U", 0)
        o.append(f'<text x="{lx + 40}" y="{y + 6}" font-size="12" font-weight="700" fill="#191919">models to make: '
                 f'{sum(alloc.values())} library + {c.get("U", 0)} unique = {tot}</text>')
        y += 34
        for m in lib["models"]:
            o.append(f'<text x="{lx}" y="{y}" font-size="11" fill="#191919"><tspan font-weight="700">{m["model"]}</tspan>'
                     f'  {esc(m["source"])}  {esc(m["street"])}  {m["area"]:.0f} m2, {m.get("h_top") or "?"} m'
                     f'{"  (made)" if m.get("made") else ""}</text>')
            y += 16
    y += 12
    for line in ("Colour = family (blue attached, orange detached, green-blue blocks), black = unique, grey = garage.",
                 "Dark outline = houses wall to wall: a row gets ONE model (mirrored / tinted per house).",
                 "Red ring = the building a library model is made from. Hover a building for its OSM id."):
        o.append(f'<text x="{lx}" y="{y}" font-size="11" fill="#666">{esc(line)}</text>')
        y += 16
    o.append("</svg>")
    Path(path).write_text("\n".join(o), encoding="utf-8")


# ----------------------------------------------------------------------------- main

def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", help="name of the area (folder areas\\<name>)")
    ap.add_argument("--bbox", type=float, nargs=4, metavar="DEG",
                    help="the 4 numbers of openstreetmap.org's Export panel (any order), or S W N E")
    ap.add_argument("--center", type=float, nargs=2, metavar=("LAT", "LON"))
    ap.add_argument("--size", type=float, default=1000.0, help="with --center: side of the square, metres")
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=[],
                    help="default: census if there is none yet, pick if there is none (or --models changed)")
    ap.add_argument("--models", type=int, help="number of library models (default 12, or what was asked before)")
    ap.add_argument("--repick", action="store_true", help="pick the models again (made ones are kept)")
    ap.add_argument("--unique", nargs="+", default=[], metavar="WAY", help="also give these their own model")
    ap.add_argument("--not-unique", nargs="+", default=[], metavar="WAY", help="these use the library")
    ap.add_argument("--exclude", nargs="+", default=[], metavar="WAY", help="never pick these as a source")
    ap.add_argument("--no-unique", action="store_true", help="generate: library models only")
    ap.add_argument("--refresh", action="store_true", help="census: download OSM again")
    ap.add_argument("--style", help="one building style for all models of the area (kept in area.json): de, oldtown, "
                                    "rebuilt, postwar, late, modern, none, or a sentence; default (or --style auto): "
                                    "each building's era from describe.py")
    ap.add_argument("--gen-args", default="", help='generate: extra options for mapgen_auto.py, e.g. "--quality high"')
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    argv, i = [], 1
    while i < len(sys.argv):                                          # --gen-args "--quality high"
        if sys.argv[i] == "--gen-args" and i + 1 < len(sys.argv):
            argv.append(f"--gen-args={sys.argv[i + 1]}")
            i += 2
        else:
            argv.append(sys.argv[i])
            i += 1
    a = ap.parse_args(argv)
    root = HERE / "areas"
    if a.list:
        for p in sorted(root.glob("*/area.json")):
            ar, lib = read_json(p, {}), read_json(p.parent / "library.json", {})
            log(f"{ar.get('name'):16} box {ar.get('box')}  models {len(lib.get('models', []))} + unique "
                f"{len(lib.get('uniques', []))}")
        return 0
    if not a.name:
        ap.error("give the area a name, e.g.  python mapgen_area.py lieth --bbox ...")
    name = re.sub(r"[^A-Za-z0-9_\-]+", "_", a.name).strip("_-")
    adir = root / name
    area = read_json(adir / "area.json", {})
    box = None
    if a.bbox:
        box = parse_box(a.bbox)
    elif a.center:
        box = box_from_center(a.center[0], a.center[1], a.size)
    if box:
        if area.get("box") and [round(v, 7) for v in area["box"]] != [round(v, 7) for v in box]:
            log("  new box: the census is made again")
            a.refresh = True
        area.update(name=name, box=list(box), utm=[list(p) for p in box_utm(box)])
    if not area.get("box"):
        ap.error(f"areas\\{name} is new: give --bbox (4 numbers) or --center LAT LON --size M")
    for key, vals in (("unique", a.unique), ("not_unique", a.not_unique), ("exclude", a.exclude)):
        vals = [v if "/" in v else f"way/{v}" for v in vals]
        if vals:
            area[key] = sorted(set(area.get(key, [])) | set(vals))
            other = {"unique": "not_unique", "not_unique": "unique"}.get(key)
            if other:
                area[other] = sorted(set(area.get(other, [])) - set(vals))
    n = a.models or area.get("models") or 12
    area["models"] = n
    if a.style:
        area["style"] = a.style
    if area.get("style") == "auto":
        area.pop("style")
    write_json(adir / "area.json", area)
    s, w, nn, e = area["box"]
    ux = [p[0] for p in area["utm"]]
    uy = [p[1] for p in area["utm"]]
    log(f"area {name}: lat {s:.6f}-{nn:.6f}, lon {w:.6f}-{e:.6f} = {max(ux) - min(ux):.0f} x {max(uy) - min(uy):.0f} m")

    cen = read_json(adir / "census.json")
    new_census = "census" in a.steps or cen is None or a.refresh
    if new_census:
        log("\n===== census")
        cen = census(area, adir, refresh=a.refresh)
    elif a.unique or a.not_unique:
        classify(cen["buildings"], area)
        write_json(adir / "census.json", cen)
    c, g = census_table(cen["buildings"])
    log(f"\n  type  bldgs  rows/groups  what")
    for k in TYPES:
        if c.get(k):
            log(f"  {k:4} {c[k]:6} {len(g[k]) if k[0] == 'A' else '':>8}     {TYPES[k]}")
    log(f"  all  {len(cen['buildings']):6}")
    for f in cen["buildings"]:
        if f["type"] == "U":
            nm = f["tags"].get("name") or next((p.get("name") for p in f["pois"] if p.get("name")), "")
            log(f"  unique: {f['osm']:18} {nm[:40]:40} ({f.get('unique_reason')})")

    lib = read_json(adir / "library.json")
    if "pick" in a.steps or lib is None or a.repick or new_census or a.unique or a.not_unique or a.exclude \
            or (a.models and lib.get("models_asked") != a.models):
        log(f"\n===== pick: {n} library models")
        made = [m for m in (lib or {}).get("models", []) if m.get("made")]
        lib = pick(cen, area, n, keep=made)
        write_json(adir / "library.json", lib)
    svg_map(cen, adir / "census.svg")
    svg_map(cen, adir / "library.svg", lib)
    for t, k in sorted(lib["allocation"].items()):
        log(f"  {t}: {k} model(s) " + "  ".join(f"{m['model']}={m['source']} ({m['street']})"
                                              for m in lib["models"] if m["type"] == t))
    for small, into in lib.get("borrowed", {}).items():
        log(f"  {small} uses the models of {into} (fewer models than types)")
    ids = [m["source"] for m in lib["models"]] + ([] if a.no_unique else [u["source"] for u in lib["uniques"]])
    gen = shlex.split(a.gen_args)
    if area.get("style") and "--style" not in gen:
        gen += ["--style", area["style"]]
    cmd = [sys.executable, str(HERE / "mapgen_auto.py")] + ids + gen
    log(f"\n  maps: {adir / 'census.svg'}  and  {adir / 'library.svg'}")
    if "generate" not in a.steps:
        log(f"  next: python mapgen_area.py {name} --steps generate      ({len(ids)} models, ~{len(ids) * 12 / 60:.0f} h)")
        return 0
    log(f"\n===== generate: {len(ids)} models with mapgen_auto.py   (~{len(ids) * 12 / 60:.1f} h)")
    log("  " + " ".join(shlex.quote(x) for x in cmd[1:]))
    if a.dry_run:
        return 0
    rc = subprocess.call(cmd, cwd=str(HERE))
    index = read_json(HERE / "buildings" / "index.json", {})
    for m in lib["models"]:
        nm = index.get(m["source"])
        if nm and (HERE / "buildings" / nm / f"{nm}_lowpoly.glb").is_file():
            m["made"] = nm
    for u in lib["uniques"]:
        nm = index.get(u["source"])
        if nm and (HERE / "buildings" / nm / f"{nm}_lowpoly.glb").is_file():
            u["made"] = nm
    write_json(adir / "library.json", lib)
    log(f"  library: {sum(1 for m in lib['models'] if m.get('made'))}/{len(lib['models'])} models, "
        f"{sum(1 for u in lib['uniques'] if u.get('made'))}/{len(lib['uniques'])} unique made")
    return rc


if __name__ == "__main__":
    sys.exit(main())
