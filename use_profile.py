r"""
use_profile.py - what each building of an area is used for, floor by floor: one record per building ("use" in
areas\<area>\census.json), made from
    OSM      shops, cafes, restaurants, offices, doctors inside the outline and the floor they are on (level),
             outdoor seating, empty shops (shop=vacant), mall / department store / supermarket, building=retail /
             office / hotel ..., the street in front (pedestrian?), passages through it (tunnel=building_passage)
    ALKIS    the NRW cadastre (ALKIS vereinfacht, WFS of Geobasis NRW, licence dl-de/zero-2-0): the building's use as
             text (court, museum, car park ...) and its building parts: arcades, upper floors standing out over the
             ground floor (Auskragender Geschossteil), passages (Durchfahrt im Gebaeude), canopies, underground car
             parks. Downloaded once per area to areas\<area>\alkis.json
    LoD2     the use code already in the census (fn: 1000 housing, 1100 mixed with housing, 2000 business, 3xxx public)
house.py reads it: storey heights now; shop fronts, balconies, arcades / overhangs next.

    python use_profile.py InnerRing                         add / refresh "use" in areas\InnerRing\census.json
    python use_profile.py InnerRing --refresh               download ALKIS again
    python use_profile.py InnerRing --show way/66527916     one building's record
mapgen_area.py runs it at the end of its census step (no network: the census is written without it).
Pure Python + numpy (Windows Python, like mapgen_area.py).

Record (census building "use"):
    kind      residential | mixed | retail | office | department_store | hotel | public | parking | landmark
    gf        ground floor: house | shop | food | shop2 (two storeys of shop) | office | public | parking | closed
    upper     floors above: flats | offices | rooms | closed
    storeys   storey model for house.py: res | shop | public | parking
    balconies any | back | none          house_door  true / false (house entrance: steps, canopy)
    seating   cafe tables outside (outdoor_seating=yes)          vacant  every shop inside is empty
    street    the nearest street within 25 m: pedestrian | living_street | road | None; on_pedestrian: a pedestrian
              zone (highway=pedestrian) within 12 m
    pois      counts: shop, food, office, health, hotel, public, vacant, big (mall / department store / supermarket),
              upper (anything on level >= 1), shop_upper (shop / food on level >= 1)
    landmark  why it is one (church, tower / gate, museum, town hall, theatre, listed + wikidata), else null
    alkis     {"funktion", "name", "share"} of the ALKIS building under it (most overlap)
    parts     ALKIS building parts on it: [{"kind": overhang | arcade | passage | canopy | underground | tower |
              highrise | other, "area", "inside" (share inside the OSM outline), "ring" (UTM 32)}]
    passages  OSM ways through the building (tunnel=building_passage): [[(x, y) ...]] UTM 32
    why       short reasons
"""
import argparse
import json
import math
import os
import re
import ssl
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]   # (scripts in procedural\, data\, trellis\)
from stands import to_utm32                                           # noqa: E402  (next to this script)

VERSION = 1
WFS = "https://www.wfs.nrw.de/geobasis/wfs_nw_alkis_vereinfacht"
UA = "MapGen use_profile.py (research, Paderborn University)"
NS_A = "{http://repository.gdi-de.org/schemas/adv/produkt/alkis-vereinfacht/2.0}"
NS_G = "{http://www.opengis.net/gml/3.2}"

FOOD = {"cafe", "restaurant", "fast_food", "bar", "pub", "ice_cream", "biergarten", "nightclub", "food_court"}
SHOP_AMENITY = {"bank", "pharmacy", "bureau_de_change", "post_office", "money_transfer", "car_rental", "cinema",
                "casino", "gambling"}
HEALTH_AMENITY = {"doctors", "dentist", "clinic", "veterinary"}
PUBLIC_AMENITY = {"school", "university", "college", "kindergarten", "townhall", "library", "community_centre",
                  "theatre", "arts_centre", "hospital", "fire_station", "police", "courthouse", "social_centre",
                  "social_facility", "events_venue", "conference_centre", "music_school", "place_of_worship"}
BIG_SHOPS = {"mall", "department_store", "supermarket", "hypermarket", "wholesale"}
HOTEL = {"hotel", "guest_house", "hostel", "motel"}
CHURCH = {"church", "cathedral", "chapel", "mosque", "synagogue", "temple", "shrine"}
PUBLIC_BUILDING = {"school", "university", "college", "kindergarten", "hospital", "public", "civic", "government",
                   "train_station", "transportation", "fire_station", "sports_hall", "stadium", "museum",
                   "townhall", "library", "monastery", "religious", "dormitory"}
RETAIL_BUILDING = {"retail", "commercial", "kiosk", "supermarket"}
PED = {"pedestrian", "living_street"}
ROAD = {"residential", "tertiary", "secondary", "primary", "unclassified", "trunk", "tertiary_link",
        "secondary_link", "primary_link"}
PART_KIND = {"Auskragender Geschossteil": "overhang", "Arkade": "arcade", "Durchfahrt im Gebäude": "passage",
             "Tiefgarage": "underground", "Turm im Gebäude": "tower", "Hochhausgebäudeteil": "highrise",
             "Überdachung": "canopy", "Loggia": "loggia"}
ALKIS_PARKING = {"Parkhaus", "Parkdeck", "Tiefgarage"}
ALKIS_LANDMARK = {"Kirche": "church", "Kapelle": "church", "Moschee": "church", "Synagoge": "church",
                  "Museum": "museum", "Rathaus": "town hall", "Theater, Oper": "theatre",
                  "Stadt-, Torturm": "tower / gate"}
ALKIS_PUBLIC = ("Schule", "Krankenhaus", "Gericht", "Verwaltungsgebäude", "Bibliothek", "Bücherei", "Museum",
                "Rathaus", "Theater", "Kindertages", "Hochschul", "Gebäude für Bildung", "Gebäude für soziale",
                "Gebäude für Gesundheitswesen", "Gebäude für kulturelle", "Gebäude für religiöse", "Heilanstalt",
                "Sport-, Turnhalle", "Veranstaltungsgebäude", "Gemeindehaus", "Polizei", "Feuerwehr")


# OSM office=... of clubs, authorities, churches: rooms behind plain windows, no shop front
OFFICE_PUBLIC = {"ngo", "government", "religion", "association", "charity", "foundation", "educational_institution",
                 "political_party", "diplomatic", "research"}


def log(*a):
    print(*a, flush=True)


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(p, data, indent=1):
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=indent), encoding="utf-8")
    os.replace(tmp, p)


def fetch(url, timeout=180, tries=3):
    ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE") or None)
    err = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, context=ctx, timeout=timeout) as r:
                return r.read()
        except Exception as ex:                                           # noqa: BLE001  (retry, then report)
            err = ex
            time.sleep(2 + 3 * k)
    raise RuntimeError(f"{url}: {err}")


# ----------------------------------------------------------------------------- geometry (UTM 32, numpy)

def in_ring(px, py, ring):
    R = np.asarray(ring, float)
    inside = np.zeros(len(px), bool)
    x0, y0 = R[:, 0], R[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    for a, b, c, d in zip(x0, y0, x1, y1):
        if b != d:
            inside ^= ((b > py) != (d > py)) & (px < (c - a) * (py - b) / (d - b) + a)
    return inside


def inside_outline(px, py, outer, inner=()):
    ins = np.zeros(len(px), bool)
    for r in outer:
        ins |= in_ring(px, py, r)
    for r in inner:
        ins &= ~in_ring(px, py, r)
    return ins


def dist_ring(px, py, ring):
    R = np.asarray(ring, float)
    d = np.full(len(px), np.inf)
    for (ax, ay), (bx, by) in zip(R, np.roll(R, -1, 0)):
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / l2, 0, 1) if l2 > 0 else np.zeros(len(px))
        d = np.minimum(d, np.hypot(px - ax - t * dx, py - ay - t * dy))
    return d


def poly_area(r):
    R = np.asarray(r, float)
    return abs(float(np.sum(R[:, 0] * np.roll(R[:, 1], -1) - np.roll(R[:, 0], -1) * R[:, 1]))) / 2


def bbox(rings, pad=0.0):
    P = np.asarray([p for r in rings for p in r], float)
    return (P[:, 0].min() - pad, P[:, 1].min() - pad, P[:, 0].max() + pad, P[:, 1].max() + pad)


def overlaps(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def grid_in(outer, inner=(), step=None):
    """points of a grid inside an outline (step from its size: about 400-2,500 points)"""
    a = sum(poly_area(r) for r in outer)
    step = step or min(1.0, max(0.25, math.sqrt(max(a, 1e-6) / 1500.0)))
    x0, y0, x1, y1 = bbox(outer)
    gx, gy = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    gx, gy = gx.ravel(), gy.ravel()
    m = inside_outline(gx, gy, outer, inner)
    return gx[m], gy[m]


class Index:
    """buildings by 50 m cells (bbox), for quick 'which outlines are near'"""

    def __init__(self, feats, cell=50.0):
        self.cell, self.cells, self.feats = cell, {}, feats
        for k, f in enumerate(feats):
            x0, y0, x1, y1 = f["_bb"]
            for i in range(int(x0 // cell), int(x1 // cell) + 1):
                for j in range(int(y0 // cell), int(y1 // cell) + 1):
                    self.cells.setdefault((i, j), []).append(k)

    def near(self, bb):
        x0, y0, x1, y1 = bb
        out = set()
        for i in range(int(x0 // self.cell), int(x1 // self.cell) + 1):
            for j in range(int(y0 // self.cell), int(y1 // self.cell) + 1):
                out.update(self.cells.get((i, j), ()))
        return [self.feats[k] for k in sorted(out) if overlaps(self.feats[k]["_bb"], bb)]


# ----------------------------------------------------------------------------- ALKIS (WFS)

def alkis_download(utm_ring, path, margin=80.0, tile=1000.0):
    """ALKIS vereinfacht GebaeudeBauwerk (buildings, building parts, other structures) over the area + margin"""
    R = np.asarray(utm_ring, float)
    x0, y0 = R.min(0) - margin
    x1, y1 = R.max(0) + margin
    feats = {}
    nx, ny = max(1, math.ceil((x1 - x0) / tile)), max(1, math.ceil((y1 - y0) / tile))
    for i in range(nx):
        for j in range(ny):
            a0, a1 = x0 + (x1 - x0) * i / nx, x0 + (x1 - x0) * (i + 1) / nx
            b0, b1 = y0 + (y1 - y0) * j / ny, y0 + (y1 - y0) * (j + 1) / ny
            log(f"  ALKIS tile {i * ny + j + 1}/{nx * ny} ...")
            url = (f"{WFS}?SERVICE=WFS&REQUEST=GetFeature&VERSION=2.0.0&TYPENAMES=ave:GebaeudeBauwerk"
                   f"&BBOX={a0:.1f},{b0:.1f},{a1:.1f},{b1:.1f},urn:ogc:def:crs:EPSG::25832&COUNT=50000")
            root = ET.fromstring(fetch(url))
            for el in root.iter(NS_A + "GebaeudeBauwerk"):
                oid = (el.findtext(NS_A + "oid") or "").strip()
                if not oid or oid in feats:
                    continue
                outer, inner = [], []
                for pg in el.iter(NS_G + "Polygon"):
                    for role, lst in (("exterior", outer), ("interior", inner)):
                        for rg in pg.findall(f"{NS_G}{role}"):
                            pl = rg.find(f".//{NS_G}posList")
                            if pl is None or not pl.text:
                                continue
                            v = [float(t) for t in pl.text.split()]
                            dim = int(pl.get("srsDimension") or 2)
                            lst.append([[round(v[k], 2), round(v[k + 1], 2)] for k in range(0, len(v) - dim + 1, dim)])
                if not outer:
                    continue
                feats[oid] = {"oid": oid, "kind": el.findtext(NS_A + "gebnutzbez"),
                              "funktion": el.findtext(NS_A + "funktion"), "gfk": el.findtext(NS_A + "gfkzshh"),
                              "name": el.findtext(NS_A + "name"), "addr": el.findtext(NS_A + "lagebeztxt"),
                              "rellage": el.findtext(NS_A + "rellage"), "outer": outer, "inner": inner}
    data = {"from": WFS, "licence": "dl-de/zero-2-0 (Geobasis NRW)", "time": time.strftime("%Y-%m-%d %H:%M"),
            "box_utm32": [round(float(x0), 1), round(float(y0), 1), round(float(x1), 1), round(float(y1), 1)],
            "features": list(feats.values())}
    write_json(path, data, indent=None)
    return data


# ----------------------------------------------------------------------------- OSM

def osm_extras(osm):
    """from osm.json: POIs with all the tags that matter here (UTM), passages through buildings (UTM lines)"""
    nodes = {e["id"]: e for e in osm["elements"] if e["type"] == "node"}
    pois, passages = [], []
    for nd in nodes.values():
        t = nd.get("tags") or {}
        if not any(k in t for k in ("shop", "amenity", "office", "craft", "healthcare", "tourism")) or "entrance" in t:
            continue
        x, y = to_utm32(nd["lat"], nd["lon"])
        pois.append({"x": x, "y": y, "t": {k: t[k] for k in ("name", "shop", "amenity", "office", "craft", "healthcare",
                                                             "tourism", "level", "outdoor_seating", "disused:shop")
                                             if k in t}})
    for w in osm["elements"]:
        t = w.get("tags") or {}
        if w["type"] == "way" and t.get("tunnel") == "building_passage":
            pts = [to_utm32(nodes[i]["lat"], nodes[i]["lon"]) for i in w["nodes"] if i in nodes]
            if len(pts) >= 2:
                passages.append([(round(x, 2), round(y, 2)) for x, y in pts])
    return pois, passages


def poi_cat(t):
    if t.get("shop") == "vacant" or "disused:shop" in t:
        return "vacant"
    if t.get("shop") in BIG_SHOPS:
        return "big"
    if "shop" in t:
        return "shop"
    a = t.get("amenity")
    if a in FOOD:
        return "food"
    if a in SHOP_AMENITY:
        return "shop"
    if a in HEALTH_AMENITY or "healthcare" in t:
        return "health"
    if "office" in t:
        return "office"
    if "craft" in t:
        return "shop"
    if t.get("tourism") in HOTEL:
        return "hotel"
    if a in PUBLIC_AMENITY:
        return "public"
    return None


def levels_of(v):
    """OSM level -> [ints] ("0", "1", "-1", "0-1", "0;2") or None"""
    if v is None:
        return None
    s = str(v).replace(",", ".")
    m = re.fullmatch(r"\s*(-?\d+)\s*-\s*(-?\d+)\s*", s)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return list(range(min(a, b), max(a, b) + 1))
    out = [int(math.floor(float(x))) for x in re.findall(r"-?\d+(?:\.\d+)?", s)]
    return out or None


# ----------------------------------------------------------------------------- the record

def landmark_of(t, alk, area):
    b, a = t.get("building"), t.get("amenity")
    if b in CHURCH or a == "place_of_worship":
        return "church"
    fu = (alk or {}).get("funktion")
    if fu in ALKIS_LANDMARK:
        return ALKIS_LANDMARK[fu] + " (ALKIS)"
    if (alk or {}).get("kind") == "Turm" or t.get("man_made") == "tower" or b == "tower" or \
            t.get("historic") in ("city_gate", "tower", "castle"):
        return "tower / gate"
    if area < 10:
        return None
    if t.get("tourism") in ("museum", "attraction", "gallery") or b == "museum":
        return "museum"
    if b == "townhall" or a == "townhall":
        return "town hall"
    if a == "theatre":
        return "theatre"
    if (t.get("wikidata") or t.get("wikipedia")) and (t.get("heritage") or t.get("historic")) and t.get("name"):
        return "listed + wikidata"
    return None


def profile(f, pois_in, alk, parts, passages, street, dense):
    """the record for one census building (see the top)"""
    t = f["tags"]
    b = t.get("building")
    fn = (f.get("fn") or "").split("_")[-1]
    why = []
    c = {k: 0 for k in ("shop", "food", "office", "health", "hotel", "public", "vacant", "big", "upper", "shop_upper")}
    seating = False
    gf_shop = gf_food = 0
    for p in pois_in:
        k = poi_cat(p)
        if k is None:
            continue
        c[k] += 1
        lv = levels_of(p.get("level"))
        up = lv is not None and min(lv) >= 1
        c["upper"] += int(up)
        if k in ("shop", "food", "big", "vacant"):
            if up:
                c["shop_upper"] += 1
            if lv is None or min(lv) <= 0:
                if k == "food":
                    gf_food += 1
                else:
                    gf_shop += 1
            if lv is not None and min(lv) <= 0 and max(lv) >= 1:
                c["shop_upper"] += 1                                   # a shop on 0 and 1 ("0-1")
        if k == "food" and p.get("outdoor_seating") in ("yes", "terrace", "pedestrian_zone", "sidewalk"):
            seating = True
    alk_f = (alk or {}).get("funktion") or ""
    area = f.get("area") or 0.0
    try:
        lv_tag = float(str(t.get("building:levels")).replace(",", "."))
    except ValueError:
        lv_tag = None
    lm = landmark_of(t, alk, area)
    shopish = c["shop"] + c["food"] + c["big"] + c["vacant"]
    officish = c["office"] + c["health"]

    # what the building is
    if lm:
        kind = "landmark"
        why.append(f"landmark: {lm}")
    elif fn in ("2461", "2462") or alk_f in ALKIS_PARKING or b == "parking" or \
            (t.get("amenity") == "parking" and b not in ("garage", "garages", "carport")):
        kind = "parking"
    elif fn.startswith("3") or b in PUBLIC_BUILDING or t.get("amenity") in PUBLIC_AMENITY or \
            any(s in alk_f for s in ALKIS_PUBLIC):
        kind = "public"
        why.append(f"public: {alk_f or b or fn}")
    elif t.get("office") in OFFICE_PUBLIC and not t.get("shop"):       # (2026-12-22: OSM's own tag first)
        kind = "public"
        why.append(f"OSM office={t.get('office')}: no shop")
    elif t.get("office") and not t.get("shop") and shopish == 0:
        kind = "office"
        why.append(f"OSM office={t.get('office')}")
    elif t.get("shop") in BIG_SHOPS or b == "supermarket" or (c["big"] and area >= 400) or \
            (b in RETAIL_BUILDING and area >= 2000):
        kind = "department_store"
    elif b == "hotel" or t.get("tourism") in HOTEL or (c["hotel"] and b not in ("apartments", "house", "residential")):
        kind = "hotel"
    elif b == "office" or (fn == "2000" and officish > shopish):
        kind = "office"
    elif b in RETAIL_BUILDING or fn == "2000":
        kind = "retail"
    elif fn == "1100" or shopish or officish:
        kind = "mixed"
    else:
        kind = "residential"

    # ground floor
    if kind in ("landmark", "public"):
        gf = "public"
    elif kind == "parking":
        gf = "parking"
    elif kind == "department_store":
        gf = "shop2"
    elif kind == "hotel":
        gf = "food" if gf_food else "public"
    elif gf_shop + gf_food:
        if c["shop_upper"] or (kind == "retail" and (lv_tag or 0) >= 2 and area >= 600):
            gf = "shop2"
        else:
            gf = "food" if gf_food > gf_shop else "shop"
    elif kind == "retail":
        gf = "shop"
    elif officish:
        gf = "office"
    elif kind == "office":
        gf = "office"
    elif kind == "mixed" and (street.get("on_pedestrian") or dense >= 3):
        gf = "shop"
        why.append("mixed use on a shopping street, no POI: shop front assumed")
    else:
        gf = "house"
    vacant = c["vacant"] > 0 and c["vacant"] == shopish

    # floors above, storeys, balconies, entrance
    upper = {"landmark": "closed", "parking": "closed", "department_store": "closed", "public": "rooms",
             "hotel": "rooms", "office": "offices", "retail": "offices"}.get(kind, "flats")
    if kind == "retail" and (lv_tag or 0) >= 3 and not officish:
        upper = "flats" if fn == "1100" else "offices"
    if kind == "mixed" and c["upper"] >= 2 and officish >= 2 and gf != "house":
        upper = "offices"
    if kind in ("landmark", "public"):
        storeys = "public"
    elif kind == "parking":
        storeys = "parking"
    elif kind == "residential" or (kind == "mixed" and gf == "house" and fn != "1100"):
        storeys = "res"
    else:
        storeys = "shop"
    balconies = {"residential": "any", "mixed": "back", "hotel": "back"}.get(kind, "none")
    if kind == "mixed" and gf == "house" and not street.get("on_pedestrian"):
        balconies = "any"
    house_door = kind in ("residential", "mixed")
    return {"v": VERSION, "kind": kind, "gf": gf, "upper": upper, "storeys": storeys, "balconies": balconies,
            "house_door": house_door, "seating": seating, "vacant": vacant,
            "street": street.get("kind"), "on_pedestrian": bool(street.get("on_pedestrian")),
            "pois": {k: v for k, v in c.items() if v}, "landmark": lm,
            "alkis": ({"funktion": alk.get("funktion"), "name": alk.get("name"), "share": alk.get("_share")}
                      if alk else None),
            "parts": parts, "passages": passages, "why": why}


def street_of(f, streets_near):
    """the nearest street of a building (within 25 m), and is a pedestrian street within 12 m"""
    O = np.asarray(f["outer"][0], float)
    seg = np.diff(O, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    sx = np.concatenate([np.linspace(O[k, 0], O[k + 1, 0], max(2, int(L[k]) + 1)) for k in range(len(seg))])
    sy = np.concatenate([np.linspace(O[k, 1], O[k + 1, 1], max(2, int(L[k]) + 1)) for k in range(len(seg))])
    best, ped = (None, 25.0), False
    for kind, line in streets_near:
        P = np.asarray(line, float)
        d = float("inf")
        for (ax, ay), (bx, by) in zip(P[:-1], P[1:]):
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            tt = np.clip(((sx - ax) * dx + (sy - ay) * dy) / l2, 0, 1) if l2 > 0 else np.zeros(len(sx))
            d = min(d, float(np.min(np.hypot(sx - ax - tt * dx, sy - ay - tt * dy))))
        k = "pedestrian" if kind == "pedestrian" else ("living_street" if kind == "living_street" else "road")
        if d < best[1]:
            best = (k, d)
        if kind == "pedestrian" and d < 12.0:                           # a pedestrian zone (not a living street)
            ped = True
    return {"kind": best[0], "on_pedestrian": ped}


def add(cen, adir, log=log, refresh=False):
    """add / refresh "use" on every census building (cen as written by mapgen_area.census); -> summary counts"""
    adir = Path(adir)
    t0 = time.time()
    osm = read_json(adir / "osm.json")
    if osm is None:
        raise RuntimeError(f"no {adir / 'osm.json'} (run mapgen_area.py's census first)")
    ap = adir / "alkis.json"
    alkis = None if refresh else read_json(ap)
    if alkis is None:
        try:
            log("  ALKIS (NRW cadastre, WFS): downloading ...")
            alkis = alkis_download(cen["utm"], ap)
        except Exception as ex:                                       # noqa: BLE001  (no network: OSM + LoD2 only)
            log(f"  ALKIS not available ({ex}) - use profile from OSM + LoD2 only")
            alkis = {"features": []}
    feats = [f for f in cen["buildings"]]
    for f in feats:
        f["_bb"] = bbox(f["outer"])
    idx = Index(feats)
    pois, pas = osm_extras(osm)

    # POIs -> buildings (inside the outline or within 1 m of it), as the census does
    pin = {f["osm"]: [] for f in feats}
    shoppos = []
    for p in pois:
        k = poi_cat(p["t"])
        if k in ("shop", "food", "big", "vacant"):
            shoppos.append((p["x"], p["y"]))
        for f in idx.near((p["x"] - 1, p["y"] - 1, p["x"] + 1, p["y"] + 1)):
            px, py = np.array([p["x"]]), np.array([p["y"]])
            if inside_outline(px, py, f["outer"], f["inner"])[0] or dist_ring(px, py, f["outer"][0])[0] < 1.0:
                pin[f["osm"]].append(p["t"])
                break
    SP = np.asarray(shoppos, float) if shoppos else np.zeros((0, 2))

    # ALKIS buildings / parts -> OSM buildings
    a_bld, a_parts = [], []
    for a in alkis.get("features", []):
        a["_bb"] = bbox(a["outer"])
        k = a.get("kind") or ""
        if k == "Bauteil" or a.get("funktion") == "Überdachung":
            a_parts.append(a)
        elif k in ("Gebäude", "Turm", "Historisches Bauwerk oder historische Einrichtung"):
            a_bld.append(a)
    aidx = Index(a_bld) if a_bld else None
    alk_of = {}
    for f in feats:
        if aidx is None:
            break
        gx, gy = grid_in(f["outer"], f["inner"])
        if not len(gx):
            continue
        best = None
        for a in aidx.near(f["_bb"]):
            k = int(inside_outline(gx, gy, a["outer"], a["inner"]).sum())
            if k and (best is None or k > best[0]):
                best = (k, a)
        if best and best[0] >= 0.3 * len(gx):
            alk_of[f["osm"]] = dict(best[1], _share=round(best[0] / len(gx), 2))
    parts_of = {}
    for a in a_parts:
        gx, gy = grid_in(a["outer"], a["inner"], step=0.25)
        if not len(gx):
            continue
        best = None
        for f in idx.near((a["_bb"][0] - 1.5, a["_bb"][1] - 1.5, a["_bb"][2] + 1.5, a["_bb"][3] + 1.5)):
            k = int(inside_outline(gx, gy, f["outer"], f["inner"]).sum())
            if best is None or k > best[0]:
                best = (k, f)
        if best is None:
            continue
        share = best[0] / len(gx)
        if share < 0.3:                                                # outside the outline: close to it?
            cx, cy = float(gx.mean()), float(gy.mean())
            if float(dist_ring(np.array([cx]), np.array([cy]), best[1]["outer"][0])[0]) > 1.5:
                continue
        kind = PART_KIND.get(a.get("funktion") or "", "other")
        parts_of.setdefault(best[1]["osm"], []).append(
            {"kind": kind, "funktion": a.get("funktion"), "area": round(poly_area(a["outer"][0]), 1),
             "inside": round(share, 2), "ring": a["outer"][0]})

    # passages through buildings
    pas_of = {}
    for line in pas:
        P = np.asarray(line, float)
        bb = (P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max())
        sx = np.concatenate([np.linspace(P[k, 0], P[k + 1, 0], 12) for k in range(len(P) - 1)])
        sy = np.concatenate([np.linspace(P[k, 1], P[k + 1, 1], 12) for k in range(len(P) - 1)])
        for f in idx.near(bb):
            if inside_outline(sx, sy, f["outer"], f["inner"]).sum() >= 2:
                pas_of.setdefault(f["osm"], []).append([list(q) for q in line])

    # streets near each building
    streets = [(s["kind"], s["line"]) for s in cen.get("streets", []) if s["kind"] in PED | ROAD]
    sb = [(k, l, (min(p[0] for p in l), min(p[1] for p in l), max(p[0] for p in l), max(p[1] for p in l)))
          for k, l in streets]
    counts = {}
    for f in feats:
        bb = (f["_bb"][0] - 25, f["_bb"][1] - 25, f["_bb"][2] + 25, f["_bb"][3] + 25)
        st = street_of(f, [(k, l) for k, l, b in sb if overlaps(b, bb)])
        dense = int(np.sum(np.hypot(SP[:, 0] - f["cx"], SP[:, 1] - f["cy"]) < 25.0)) if len(SP) else 0
        if f.get("type") == "G" or f["tags"].get("building") in ("garage", "garages", "carport", "shed", "roof"):
            u = {"v": VERSION, "kind": "garage", "gf": "closed", "upper": "closed", "storeys": "res",
                 "balconies": "none", "house_door": False, "parts": parts_of.get(f["osm"], []), "why": []}
        else:
            u = profile(f, pin[f["osm"]], alk_of.get(f["osm"]), parts_of.get(f["osm"], []), pas_of.get(f["osm"], []),
                        st, dense)
        f["use"] = u
        for key in (f"kind {u['kind']}", f"gf {u['gf']}"):
            counts[key] = counts.get(key, 0) + 1
        for p in u["parts"]:
            counts[f"part {p['kind']}"] = counts.get(f"part {p['kind']}", 0) + 1
        if u.get("landmark"):
            counts["landmarks"] = counts.get("landmarks", 0) + 1
    for f in feats:
        f.pop("_bb", None)
    cen["use_profile"] = {"version": VERSION, "made": time.strftime("%Y-%m-%d %H:%M"),
                          "alkis_features": len(alkis.get("features", [])), "osm_pois": len(pois),
                          "passages": len(pas)}
    log(f"  use profile: {len(feats)} buildings in {time.time() - t0:.0f} s; ALKIS {len(a_bld)} buildings + "
        f"{len(a_parts)} parts / canopies, OSM {len(pois)} POIs + {len(pas)} passages")
    for grp in ("kind", "gf", "part"):
        log("    " + ", ".join(f"{k.split(' ', 1)[1]} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])
                               if k.startswith(grp + " ")))
    log(f"    landmarks {counts.get('landmarks', 0)}")
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("area")
    p.add_argument("--refresh", action="store_true", help="download ALKIS again")
    p.add_argument("--show", nargs="*", default=None, help="print these buildings' records (osm ids)")
    a = p.parse_args()
    adir = HERE / "areas" / a.area
    cen = read_json(adir / "census.json")
    if cen is None:
        sys.exit(f"no {adir / 'census.json'} - run  python mapgen_area.py {a.area} ...  first")
    if a.show is None or a.refresh or not all("use" in f for f in cen["buildings"]):
        log(f"{a.area}: use profile ...")
        add(cen, adir, refresh=a.refresh)
        write_json(adir / "census.json", cen)
        log(f"  -> {adir / 'census.json'}")
    for osm in a.show or []:
        f = next((b for b in cen["buildings"] if b["osm"] == osm), None)
        if f is None:
            log(f"{osm}: not in the census")
            continue
        u = dict(f.get("use") or {})
        u["parts"] = [dict(q, ring=f"{len(q['ring'])} points") for q in u.get("parts", [])]
        u["passages"] = f"{len(u.get('passages', []))} lines"
        log(f"{osm} {f['tags'].get('name') or ''} {f['tags'].get('addr:street') or ''} "
            f"{f['tags'].get('addr:housenumber') or ''}:")
        log(json.dumps(u, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
