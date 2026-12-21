r"""
describe.py - what Qwen is told about ONE building besides its picture, from open data:

    era      when the buildings around it were built: Zensus 2022, "Gebaeude nach Baujahr (Jahrzehnte)" in the
             100 m grid (Destatis open data, dl-de/by-2-0). It is the decade most buildings of its 100 m cell were
             built in, not this house's own year. The era also picks the style preset of qwen_views.py:
             before 1919 oldtown, 1919-1949 de, 1950s rebuilt, 1960s-70s postwar, 1980s-2000s late, 2010+ modern
    roof     NRW 3D building model LoD2 (opengeodata.nrw.de): roof shape, pitch, eaves and ridge height above the
             ground, whether the ridge runs along the front (long roof slopes to the street) or across it (gable
             to the street)
    size     width along its front and depth (OSM outline + the front found by nrw_building.py)
    storeys  OSM building:levels; if OSM has none, an estimate from the eaves height (returned, not in the text)

mapgen_auto.py adds the text to the Qwen prompt (qwen_views.py --describe) and, without --style, uses the era's
preset. By hand, for buildings already prepared (buildings\<name>\work\building.json):

    python data\describe.py way/336569885 way/124554357        print what Qwen would be told
    python data\describe.py --all                              every building in buildings\

Downloads are kept: areas\_lod2\LoD2_32_<E>_<N>_1_NW.gml (+ a small .json of it), areas\_zensus\ (the 22 MB zip
once, then one small json per 10 km square). Windows Python + numpy, nothing else.
"""
import argparse
import io
import json
import math
import os
import re
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]                         # the Automation folder (this script is in data)
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]   # (scripts in procedural\, data\, trellis\)
import numpy as np                                                    # noqa: E402

ZENSUS_URL = "https://www.destatis.de/static/DE/zensus/gitterdaten/Gebaeude_nach_Baujahr_Jahrzehnte.zip"
DECADES = ["Vor1919", "a1919bis1949", "a1950bis1959", "a1960bis1969", "a1970bis1979", "a1980bis1989",
           "a1990bis1999", "a2000bis2009", "a2010bis2015", "a2016undspaeter"]
ERA_WORDS = ["before 1919", "between 1919 and 1949", "in the 1950s", "in the 1960s", "in the 1970s", "in the 1980s",
             "in the 1990s", "in the 2000s", "in the early 2010s", "after 2015"]
ERA_STYLE = ["oldtown", "de", "rebuilt", "postwar", "postwar", "late", "late", "late", "modern", "modern"]
LANDMARK = {"church", "cathedral", "chapel", "mosque", "synagogue", "temple", "monastery", "castle", "palace",
            "train_station", "civic", "government", "townhall", "museum"}
ROOF_NAME = {"1000": "flat", "2100": "mono-pitch", "2200": "staggered mono-pitch", "3100": "gabled", "3200": "hipped",
             "3300": "half-hipped", "3400": "mansard", "3500": "pyramid", "3600": "conical", "3700": "dome",
             "3800": "saw-tooth", "3900": "barrel", "4000": "tower", "5000": "combined", "9999": None}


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
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


# ----------------------------------------------------------------------------- ETRS89-LAEA (EPSG:3035)

def to_laea(lat, lon):
    """EPSG:3035 (Lambert azimuthal equal-area, GRS80; EPSG guidance note 7-2) -> (E, N) metres"""
    a, f = 6378137.0, 1 / 298.257222101
    e2 = f * (2 - f)
    e = math.sqrt(e2)
    lat0, lon0, FE, FN = math.radians(52.0), math.radians(10.0), 4321000.0, 3210000.0

    def q(p):
        s = math.sin(p)
        return (1 - e2) * (s / (1 - e2 * s * s) - math.log((1 - e * s) / (1 + e * s)) / (2 * e))
    qp, q0, qq = q(math.pi / 2), q(lat0), q(math.radians(lat))
    b0, b = math.asin(q0 / qp), math.asin(qq / qp)
    rq = a * math.sqrt(qp / 2)
    d = a * (math.cos(lat0) / math.sqrt(1 - e2 * math.sin(lat0) ** 2)) / (rq * math.cos(b0))
    dl = math.radians(lon) - lon0
    B = rq * math.sqrt(2 / (1 + math.sin(b0) * math.sin(b) + math.cos(b0) * math.cos(b) * math.cos(dl)))
    return FE + B * d * math.cos(b) * math.sin(dl), FN + (B / d) * (math.cos(b0) * math.sin(b) - math.sin(b0) * math.cos(b) * math.cos(dl))


# ----------------------------------------------------------------------------- Zensus 2022: building age

def _fetch(url, timeout=300):
    import ssl
    import urllib.request
    ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE") or None)
    req = urllib.request.Request(url, headers={"User-Agent": "mapgen-automation/1.0 (Uni Paderborn research)"})
    with urllib.request.urlopen(req, context=ctx, timeout=timeout) as r:
        return r.read()


def zensus_tile(e10, n10, cache):
    """the 100 m cells of one 10 km square (LAEA km // 10) -> {"<x>_<y>": [counts per decade]}"""
    js = Path(cache) / f"baujahr_{e10}_{n10}.json"
    got = read_json(js)
    if got is not None:
        return got
    z = Path(cache) / "Gebaeude_nach_Baujahr_Jahrzehnte.zip"
    if not z.is_file():
        log("  Zensus 2022: downloading building ages (22 MB, once) ...")
        z.parent.mkdir(parents=True, exist_ok=True)
        z.write_bytes(_fetch(ZENSUS_URL))
    out = {}
    with zipfile.ZipFile(z) as zf:
        name = next(n for n in zf.namelist() if n.endswith("100m-Gitter.csv"))
        with zf.open(name) as fh:
            rd = io.TextIOWrapper(fh, encoding="utf-8", errors="replace")
            hdr = rd.readline().strip().split(";")
            ix, iy = hdr.index("x_mp_100m"), hdr.index("y_mp_100m")
            cols = [hdr.index(d) for d in DECADES]
            x0, y0 = e10 * 10000, n10 * 10000
            for line in rd:
                p = line.rstrip("\n").split(";")
                try:
                    x, y = int(p[ix]), int(p[iy])
                except (ValueError, IndexError):
                    continue
                if x0 <= x < x0 + 10000 and y0 <= y < y0 + 10000:
                    out[f"{x}_{y}"] = [int(p[c]) if p[c].strip().isdigit() else 0 for c in cols]
    write_json(js, out)
    return out


def era(lat, lon, cache):
    """-> (index of the decade most buildings around were built in, share, second decade index or None)"""
    E, N = to_laea(lat, lon)
    cx, cy = int(E // 100) * 100 + 50, int(N // 100) * 100 + 50
    counts = np.zeros(len(DECADES))
    for ring in (0, 1):                                              # its own cell, else the 8 around it too
        for dx in range(-ring, ring + 1):
            for dy in range(-ring, ring + 1):
                if ring and not (dx or dy):
                    continue
                x, y = cx + 100 * dx, cy + 100 * dy
                tile = zensus_tile(int(x // 10000), int(y // 10000), cache)
                counts += np.array(tile.get(f"{x}_{y}", [0] * len(DECADES)), float)
        if counts.sum() >= 3:
            break
    if counts.sum() <= 0:
        return None
    order = np.argsort(-counts)
    share = counts[order[0]] / counts.sum()
    second = int(order[1]) if counts[order[1]] >= 0.25 * counts.sum() else None
    return int(order[0]), float(share), second


# ----------------------------------------------------------------------------- NRW LoD2: the roof

def lod2_compact(e, n, cache):
    """the buildings of one LoD2 tile, small: ground rings (2D), roof polygons (3D), ground z, roof type"""
    js = Path(cache) / f"LoD2_32_{e}_{n}_1_NW.json"
    got = read_json(js)
    if got is not None:
        return got
    import xml.etree.ElementTree as ET
    import mapgen_area
    p = mapgen_area.lod2_file(e, n, cache)
    if p is None:
        return []
    B, G = mapgen_area.B_, mapgen_area.G_
    NS = mapgen_area.NS

    def polys(el, kind):
        out = []
        for s in el.findall(f"bldg:boundedBy/bldg:{kind}", NS):
            for pl in s.iter(G + "posList"):
                v = [float(x) for x in pl.text.split()]
                out.append([[round(v[i], 2), round(v[i + 1], 2), round(v[i + 2], 2)] for i in range(0, len(v) - 2, 3)])
        return out
    res = []
    for _, el in ET.iterparse(str(p), events=("end",)):
        if el.tag != B + "Building":
            continue
        pieces = [el] + el.findall("bldg:consistsOfBuildingPart/bldg:BuildingPart", NS)
        ground, roofs, rt = [], [], None
        for pc in pieces:
            ground += polys(pc, "GroundSurface")
            roofs += polys(pc, "RoofSurface")
            r = pc.find("bldg:roofType", NS)
            rt = rt or (r.text if r is not None else None)
        fn = el.find("bldg:function", NS)
        bid, fn = el.get(G + "id"), (fn.text if fn is not None else None)
        el.clear()
        if not ground:
            continue
        res.append({"id": bid, "fn": fn, "roof_type": rt,
                    "zg": min(q[2] for r in ground for q in r), "ground": [[q[:2] for q in r] for r in ground],
                    "roofs": roofs})
    write_json(js, res)
    return res


# how LoD2 got a building's roof height (AdV product standard, DatenquelleDachhoehe): 1000 laser scan, 2000 from the
# number of storeys, 3000 a standard value, 4000 / 5000 photogrammetry (manual / automatic), 6000 entered by hand,
# 7000 topographic survey
LOD2_MEASURED = {"1000", "4000", "5000", "7000"}


def lod2_sources(e, n, cache):
    """{LoD2 building id: [DatenquelleDachhoehe codes of it and its parts]} of one tile, from its CityGML (kept next to
    it as LoD2_32_<e>_<n>_1_NW.src.json); {} when the GML is not there"""
    js = Path(cache) / f"LoD2_32_{e}_{n}_1_NW.src.json"
    got = read_json(js)
    if got is not None:
        return got
    p = Path(cache) / f"LoD2_32_{e}_{n}_1_NW.gml"
    if not p.is_file():
        return {}
    s = p.read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r'<bldg:Building gml:id="([^"]+)"', s):
        j = s.find("</bldg:Building>", m.end())
        out[m.group(1)] = sorted(set(re.findall(r'name="DatenquelleDachhoehe">\s*<gen:value>(\d+)<', s[m.end():j])))
    write_json(js, out)
    return out


def roof_of(outer_utm, cache):
    """LoD2 building under the OSM outline -> roof facts, or None"""
    import nrw_building as nrw
    nrw.np = np
    xs = [p[0] for r in outer_utm for p in r]
    ys = [p[1] for r in outer_utm for p in r]
    bb = (min(xs), min(ys), max(xs), max(ys))
    gx, gy = np.meshgrid(np.arange(bb[0] + 0.25, bb[2], 0.5), np.arange(bb[1] + 0.25, bb[3], 0.5))
    gx, gy = gx.ravel(), gy.ravel()
    m = nrw.inside_outline(gx, gy, outer_utm, [])
    gx, gy = gx[m], gy[m]
    if not len(gx):
        return None
    best = None
    for e in range(int(bb[0] // 1000), int(bb[2] // 1000) + 1):
        for n in range(int(bb[1] // 1000), int(bb[3] // 1000) + 1):
            for b in lod2_compact(e, n, cache):
                g = b["ground"]
                bx = [q[0] for r in g for q in r]
                by = [q[1] for r in g for q in r]
                if max(bx) < bb[0] or min(bx) > bb[2] or max(by) < bb[1] or min(by) > bb[3]:
                    continue
                ins = np.zeros(len(gx), bool)
                for r in g:
                    ins |= nrw.in_ring(gx, gy, [tuple(q) for q in r])
                if ins.sum() and (best is None or ins.sum() > best[0]):
                    best = (int(ins.sum()), b)
    if best is None or best[0] < 0.4 * len(gx):
        return None
    b = best[1]
    zg = b["zg"]
    faces = []                                                       # (area, slope deg, downhill unit (E, N), z)
    for poly in b["roofs"]:
        P = np.asarray(poly, float)
        if len(P) < 3:
            continue
        P = P - P[0]
        nrm = np.zeros(3)
        for i in range(len(P) - 1):                                  # Newell
            nrm += np.cross(P[i], P[i + 1])
        area = np.linalg.norm(nrm) / 2
        if area < 1.0:
            continue
        nrm /= np.linalg.norm(nrm)
        if nrm[2] < 0:
            nrm = -nrm
        slope = math.degrees(math.acos(min(1.0, nrm[2])))
        h = np.array(nrm[:2])
        faces.append((area, slope, h / np.linalg.norm(h) if np.linalg.norm(h) > 1e-6 else None,
                      [q[2] for q in poly]))
    if not faces:
        return None
    sloped = [f for f in faces if f[1] >= 8]
    tops = [z for f in faces for z in f[3]]
    out = {"lod2": b["id"], "roof": ROOF_NAME.get(b["roof_type"] or "9999"), "ridge_m": round(max(tops) - zg, 1)}
    if sloped and sum(f[0] for f in sloped) > 0.3 * sum(f[0] for f in faces):
        w = np.array([f[0] for f in sloped])
        sl = np.array([f[1] for f in sloped])
        order = np.argsort(sl)
        cum = np.cumsum(w[order])
        out["pitch_deg"] = int(round(float(sl[order][np.searchsorted(cum, cum[-1] / 2)]) / 5) * 5)
        out["eaves_m"] = round(float(np.percentile([min(f[3]) for f in sloped], 25)) - zg, 1)
        big = max(sloped, key=lambda f: f[0])                        # direction of the biggest slope
        out["main_slope_deg"] = round(math.degrees(math.atan2(big[2][0], big[2][1])) % 360, 1) if big[2] is not None else None
    else:
        out["pitch_deg"] = 0
        out["eaves_m"] = out["ridge_m"]
    return out


# ----------------------------------------------------------------------------- the text

def number(n):
    return {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}.get(n, str(n))


def describe(info, cache=None):
    """building.json (nrw_building.py) -> {"text", "style", "era", "storeys_estimate", ...}"""
    cache = Path(cache or HERE / "areas")
    place = info.get("place") or {}
    lat, lon = (place.get("origin_latlon") or [None, None])[:2]
    E0, N0 = (place.get("origin_utm32") or [0, 0])[:2]
    tags = (info.get("osm") or {}).get("tags", {})
    out, words = {"source": []}, []
    # landmarks (churches, listed / historic buildings, ...) keep their own style: the age of the houses around
    # them says nothing about them (the Rathaus stands in a 1950s cell)
    landmark = bool(tags.get("historic") or tags.get("heritage") or tags.get("wikidata") or tags.get("wikipedia")
                    or tags.get("building") in LANDMARK or tags.get("amenity") == "place_of_worship")
    out["landmark"] = landmark
    if lat is not None and not landmark:
        try:
            er = era(lat, lon, cache / "_zensus")
        except Exception as ex:                                        # noqa: BLE001  (no download: no era)
            er = None
            out["era_error"] = str(ex)
        if er:
            i, share, second = er
            out.update(era=DECADES[i], era_share=round(share, 2), style=ERA_STYLE[i])
            when = ERA_WORDS[i] if second is None or abs(second - i) != 1 else \
                f"{ERA_WORDS[min(i, second)]} or {ERA_WORDS[max(i, second)].replace('in the ', '')}"
            words.append(f"It was built {when}, like the houses around it.")
            out["source"].append("Zensus 2022 (Destatis, dl-de/by-2-0)")
    outline = info.get("outline") or {}
    outer = [[(E0 + x, N0 + y) for x, y in r] for r in outline.get("outer_m", [])]
    front = (info.get("front") or {}).get("bearing_deg")
    if outer and front is not None:
        f = np.array([math.sin(math.radians(front)), math.cos(math.radians(front))])
        p = np.array([f[1], -f[0]])
        pts = np.array([q for r in outer for q in r])
        w, d = float(np.ptp(pts @ p)), float(np.ptp(pts @ f))
        out.update(width_m=round(w, 1), depth_m=round(d, 1))
        words.append(f"It is about {w:.0f} m wide along its front and {d:.0f} m deep.")
    roof = None
    if outer:
        try:
            roof = roof_of(outer, cache / "_lod2")
        except Exception as ex:                                        # noqa: BLE001
            out["roof_error"] = str(ex)
    if roof:
        out.update(roof)
        out["source"].append("NRW LoD2 (Geobasis NRW, dl-de/zero-2-0)")
        osm = tags.get("roof:shape", "").strip().lower()
        osm = {"skillion": "mono-pitch", "lean_to": "mono-pitch"}.get(osm, osm.replace("_", " "))
        pitch, lod = roof["pitch_deg"], roof.get("roof")
        pitched = pitch >= 16 and roof["ridge_m"] - roof["eaves_m"] >= 1.5
        # OSM and the measured roof disagree (OSM "flat" on a 65 deg roof, "gabled" on a flat one): the measured
        # roof wins and mapgen_auto.py does not pass OSM's --roof on
        out["roof_conflict"] = bool((osm == "flat" and pitched) or (osm and osm != "flat" and pitch < 8))
        if pitch < 8:
            words.append(f"Its roof is flat; the top of the walls is about {roof['ridge_m']:.0f} m above the ground.")
        elif pitch < 16:
            words.append(f"Its roof is almost flat ({'a ' + lod + ' roof of ' if lod and lod != 'combined' else ''}"
                         f"about {pitch} degrees); the walls are about {roof['eaves_m']:.1f} m high and the top is "
                         f"about {roof['ridge_m']:.1f} m above the ground.")
        else:
            shape = osm if (osm and osm != "flat" and not out["roof_conflict"]) else (lod if lod != "combined" else None)
            steep = "a steep" if pitch >= 40 else ("a moderately pitched" if pitch >= 25 else "a low-pitched")
            kind = f"{steep} {shape} roof" if shape else f"{steep} roof"
            # eaves too low for OSM's storeys (a mansard / odd roof in LoD2): only the top height is said
            try:
                lv = int(float(tags.get("building:levels")))
            except (TypeError, ValueError):
                lv = 0
            if pitch >= 60 or (lv and roof["eaves_m"] < 2.4 * lv - 0.5):
                words.append(f"It has {kind}; its top is about {roof['ridge_m']:.1f} m above the ground.")
            else:
                words.append(f"It has {kind} of about {pitch} degrees: the walls are about "
                             f"{roof['eaves_m']:.1f} m high up to the eaves and the ridge is about "
                             f"{roof['ridge_m']:.1f} m above the ground.")
            ms = roof.get("main_slope_deg")
            if ms is not None and front is not None:
                diff = abs((ms - front + 180) % 360 - 180)
                if diff < 35 or diff > 145:
                    words.append("The ridge runs along the front, so the long roof slopes face the street.")
                elif 55 < diff < 125:
                    words.append("The gable end faces the front.")
    # storeys: OSM, else an estimate from the eaves (not in the text: qwen_views has its own storey sentence)
    try:
        out["storeys_osm"] = int(float(tags.get("building:levels")))
    except (TypeError, ValueError):
        ev = (roof or {}).get("eaves_m")
        if ev:
            old = out.get("era") in ("Vor1919", "a1919bis1949")
            out["storeys_estimate"] = max(1, int(round((ev - 0.5) / (3.4 if old else 2.85))))
    out["text"] = " ".join(words)
    return out


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="*", help="way/<id>, <id> or folder names under buildings\\")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--root", default=str(HERE / "buildings"))
    a = ap.parse_args()
    root = Path(a.root)
    index = read_json(root / "index.json", {})
    names = sorted(d.name for d in root.iterdir() if (d / "work" / "building.json").is_file()) if a.all else []
    for it in a.items:
        key = it if "/" in it else (f"way/{it}" if it.isdigit() else None)
        names.append(index.get(key) if key else it)
    for nm in names:
        info = read_json(root / str(nm) / "work" / "building.json")
        if not info:
            log(f"{nm}: not prepared (no work\\building.json)")
            continue
        d = describe(info)
        log(f"\n{nm}\n  style: {d.get('style')}   era: {d.get('era')} ({d.get('era_share')})   "
            f"storeys OSM {d.get('storeys_osm')} / estimate {d.get('storeys_estimate')}\n  {d['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
