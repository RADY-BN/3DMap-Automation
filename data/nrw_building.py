r"""
nrw_building.py - one OSM building -> its own piece of the NRW 3D-Mesh (the model www.dz.nrw.de shows), cut out
along the OSM outline, in metres, standing at (0, 0, 0). Step 1 of mapgen_auto.py; can also be run by hand:

    python data\nrw_building.py way/255378538                      the Paderborn Dom (OSM way id)
    python data\nrw_building.py --at 51.7189 8.7553                the building at this point
    python data\nrw_building.py --find "Dom"                       only lists the buildings in Paderborn with that in
                                                              their name, with their ids (--box S W N E elsewhere)
        -> buildings\<name>\work\guide\<name>_guide.glb       the cut-out (only this building, real size)
           buildings\<name>\work\guide\<name>_guide.json      where it stands (read by trellis_lod2.py)
           buildings\<name>\work\building.json                OSM tags, outline, height, front side, camera angles
           buildings\index.json                               OSM id -> name

Name: <way|relation>_<id>_<OSM name, or street + number> (or --as dom).

What is cut out: every triangle of the mesh inside the outline, plus a strip of --margin metres around it (the
mesh's walls stand up to ~2 m off the OSM line). In that strip the ground is taken away again (flat and less than
1 m above the ground next to it), and so is whatever lies inside a neighbouring building's outline (more than
0.75 m in) and everything that does not hang on the building (tree tops, cars). Where a neighbour touches the
building the mesh has no wall, so the cut-out is open on that side.
Walls shared with a neighbour (row houses: the OSM outlines touch, see rowgeom.py): the cut-out is cut exactly
on that line (roof and facades of the row run on in the mesh), building.json lists them as "shared_walls", and
the cameras that would look at such a side are turned towards the front / back (20 deg off it) instead.
render_views.py closes that side with a plain wall in the pictures; row_join.py cuts the TRELLIS model there.
Courtyards (inner rings of the outline) stay open.

Frame of the GLB: X east, Y up, -Z north (Blender after import: X east, Y north, Z up), metres. (0, 0) is the
middle of the outline, Y = 0 the lowest ground at the building's walls. The json gives that point in UTM 32
(EPSG:25832), lat/lon and its height (DHHN2016), so a model in this frame needs no turn and no scale to be placed.

Needs numpy and nrw_mesh.py (looked for next to this script, then in ..\3DMap; or --nrw-script). OSM comes from
openstreetmap.org's API (Overpass if that does not answer; --find and --at always use Overpass, which can be busy)
and is kept in work\osm.json, so a second run needs no OSM server.
Data: OpenStreetMap contributors (ODbL); Geobasis NRW 3D-Mesh (Datenlizenz Deutschland - Zero - 2.0).
"""
import argparse
import gzip
import importlib.util
import json
import math
import os
import re
import ssl
import sys
import time
import unicodedata
import urllib.parse
import urllib.request

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the Automation folder (this script is in data)
sys.path[:0] = [p for p in (os.path.normpath(os.path.join(HERE, d)) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]
import rowgeom                                                        # noqa: E402  (next to this script)
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter"]
UA = "mapgen-automation/1.0 (one building per request; Uni Paderborn research)"
PADERBORN = (51.6542346, 8.6362871, 51.8008385, 8.9005872)          # south, west, north, east
DRIVABLE = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
            "living_street", "service", "motorway_link", "trunk_link", "primary_link", "secondary_link",
            "tertiary_link"}
NO_STREET = {"steps", "corridor", "elevator", "platform", "construction", "proposed"}
ROW_VIEW_DEG = 20.0             # a camera that would look at a shared wall is turned to this far off the facade
WALL_BIN = 1.0                  # m: height profiles along a shared wall
RISES = 1.0                     # m: a building "rises above" its neighbour where its top is this much higher
ADDR_STREET_M = 35.0            # m: the street of the address counts for the front side if it runs this close
CHURCHES = {"church", "cathedral", "chapel", "mosque", "synagogue", "temple", "shrine"}


def at_ground(tags):
    """OSM says nothing stands up there: building:levels=0 (an underground garage's roof, a yard over it),
    location=underground, layer < 0 - not a wall for its neighbours, not generated"""
    try:
        lv = float(tags.get("building:levels", "x"))
    except ValueError:
        lv = None
    try:
        layer = float(tags.get("layer", "0"))
    except ValueError:
        layer = 0.0
    try:
        h = float(str(tags.get("height", "0")).split()[0])
    except ValueError:
        h = 0.0
    return bool((lv == 0 and h < 2 and tags.get("roof:levels") in (None, "0"))
                or tags.get("location") in ("underground", "underwater") or layer < 0)


def wall_side(cx, cy, w):
    """(distance from the wall, + = into the neighbour; along it from a; along within the wall +-0.5 m)"""
    a, e, n, L = rowgeom.frame(w)
    dx, dy = cx - a[0], cy - a[1]
    s, t = dx * n[0] + dy * n[1], dx * e[0] + dy * e[1]
    return s, t, (t > -0.5) & (t < L + 0.5)


def facing(nrm, w):
    """per triangle: upright (|nz| < 0.5) and how much it faces the neighbour (+1) or away from it (-1)"""
    _, _, n, _ = rowgeom.frame(w)
    ln = np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)
    hz = np.linalg.norm(nrm[:, :2], axis=1)
    return np.abs(nrm[:, 2]) / ln < 0.5, (nrm[:, 0] * n[0] + nrm[:, 1] * n[1]) / np.maximum(hz, 1e-12)


def outward_at(px, py, outer, inner):
    """outward direction (x, y) of the outline edge nearest to each point"""
    best = np.full(len(px), np.inf)
    ox, oy = np.zeros(len(px)), np.zeros(len(px))
    for r in outer + inner:
        for (ax, ay), (bx, by) in zip(r[:-1], r[1:]):
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 < 1e-9:
                continue
            t = np.clip(((px - ax) * dx + (py - ay) * dy) / l2, 0, 1)
            d = np.hypot(px - (ax + t * dx), py - (ay + t * dy))
            l = math.sqrt(l2)
            nx, ny = dy / l, -dx / l
            mx, my = (ax + bx) / 2 + 0.4 * nx, (ay + by) / 2 + 0.4 * ny
            if inside_outline(np.array([mx]), np.array([my]), outer, inner)[0]:
                nx, ny = -nx, -ny
            k = d < best
            best[k], ox[k], oy[k] = d[k], nx, ny
    return ox, oy


def local_top(cx, cy, cz, roof, cell=2.0, reach=2):
    """per point: the highest roof (roof = this building's up-facing triangles) within reach cells around it"""
    out = np.full(len(cx), -np.inf)
    if not roof.any():
        return out
    x0, y0 = cx.min(), cy.min()
    ix, iy = ((cx - x0) / cell).astype(int), ((cy - y0) / cell).astype(int)
    g = np.full((ix.max() + 1 + 2 * reach, iy.max() + 1 + 2 * reach), -np.inf)
    np.maximum.at(g, (ix[roof] + reach, iy[roof] + reach), cz[roof])
    m = g.copy()
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            m = np.maximum(m, np.roll(np.roll(g, dx, 0), dy, 1))
    return m[ix + reach, iy + reach]


def top_profile(t, z, L):
    """highest z in each WALL_BIN along the wall (None where nothing stands)"""
    k = max(1, int(math.ceil(L / WALL_BIN)))
    out = np.full(k, -np.inf)
    if len(t):
        i = np.clip((t / WALL_BIN).astype(int), 0, k - 1)
        np.maximum.at(out, i, z)
    return out
AZ_RE = re.compile(r"az(?:im)?_?(-?\d+(?:\.\d+)?)", re.I)           # how the TRELLIS.2 scripts read an angle


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- names

def slug(text, limit=24):
    """file-name-safe short form of an OSM name: ASCII, words joined by '-', cut at a word"""
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("Ä", "Ae"), ("Ö", "Oe"), ("Ü", "Ue"), ("ß", "ss")):
        text = text.replace(a, b)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    out = ""
    for w in re.findall(r"[A-Za-z0-9]+", text):
        if out and len(out) + 1 + len(w) > limit:
            break
        out = f"{out}-{w}" if out else w[:limit]
    while "-" in out and len(out.rsplit("-", 1)[1]) <= 2:            # no dangling "St", "of", ...
        out = out.rsplit("-", 1)[0]
    return out


def safe_name(name):
    """a name the Qwen / TRELLIS scripts cannot misread as an angle (they look for az<number>)"""
    name = re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_-")
    while AZ_RE.search(name):
        name = AZ_RE.sub(lambda m: m.group(0)[:2] + "x", name, count=1)
    return name or "building"


def default_name(kind, osm_id, tags):
    label = tags.get("name") or " ".join(v for v in (tags.get("addr:street"), tags.get("addr:housenumber")) if v)
    if not label and tags.get("building") not in (None, "yes"):
        label = tags["building"]
    s = slug(label or "")
    return safe_name(f"{kind}_{osm_id}" + (f"_{s}" if s else ""))


# ----------------------------------------------------------------------------- OSM (Overpass)

def _ctx():
    return ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE") or None)


def http_json(url, data=None, timeout=90):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, context=_ctx(), timeout=timeout) as r:
        raw = r.read()
    return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)


def overpass(query, must=True):
    data = urllib.parse.urlencode({"data": query}).encode()
    err = ""
    for url in OVERPASS:
        try:
            d = http_json(url, data, timeout=60 if must else 30)
            if "elements" in d:
                return d
            err = f"{url}: no elements in the answer"
        except Exception as ex:                                       # next server
            err = f"{url}: {ex}"
        time.sleep(1)
    if must:
        sys.exit(f"OSM: no Overpass server answered ({err}). Try again in a minute.")
    log(f"  Overpass did not answer ({err})")
    return None


def osm_api(kind, osm_id):
    """the building, its entrances, the streets and buildings around it, from openstreetmap.org's own API"""
    api = "https://api.openstreetmap.org/api/0.6"
    try:
        full = http_json(f"{api}/{kind}/{osm_id}/full.json", timeout=60)["elements"]
    except Exception as ex:
        if "404" in str(ex) or "410" in str(ex):
            sys.exit(f"OSM: {kind}/{osm_id} does not exist (any more)")
        log(f"  openstreetmap.org did not answer ({ex})")
        return None
    nodes = {e["id"]: e for e in full if e["type"] == "node"}
    ways = {e["id"]: e for e in full if e["type"] == "way"}
    geom = lambda w: [{"lat": nodes[i]["lat"], "lon": nodes[i]["lon"]} for i in w["nodes"] if i in nodes]
    out = []
    if kind == "way":
        b = ways[osm_id]
        out.append({"type": "way", "id": osm_id, "tags": b.get("tags", {}), "geometry": geom(b)})
        mine = [b]
    else:
        rel = next(e for e in full if e["type"] == "relation" and e["id"] == osm_id)
        mine = [ways[m["ref"]] for m in rel["members"] if m["type"] == "way" and m["ref"] in ways]
        out.append({"type": "relation", "id": osm_id, "tags": rel.get("tags", {}),
                    "members": [dict(m, geometry=geom(ways[m["ref"]])) for m in rel["members"]
                                if m["type"] == "way" and m["ref"] in ways]})
    for w in mine:
        for i in w["nodes"]:
            t = nodes.get(i, {}).get("tags", {})
            if "entrance" in t or "door" in t:
                out.append({"type": "node", "id": i, "lat": nodes[i]["lat"], "lon": nodes[i]["lon"], "tags": t})
    pts = [(nodes[i]["lat"], nodes[i]["lon"]) for w in mine for i in w["nodes"] if i in nodes]
    lat = sum(p[0] for p in pts) / len(pts)
    dla, dlo = 60 / 111320.0, 60 / (111320.0 * math.cos(math.radians(lat)))
    box = (min(p[1] for p in pts) - dlo, min(p[0] for p in pts) - dla,
           max(p[1] for p in pts) + dlo, max(p[0] for p in pts) + dla)
    try:
        around = http_json(f"{api}/map.json?bbox=" + ",".join(f"{v:.7f}" for v in box))["elements"]
    except Exception as ex:
        log(f"  streets around the building could not be read ({ex}): front side from the entrances only")
        around = []
    n2 = {e["id"]: e for e in around if e["type"] == "node"}
    for e in around:
        t = e.get("tags", {})
        if e["type"] == "way" and ("highway" in t or ("building" in t and e["id"] != osm_id)):
            out.append({"type": "way", "id": e["id"], "tags": t,
                        "geometry": [{"lat": n2[i]["lat"], "lon": n2[i]["lon"]} for i in e["nodes"] if i in n2]})
        elif e["type"] == "way" and "building:part" in t:
            g = [n2[i] for i in e["nodes"] if i in n2]
            if g:
                out.append({"type": "way", "id": e["id"], "tags": t,
                            "center": {"lat": sum(q["lat"] for q in g) / len(g), "lon": sum(q["lon"] for q in g) / len(g)}})
    return {"elements": out, "from": "api.openstreetmap.org"}


def parse_target(s):
    m = re.match(r"\s*(?:https?://\S*?/)?(way|relation|w|r)[/ _]?(\d+)", s, re.I)
    return ("way" if m.group(1)[0].lower() == "w" else "relation", int(m.group(2))) if m else None


def building_query(kind, osm_id):
    members = "way(r.b)->.m;node(w.m)" if kind == "relation" else "node(w.b)"
    return (f"[out:json][timeout:60];{kind}({osm_id})->.b;.b out tags geom;"
            f'{members}[~"^(entrance|door)$"~"."];out;'
            "way(around.b:60)[highway];out tags geom;"
            'nwr(around.b:1)["building:part"];out tags center;'
            "nwr(around.b:8)[building];out tags geom;")


def find_at(lat, lon):
    d = overpass(f"[out:json][timeout:60];is_in({lat},{lon})->.a;"
                 f'(way(pivot.a)[building];relation(pivot.a)[building];way(around:3,{lat},{lon})[building];);'
                 "out ids tags;")
    els = [e for e in d["elements"] if e["type"] in ("way", "relation")]
    if not els:
        sys.exit(f"OSM: no building at {lat}, {lon}")
    return els[0]["type"], els[0]["id"]


def find_name(text, box):
    q = re.sub(r'(["\\])', r"\\\1", text)
    d = overpass(f'[out:json][timeout:60];nwr[building][name~"{q}",i]({box[0]},{box[1]},{box[2]},{box[3]});'
                 "out ids tags center;")
    els = [e for e in d["elements"] if e["type"] in ("way", "relation")]
    if not els:
        sys.exit(f'OSM: no building with "{text}" in its name in the search area')
    log(f'{len(els)} building(s) with "{text}" in the name:')
    for e in els[:60]:
        t = e.get("tags", {})
        log(f"  {e['type']}/{e['id']:<12} {t.get('name')}  ({t.get('building')}"
            + (f", {t.get('addr:street', '')} {t.get('addr:housenumber', '')}".rstrip() if t.get("addr:street") else "") + ")")
    sys.exit(0)


def stitch(parts):
    """open ways of a multipolygon -> closed rings"""
    rings, parts = [], [list(p) for p in parts if len(p) >= 2]
    while parts:
        r = parts.pop(0)
        while r[0] != r[-1]:
            for i, p in enumerate(parts):
                if p[0] == r[-1]:
                    r += p[1:]
                elif p[-1] == r[-1]:
                    r += p[-2::-1]
                elif p[-1] == r[0]:
                    r = p[:-1] + r
                elif p[0] == r[0]:
                    r = p[:0:-1] + r
                else:
                    continue
                parts.pop(i)
                break
            else:
                break
        if len(r) >= 4 and r[0] == r[-1]:
            rings.append(r)
    return rings


def rings_of(el):
    """-> (outer rings, inner rings), each a closed list of (lat, lon)"""
    if el["type"] == "way":
        g = [(p["lat"], p["lon"]) for p in el.get("geometry", [])]
        if len(g) >= 3 and g[0] != g[-1]:
            g.append(g[0])
        return ([g] if len(g) >= 4 else []), []
    outer, inner = [], []
    for m in el.get("members", []):
        if m.get("type") == "way" and m.get("geometry"):
            if m.get("role") in ("outer", "outline", "", None):         # not "part" (type=building relations)
                outer.append([(p["lat"], p["lon"]) for p in m["geometry"]])
            elif m.get("role") == "inner":
                inner.append([(p["lat"], p["lon"]) for p in m["geometry"]])
    return stitch(outer), stitch(inner)


def number(v):
    m = re.match(r"\s*(-?\d+(?:[.,]\d+)?)", str(v or ""))
    return float(m.group(1).replace(",", ".")) if m else None


# ----------------------------------------------------------------------------- geometry (numpy, metres)

def in_ring(px, py, ring):
    inside = np.zeros(len(px), bool)
    for (x0, y0), (x1, y1) in zip(ring[:-1], ring[1:]):
        if y0 != y1:
            inside ^= ((y0 > py) != (y1 > py)) & (px < (x1 - x0) * (py - y0) / (y1 - y0) + x0)
    return inside


def dist_ring(px, py, ring):
    d = np.full(len(px), np.inf)
    for (ax, ay), (bx, by) in zip(ring[:-1], ring[1:]):
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / l2, 0, 1) if l2 > 0 else 0.0
        d = np.minimum(d, np.hypot(px - (ax + t * dx), py - (ay + t * dy)))
    return d


def inside_outline(px, py, outer, inner):
    ins = np.zeros(len(px), bool)
    for r in outer:
        ins |= in_ring(px, py, r)
    for r in inner:
        ins &= ~in_ring(px, py, r)
    return ins


def dist_outline(px, py, rings):
    d = np.full(len(px), np.inf)
    for r in rings:
        d = np.minimum(d, dist_ring(px, py, r))
    return d


def hull(pts):
    pts = sorted(set(map(tuple, np.round(pts, 3))))
    if len(pts) < 3:
        return np.array(pts)

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h[:-1]
    return np.array(half(pts) + half(pts[::-1]))


def min_rect(pts):
    """smallest rectangle around the outline -> (compass bearing of its long side 0-180, long, short)"""
    h, best = hull(pts), None
    for i in range(len(h)):
        e = h[(i + 1) % len(h)] - h[i]
        ln = float(np.hypot(*e))
        if ln < 1e-6:
            continue
        u = e / ln
        v = np.array([-u[1], u[0]])
        a, b = h @ u, h @ v
        w, d = float(a.max() - a.min()), float(b.max() - b.min())
        if best is None or w * d < best[0]:
            best = (w * d, u if w >= d else v, max(w, d), min(w, d))
    if best is None:
        return 0.0, 0.0, 0.0
    return math.degrees(math.atan2(best[1][0], best[1][1])) % 180, best[2], best[3]


def bearing_of(v):
    return math.degrees(math.atan2(v[0], v[1])) % 360                 # x east, y north -> compass


def facade_normal(q, outer, inner):
    """outward direction of the outline edge nearest to point q (x east, y north)"""
    best = None
    for r in outer + inner:
        for a, b in zip(r[:-1], r[1:]):
            a, b = np.asarray(a), np.asarray(b)
            e = b - a
            l2 = float(e @ e)
            if l2 < 1e-9:
                continue
            t = min(1.0, max(0.0, float((np.asarray(q) - a) @ e) / l2))
            d = float(np.hypot(*(np.asarray(q) - (a + t * e))))
            if best is None or d < best[0]:
                best = (d, a, b)
    if best is None:
        return None
    _, a, b = best
    e = (b - a) / np.hypot(*(b - a))
    n, mid = np.array([e[1], -e[0]]), (a + b) / 2
    p = mid + 0.4 * n
    if inside_outline(np.array([p[0]]), np.array([p[1]]), outer, inner)[0]:
        n = -n
    return n


def same_street(a, b):
    """'Riemekestraße' == 'Riemekestrasse' == 'riemeke str.'"""
    f = lambda s: re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", (s or "").lower().replace("ß", "ss"))
                         .replace("strasse", "str").replace("str.", "str"))
    return bool(a and b) and f(a) == f(b)


def street_facade(q, outer, inner, shared=()):
    """outward direction of the open facade (not a wall shared with a neighbour, >= 2 m long) that faces point q
    (a point of the street): the nearest one whose normal points at q within 60 deg; None if no facade faces it
    (a row of houses standing end-on to the street of its address)"""
    q = np.asarray(q, float)
    best = None
    for r in outer:
        for a, b in zip(r[:-1], r[1:]):
            a, b = np.asarray(a, float), np.asarray(b, float)
            e = b - a
            L = float(np.hypot(*e))
            if L < 2.0:
                continue
            mid = (a + b) / 2
            if any(rowgeom_on_wall(mid, e / L, w) for w in shared):
                continue
            n = np.array([e[1], -e[0]]) / L
            if inside_outline(np.array([mid[0] + 0.4 * n[0]]), np.array([mid[1] + 0.4 * n[1]]), outer, inner)[0]:
                n = -n
            t = min(1.0, max(0.0, float((q - a) @ e) / (L * L)))
            v = q - (a + t * e)
            d = float(np.hypot(*v))
            if d < 1e-6 or float(n @ v) / d < 0.5:
                continue
            if best is None or d < best[0]:
                best = (d, n)
    return None if best is None else best[1]


def rowgeom_on_wall(mid, u, w):
    """is the outline edge through mid (direction u) the wall w shared with a neighbour?"""
    a, b = np.asarray(w["a"], float), np.asarray(w["b"], float)
    e = b - a
    L = float(np.hypot(*e))
    if L < 1e-6 or abs(float(u @ (e / L))) < 0.9:
        return False
    t = min(1.0, max(0.0, float((mid - a) @ e) / (L * L)))
    return float(np.hypot(*(mid - (a + t * e)))) < 0.5


def find_front(outer, inner, entrances, roads, street=None, shared=(), church=False):
    """-> (compass bearing the front faces, how it was found) or (None, reason)
    Order: the main entrance (churches, public buildings); the street of the address (addr:street) if it runs
    within ADDR_STREET_M of the outline - the facade a driver sees, with the most windows (Riemekestr. 5: its
    door is on the side, its four rows of windows face the street); another entrance; the nearest street."""
    def nearest_road_point(kinds_ok, name=None):
        pts = []
        for kind, line, *nm_ in roads:
            if not kinds_ok(kind) or (name and not same_street(name, nm_[0] if nm_ else None)):
                continue
            line = np.asarray(line)
            for a, b in zip(line[:-1], line[1:]):
                n = max(1, int(np.hypot(*(b - a)) / 1.0))
                pts.append(a + (b - a) * np.linspace(0, 1, n + 1)[:, None])
        if not pts:
            return None
        pts = np.concatenate(pts)
        out = ~inside_outline(pts[:, 0], pts[:, 1], outer, inner)
        pts = pts[out] if out.any() else pts
        d = dist_outline(pts[:, 0], pts[:, 1], outer + inner)
        return pts[int(np.argmin(d))], float(d.min())

    road = nearest_road_point(lambda k: k in DRIVABLE)
    how = "nearest street"
    if road is None:
        road = nearest_road_point(lambda k: k not in NO_STREET)
        how = "nearest path"
    main = [e for e in entrances if e[0] == "main"]
    if main:
        n = facade_normal(main[0][1], outer, inner)
        if n is not None:
            return bearing_of(n), "entrance (main)"
    if street and not church:                                         # (a church's front is its portal)
        own = nearest_road_point(lambda k: k not in NO_STREET, street)
        if own is not None and own[1] <= ADDR_STREET_M:
            n = street_facade(own[0], outer, inner, shared)
            if n is not None:
                return bearing_of(n), f"street of the address ({street}, {own[1]:.0f} m away)"
    ent = [e for e in entrances if e[0] not in ("service", "emergency", "garage", "exit")]
    if ent:
        if len(ent) > 1 and road is not None and ent[0][0] != "main":
            ent.sort(key=lambda e: float(np.hypot(*(np.asarray(e[1]) - road[0]))))
        n = facade_normal(ent[0][1], outer, inner)
        if n is not None:
            return bearing_of(n), f"entrance ({ent[0][0]})" + ("" if len(ent) == 1 or ent[0][0] == "main"
                                                              else ", the one nearest to a street")
    if road is not None:
        n = facade_normal(road[0], outer, inner)
        if n is not None:
            return bearing_of(n), f"{how} ({road[1]:.0f} m away)"
    return None, "no entrance and no street found in OSM"


def neighbour_wall_share(outer, neighbours, bearing, tol=1.0):
    """share of the walls a camera at this compass bearing looks at that are no walls at all, because another
    building stands against them (the mesh is open there)"""
    if not neighbours:
        return 0.0
    cam = np.array([math.sin(math.radians(bearing)), math.cos(math.radians(bearing))])
    total = touch = 0.0
    for r in outer:
        ccw = float(np.sum(r[:-1, 0] * r[1:, 1] - r[1:, 0] * r[:-1, 1])) > 0
        for p, q in zip(r[:-1], r[1:]):
            e = q - p
            ln = float(np.hypot(*e))
            if ln < 1e-6:
                continue
            n = np.array([e[1], -e[0]]) / ln * (1 if ccw else -1)        # outward
            w = float(n @ cam)
            if w <= 0.1:
                continue
            k = max(1, int(ln))
            pts = p + e * ((np.arange(k) + 0.5) / k)[:, None] + n * 0.3
            hit = dist_outline(pts[:, 0], pts[:, 1], neighbours) < tol
            for nb in neighbours:
                hit |= in_ring(pts[:, 0], pts[:, 1], nb)
            total += ln * w
            touch += ln * w * float(hit.mean())
    return touch / total if total else 0.0


def components(vid):
    """triangles (T, 3) of vertex ids -> a label per triangle, same label = connected"""
    lab = np.arange(int(vid.max()) + 1)
    while True:
        m = lab[vid].min(1)
        new = lab.copy()
        for k in range(3):
            np.minimum.at(new, vid[:, k], m)
        new = new[new]
        if np.array_equal(new, lab):
            break
        lab = new
    return lab[vid[:, 0]]


def local_ground(cx, cy, cz, flat_ground, qx, qy, cell=4.0):
    """ground height near each query point: per 4 m cell the 20th percentile of the flat ground triangles'
    heights, looked up in the cell and its 8 neighbours (lowest); NaN where there is none"""
    gx, gy = np.floor(cx[flat_ground] / cell).astype(int), np.floor(cy[flat_ground] / cell).astype(int)
    gz = cz[flat_ground]
    cells = {}
    order = np.lexsort((gy, gx))
    gx, gy, gz = gx[order], gy[order], gz[order]
    cut = np.flatnonzero(np.diff(gx) | np.diff(gy)) + 1
    for s, e in zip(np.r_[0, cut], np.r_[cut, len(gx)]):
        cells[(int(gx[s]), int(gy[s]))] = float(np.percentile(gz[s:e], 20))
    out = np.full(len(qx), np.nan)
    ix, iy = np.floor(qx / cell).astype(int), np.floor(qy / cell).astype(int)
    for i in range(len(qx)):
        near = [cells[(ix[i] + a, iy[i] + b)] for a in (-1, 0, 1) for b in (-1, 0, 1) if (ix[i] + a, iy[i] + b) in cells]
        if near:
            out[i] = min(near)
    return out


# ----------------------------------------------------------------------------- main

def load_nrw(path):
    cands = [path] if path else [os.path.join(HERE, "nrw_mesh.py"),
                                 os.path.join(os.path.dirname(HERE), "3DMap", "nrw_mesh.py")]
    for c in cands:
        if c and os.path.isfile(c):
            spec = importlib.util.spec_from_file_location("nrw_mesh", c)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, c
    sys.exit("nrw_mesh.py not found (looked in: " + ", ".join(cands) + ") - give it with --nrw-script")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]      # also runs in Blender
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", nargs="?", help="way/<id>, relation/<id> or an openstreetmap.org link")
    ap.add_argument("--at", type=float, nargs=2, metavar=("LAT", "LON"), help="the building at this point")
    ap.add_argument("--find", help="search buildings by name (in Paderborn, or --box)")
    ap.add_argument("--box", type=float, nargs=4, metavar=("S", "W", "N", "E"), default=PADERBORN)
    ap.add_argument("--as", dest="alias", help="name for the files instead of <way>_<id>_<OSM name>")
    ap.add_argument("--root", default=os.path.join(HERE, "buildings"), help="folder of all buildings")
    ap.add_argument("--osm", choices=["auto", "overpass", "api"], default="auto",
                    help="where OSM comes from: openstreetmap.org's own API, Overpass, or auto = the API, then Overpass")
    ap.add_argument("--margin", type=float, default=2.5, help="strip around the OSM outline that is kept, metres")
    ap.add_argument("--cache", help="folder for downloaded mesh pieces (default <root>\\_nrw_cache)")
    ap.add_argument("--nrw-script", help="path of nrw_mesh.py")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    global np
    try:
        import numpy as np
    except ImportError:
        sys.exit("numpy is missing in this Python:  python -m pip install numpy")
    nm, nm_path = load_nrw(a.nrw_script)

    # ---- which building
    if a.target:
        tgt = parse_target(a.target)
        if not tgt:
            sys.exit(f"'{a.target}': give way/<id> or relation/<id> (or --at LAT LON, --find NAME)")
    elif a.at:
        tgt = find_at(*a.at)
    elif a.find:
        find_name(a.find, a.box)
    else:
        ap.error("give way/<id>, --at LAT LON or --find NAME")
    kind, osm_id = tgt
    key = f"{kind}/{osm_id}"
    os.makedirs(a.root, exist_ok=True)
    index_file = os.path.join(a.root, "index.json")
    index = json.load(open(index_file, encoding="utf-8")) if os.path.exists(index_file) else {}

    # ---- OSM (kept per building, so a rerun needs no server)
    name = safe_name(a.alias) if a.alias else index.get(key)
    osm = None
    if name and os.path.exists(os.path.join(a.root, name, "work", "osm.json")):
        osm = json.load(open(os.path.join(a.root, name, "work", "osm.json"), encoding="utf-8"))
        if osm.get("key") != key:
            sys.exit(f"the name '{name}' is already used by {osm.get('key')} - pick another --as")
    if osm is None:
        log(f"OSM: asking for {key} ...")
        got = osm_api(kind, osm_id) if a.osm != "overpass" else None
        if got is None and a.osm != "api":
            got = overpass(building_query(kind, osm_id), must=False)
        if got is None:
            sys.exit("OSM: no server answered - try again in a minute (nothing was changed)")
        osm = dict(got, key=key)
    el = next((e for e in osm["elements"] if e["type"] == kind and e["id"] == osm_id), None)
    if el is None:
        sys.exit(f"OSM: {key} does not exist")
    tags = el.get("tags", {})
    if "building" not in tags and "building:part" not in tags:
        log(f"  note: {key} has no building tag ({', '.join(list(tags)[:6])})")
    name = name or default_name(kind, osm_id, tags)
    work = os.path.join(a.root, name, "work")
    gdir = os.path.join(work, "guide")
    os.makedirs(gdir, exist_ok=True)
    with open(os.path.join(work, "osm.json"), "w", encoding="utf-8") as fh:
        json.dump(osm, fh)
    index[key] = name
    with open(index_file, "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=1, sort_keys=True)
    log(f"{key}: {tags.get('name') or tags.get('building', 'building')}  ->  {name}")

    glb = os.path.join(gdir, f"{name}_guide.glb")
    info_file = os.path.join(work, "building.json")
    if os.path.exists(glb) and os.path.exists(info_file) and not a.overwrite:
        log(f"  cut-out already there ({glb}), skipped (--overwrite to redo)")
        return

    # ---- outline in metres around its own middle
    outer_ll, inner_ll = rings_of(el)
    if not outer_ll:
        sys.exit(f"OSM: {key} has no closed outline")
    utm = lambda ring: np.array([nm.to_utm32(la, lo) for la, lo in ring])
    outer_u, inner_u = [utm(r) for r in outer_ll], [utm(r) for r in inner_ll]
    allp = np.concatenate(outer_u)
    E0, N0 = [round(float(v), 2) for v in (allp.min(0) + allp.max(0)) / 2]
    org = np.array([E0, N0])
    outer, inner = [r - org for r in outer_u], [r - org for r in inner_u]
    axis, long_side, short_side = min_rect(np.concatenate(outer))
    neighbours, nb_keyed = [], []                                     # outlines of the buildings next to it
    outer_lo, outer_hi = np.concatenate(outer).min(0) - 20, np.concatenate(outer).max(0) + 20
    near_me = lambda r: (r[:, 0].max() > outer_lo[0] and r[:, 0].min() < outer_hi[0]
                         and r[:, 1].max() > outer_lo[1] and r[:, 1].min() < outer_hi[1])
    for e in osm["elements"]:
        if "building" in e.get("tags", {}) and not (e["type"] == kind and e["id"] == osm_id) and e["type"] != "node":
            for r in rings_of(e)[0]:
                r = utm(r) - org
                if near_me(r):
                    neighbours.append(r)
                    if not at_ground(e.get("tags", {})):              # (a yard over a garage is no wall)
                        nb_keyed.append((f"{e['type']}/{e['id']}", r))
    shared = rowgeom.shared_walls(outer, nb_keyed)                    # walls standing against a neighbour
    ring_w = 12.0
    pad = a.margin + ring_w
    lo, hi = allp.min(0) - pad, allp.max(0) + pad

    # ---- mesh pieces (finest level)
    cache = a.cache or os.path.join(a.root, "_nrw_cache")
    os.makedirs(cache, exist_ok=True)
    log(f"NRW mesh: looking up the pieces for {hi[0] - lo[0]:.0f} x {hi[1] - lo[1]:.0f} m ...")
    picked = nm.select(nm.Tree(a.workers), (lo[0], lo[1], hi[0], hi[1]), 0.0)
    if not picked:
        sys.exit("NRW mesh: nothing there - is the building in Nordrhein-Westfalen?")
    import concurrent.futures as cf
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda n: nm.download_piece(cache, n), picked))
    log(f"  {len(picked)} pieces ({time.time() - t0:.0f} s)")

    # ---- sort every triangle: inside the outline / strip next to it / ring further out (for the ground)
    pieces, n_neigh, n_nbwall = [], 0, 0
    prof = [dict(nb_t=[], nb_z=[], own_t=[], own_z=[]) for _ in shared]
    for n in picked:
        p, uv, jpg = nm.read_piece(cache, n)
        tri = p.reshape(-1, 3, 3)
        c = tri.mean(1)
        ok = (c[:, 0] > lo[0]) & (c[:, 0] < hi[0]) & (c[:, 1] > lo[1]) & (c[:, 1] < hi[1])
        if not ok.any():
            continue
        tri, uvt, c = tri[ok], uv.reshape(-1, 3, 2)[ok], c[ok]
        cx, cy = c[:, 0] - E0, c[:, 1] - N0
        ins = inside_outline(cx, cy, outer, inner)
        d = dist_outline(cx, cy, outer + inner)
        zone = np.where(ins, 0, np.where(d <= a.margin, 1, np.where(d <= pad, 2, 3)))
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        mine = np.zeros(len(tri), bool)                               # this building's wall above a lower neighbour
        zmax = tri[:, :, 2].max(1)
        for w, pr in zip(shared, prof):
            sd, al, on = wall_side(cx, cy, w)
            up, f = facing(nrm, w)
            near = on & (np.abs(sd) < a.margin)
            mine |= near & up & (f > 0.5)
            theirs = near & up & (f < -0.5) & (zone < 3)              # the neighbour's wall above this building
            n_nbwall += int(theirs.sum())
            zone[theirs] = 3
            q = on & (sd > 0.5) & (sd < 2.0) & ~(up & (f > 0.5))      # the neighbour's top along the wall (not
                                                                      # this building's wall standing over it)
            pr["nb_t"].append(al[q]); pr["nb_z"].append(zmax[q])
        for r in neighbours:                                          # what stands on a neighbour's ground is not ours
            cand = np.flatnonzero(((zone == 1) | (zone == 2)) & ~mine)
            if len(cand):
                hit = cand[in_ring(cx[cand], cy[cand], r) & ((zone[cand] == 2) | (d[cand] > 0.75))]
                n_neigh += int((zone[hit] == 1).sum())
                zone[hit] = 3
        zone[mine & (zone == 2)] = 1
        area = np.linalg.norm(nrm, axis=1)
        nz = np.abs(nrm[:, 2]) / np.maximum(area, 1e-12)
        keep = zone < 3
        un = nrm / np.maximum(area, 1e-12)[:, None]
        pieces.append(dict(n=n, tri=tri[keep], uv=uvt[keep], cx=cx[keep], cy=cy[keep], cz=c[keep, 2],
                           zone=zone[keep], nz=nz[keep], d=d[keep], un=un[keep], jpg=jpg))
    cat = lambda k: np.concatenate([p[k] for p in pieces]) if pieces else np.zeros(0)
    zone, nz, cz, cx, cy, d, un = (cat(k) for k in ("zone", "nz", "cz", "cx", "cy", "d", "un"))
    # what stands in the strip around the outline higher than this building's roof next to it, and a wall next to
    # the outline that faces INTO this building above its roof, is a neighbour's (a taller building behind or beside
    # it); this building's own walls face out and end at its roof. Roof = up-facing inside the outline, 1 m in
    # (a taller neighbour's eaves can reach over the line)
    up_in = (zone == 0) & (un[:, 2] > 0.5)
    roof_here = local_top(cx, cy, cz, up_in & (d > 1.0) if (up_in & (d > 1.0)).sum() >= 10 else up_in)
    near_ol = (zone <= 1) & (d <= a.margin) & (np.abs(un[:, 2]) < 0.5)
    ox, oy = outward_at(cx[near_ol], cy[near_ol], outer, inner)
    hz = np.maximum(np.linalg.norm(un[near_ol, :2], axis=1), 1e-12)
    inward = (un[near_ol, 0] * ox + un[near_ol, 1] * oy) / hz < -0.5
    foreign = np.zeros(len(zone), bool)
    foreign[np.flatnonzero(near_ol)[inward & (cz[near_ol] > roof_here[near_ol] + 1.0)]] = True
    foreign |= (zone == 1) & (cz > roof_here + 1.0)
    foreign |= (zone == 0) & (d < 1.0) & (np.abs(un[:, 2]) < 0.5) & (cz > roof_here + 3.0)   # (chimneys stay)
    cand = np.flatnonzero(foreign)                                    # only where a neighbour stands (a detached
    if len(cand):                                                     # building keeps all of its own)
        nb_d = dist_outline(cx[cand], cy[cand], neighbours) if neighbours else np.full(len(cand), np.inf)
        foreign[cand[nb_d > a.margin + 2.5]] = False
    n_nbwall += int(foreign.sum())
    zone[foreign] = 3
    if not (zone == 0).any():
        sys.exit("NRW mesh: no triangles inside the outline (mesh and OSM do not overlap here)")

    flat_out = (zone > 0) & (nz > 0.9)                                    # flat triangles outside = ground (mostly)
    near = flat_out & (d <= a.margin + 4.0)
    src = cz[near] if near.sum() >= 20 else cz[flat_out] if flat_out.sum() >= 20 else cz[zone > 0]
    ground = float(np.percentile(src, 5)) if len(src) else float(cz.min())
    ground_hi = float(np.percentile(src, 95)) if len(src) else ground

    band = np.flatnonzero(zone == 1)
    lg = local_ground(cx, cy, cz, flat_out, cx[band], cy[band]) if flat_out.any() else np.full(len(band), np.nan)
    lg = np.where(np.isnan(lg), ground_hi, lg)
    is_ground = np.zeros(len(zone), bool)
    is_ground[band] = (nz[band] > 0.8) & (cz[band] < lg + 1.0)
    keep = (zone <= 1) & ~is_ground

    # everything in the strip that does not hang on the building goes (tree tops, cars)
    tri_all = np.concatenate([p["tri"] for p in pieces])
    _, vid = np.unique(np.round(tri_all[keep].reshape(-1, 3) * 100).astype(np.int64), axis=0, return_inverse=True)
    lab = components(vid.reshape(-1, 3))
    good = np.isin(lab, np.unique(lab[zone[keep] == 0]))
    above = cz[keep] - np.where(np.isfinite(roof_here[keep]), roof_here[keep], -1e9)   # pieces floating above the
    low = np.full(lab.max() + 1, np.inf)                                                  # roof (what was left of a
    np.minimum.at(low, lab, above)                                                        # neighbour's wall): not ours
    good &= low[lab] <= 1.0
    kept = np.flatnonzero(keep)[good]
    final = np.zeros(len(zone), bool)
    final[kept] = True
    log(f"  cut out: {final.sum():,} triangles ({(zone == 0).sum():,} inside the outline, "
        f"{(final & (zone == 1)).sum():,} in the {a.margin:g} m strip; left out there: {is_ground.sum():,} ground, "
        f"{n_neigh:,} on neighbouring buildings, {(~good).sum():,} loose"
        + (f"; {n_nbwall:,} of a neighbour's wall standing above it" if n_nbwall else "") + ")")
    zmax_all = np.concatenate([p["tri"][:, :, 2].max(1) for p in pieces])
    for w, pr in zip(shared, prof):                                   # heights along each shared wall
        sd, al, on = wall_side(cx, cy, w)
        q = final & on & (sd > -2.0) & (sd < a.margin)
        pr["own_t"].append(al[q]); pr["own_z"].append(zmax_all[q])
        L = w["length"]
        nb = top_profile(np.concatenate(pr["nb_t"]), np.concatenate(pr["nb_z"]), L) - ground
        own = top_profile(np.concatenate(pr["own_t"]), np.concatenate(pr["own_z"]), L) - ground
        both = np.isfinite(nb) & np.isfinite(own)
        w["heights"] = {"bin_m": WALL_BIN,
                        "this_top_m": [round(float(v), 2) if np.isfinite(v) else None for v in own],
                        "neighbour_top_m": [round(float(v), 2) if np.isfinite(v) else None for v in nb],
                        "note": "highest point of this building / of the neighbour next to the wall, per bin along it "
                                "from a, metres above this building's Y = 0 (None: nothing there)"}
        w["rises_above"] = round(float((own[both] > nb[both] + RISES).sum() / max(1, len(own))), 2)
        w["neighbour_top_max_m"] = round(float(nb[np.isfinite(nb)].max()), 2) if np.isfinite(nb).any() else None

    # ---- GLB in the building's frame
    parts, off, top, n_cut = [], 0, -1e9, 0
    for p in pieces:
        k = final[off:off + len(p["tri"])]
        off += len(p["tri"])
        if not k.any():
            continue
        tri, uvt = p["tri"][k], p["uv"][k]
        if shared:                                                    # end exactly at the walls shared with a neighbour
            loc = tri - np.array([E0, N0, 0.0])
            n0 = len(loc)
            for w in shared:                                          # (its own wall above the neighbour stays)
                fn = np.cross(loc[:, 1] - loc[:, 0], loc[:, 2] - loc[:, 0])
                up, f = facing(fn, w)
                sd, _, on = wall_side(loc[:, :, 0].mean(1), loc[:, :, 1].mean(1), w)
                stay = on & up & (f > 0.5) & (sd < a.margin)
                cut, (uvc,) = rowgeom.clip_soup(loc[~stay], [uvt[~stay].astype(np.float64)], w, a.margin + 0.5)
                loc = np.concatenate([cut, loc[stay]])
                uvt = np.concatenate([uvc, uvt[stay].astype(np.float64)])
            n_cut += max(0, n0 - len(loc))
            if not len(loc):
                continue
            tri = loc + np.array([E0, N0, 0.0])
        vp, vuv, idx, nrm = nm.weld(tri.reshape(-1, 3), np.asarray(uvt, np.float32).reshape(-1, 2))
        top = max(top, float(vp[:, 2].max()))
        loc = np.stack([vp[:, 0] - E0, vp[:, 2] - ground, -(vp[:, 1] - N0)], 1)
        parts.append((f"n{p['n']['index']}", loc, np.stack([nrm[:, 0], nrm[:, 2], -nrm[:, 1]], 1), vuv, idx, p["jpg"]))
    nm.write_glb(glb, parts, True)
    allv = np.concatenate([q[1] for q in parts])
    size = allv.max(0) - allv.min(0)

    # ---- front side and camera angles
    ll = lambda la, lo_: np.array(nm.to_utm32(la, lo_)) - org
    ents = [((e.get("tags", {}).get("entrance") or "door"), ll(e["lat"], e["lon"])) for e in osm["elements"]
            if e["type"] == "node" and "lat" in e and ("entrance" in e.get("tags", {}) or "door" in e.get("tags", {}))]
    roads = [(e["tags"]["highway"], [ll(q["lat"], q["lon"]) for q in e["geometry"]], e["tags"].get("name"))
             for e in osm["elements"] if e["type"] == "way" and "highway" in e.get("tags", {}) and e.get("geometry")]
    front, front_how = find_front(outer, inner, ents, roads, tags.get("addr:street"), shared,
                                  church=tags.get("building") in CHURCHES or tags.get("amenity") == "place_of_worship")
    def part_of_this(e):
        if "building:part" not in e.get("tags", {}):
            return False
        c = e.get("center")
        if not c:
            return osm.get("from") is None                           # Overpass only sends touching parts
        q = ll(c["lat"], c["lon"])
        return bool(inside_outline(np.array([q[0]]), np.array([q[1]]), outer, inner)[0])
    part_h = [number(e["tags"].get("height")) for e in osm["elements"] if part_of_this(e)]
    part_h = [h for h in part_h if h]
    part_lv = [number(e["tags"].get("building:levels")) for e in osm["elements"] if part_of_this(e)]
    part_lv = [v for v in part_lv if v]
    views = [int(round((axis + 45 + 90 * k) % 360)) for k in range(4)]
    if shared:                                       # a corner camera that sees a shared wall: turned to its facade
        sides = [(bearing_of(w["n"]), w["length"]) for w in shared]
        is_shared = lambda b: sum(L for sb, L in sides if abs((sb - b + 180) % 360 - 180) < 30) > 0.4 * long_side
        turned = []
        for v in views:
            r1, r2 = (v - 45) % 360, (v + 45) % 360
            if is_shared(r1) != is_shared(r2):
                f = r2 if is_shared(r1) else r1
                v = int(round((f + math.copysign(ROW_VIEW_DEG, (v - f + 180) % 360 - 180)) % 360))
            turned.append(v)
        views = turned
    blocked = [round(neighbour_wall_share(outer, neighbours, v), 3) for v in views]

    lat0, lon0 = nm.from_utm32(E0, N0)
    axes = "glTF: +X east, +Y up, -Z north; Blender after import: +X east, +Y north, +Z up; metres"
    place = {"origin_utm32": [E0, N0], "origin_latlon": [round(lat0, 7), round(lon0, 7)],
             "ground_height_dhhn2016": round(ground, 2), "axes": axes, "turn_deg_about_up": 0,
             "place_in_world": "put the model's (0, 0, 0) on origin_utm32 at ground_height_dhhn2016; no turn, no scale"}
    with open(os.path.join(gdir, f"{name}_guide.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(place, name=f"{name}_guide", source="Geobasis NRW 3D-Mesh, cut out along OSM " + key), fh, indent=2)
    info = {
        "name": name,
        "osm": {"type": kind, "id": osm_id, "url": f"https://www.openstreetmap.org/{key}", "tags": tags},
        "place": place,
        "ground": {"lowest_at_walls_m": round(ground, 2), "highest_at_walls_m": round(ground_hi, 2),
                   "note": "heights above sea level (DHHN2016); the model's Y = 0 is the lowest"},
        "mesh": {"height_m": round(top - ground, 2), "top_dhhn2016": round(top, 2),
                 "size_m": {"east_west": round(float(size[0]), 2), "north_south": round(float(size[2]), 2)},
                 "triangles": int(final.sum()), "pieces": len(parts), "margin_m": a.margin,
                 "source": nm.SERVICE, "licence": "Datenlizenz Deutschland - Zero - 2.0"},
        "osm_height_m": number(tags.get("height")), "osm_levels": number(tags.get("building:levels")),
        "osm_part_heights_m": sorted(set(part_h)),
        "osm_part_levels": sorted(set(part_lv)),
        "at_ground": at_ground(tags),
        "outline": {"long_side_m": round(long_side, 2), "short_side_m": round(short_side, 2),
                    "long_side_bearing_deg": round(axis, 1),
                    "outer_m": [np.round(r, 2).tolist() for r in outer],
                    "inner_m": [np.round(r, 2).tolist() for r in inner],
                    "note": "x east, y north, metres from origin_utm32"},
        "front": {"bearing_deg": None if front is None else round(front, 1), "from": front_how,
                  "note": "compass direction the front side faces (0 north, 90 east)"},
        "views_deg": views,
        "views_neighbour_wall": blocked,
        "shared_walls": shared,
        "shared_walls_note": ("walls standing against a neighbour (x east, y north, metres from origin_utm32; n points "
                              "into the neighbour); the cut-out ends on them - except where this building's own wall "
                              "stands above the neighbour; the neighbour's wall standing above this building is left "
                              "out. heights: tops along the wall; rises_above: share of the wall where this "
                              f"building is more than {RISES:g} m higher (row_join.py keeps its own side there)"),
        "files": {"guide": f"work/guide/{name}_guide.glb"},
    }
    with open(info_file, "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, ensure_ascii=False)
    log(f"  {size[0]:.1f} m east-west x {size[2]:.1f} m north-south, {top - ground:.1f} m high "
        f"(OSM height tag: {tags.get('height', '-')}); ground {ground:.1f} m"
        + (f" to {ground_hi:.1f} m" if ground_hi - ground > 1 else ""))
    if shared:
        log(f"  shared walls: " + ", ".join(
            f"{w['length']:.1f} m with {w['neighbour']}"
            + (f" (rises above it along {w['rises_above'] * 100:.0f} %)" if w.get("rises_above", 0) > 0.05 else "")
            for w in shared)
            + f" - the cut-out ends there up to the neighbour's height ({n_cut:,} triangles fewer); pictures get a "
              "plain wall on that side up to that height")
    log(f"  front faces {'?' if front is None else f'{front:.0f} deg'} ({front_how}); corner views at "
        + ", ".join(f"{v} deg" + (f" ({b * 100:.0f} % of its walls are a neighbour's)" if b > 0.02 else "")
                    for v, b in zip(views, blocked)))
    log(f"  -> {glb}")


if __name__ == "__main__":
    main()
