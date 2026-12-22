"""big buildings (2026-12-18; second version 2026-12-22): offices, hotels, department stores, big shops, public buildings,
the university and car parks with a flat roof get a facade the way such buildings are built, not house windows:

    ribbon     window bands (Fensterband): a spandrel of the building's own wall at each floor, a glazed strip set back 15 cm,
               mullions every 1.25-1.5 m, a metal sill ledge; closed wall ends; in fields (a dark joint every ~7.5 m: the
               concrete frame of the 1970s) or running through (offices, schools, institutes of the 1960s-2000s)
    gallery    ribbon windows behind an escape balcony all along each floor: a slab standing out ~1 m with a light parapet
               (or a railing), posts from top to bottom every 4-7.5 m (the 1970s university wings)
    raster     a grid (Rasterfassade): concrete fins standing out every module, a floor band at each slab, tall windows
    punched    single windows set into the wall (Lochfassade), the wall in its real material (brick, render): five kinds -
               standard, wide, tall, square, pairs - in a regular grid or (modern) shifted from floor to floor
    loggia     flats, halls of residence: every second or every window field a balcony with a closed parapet
    panels     closed panel cladding (department stores, halls): no windows on the floors above the shop
    shed       halls (sports, labs, supermarkets): trapezoidal steel over a concrete base, a strip of glass high up, gates
    plain      a closed wall in its own material (a brick block without windows)
    slit       stair towers: closed, clad in slate / panels, a narrow strip of glass from bottom to top
    deck       a car park: a concrete parapet at each deck, the open strip over it (columns, ceiling lights, car roofs)
and on the flat roof: a higher parapet with a metal coping, a lift / stair housing, air-handling units with fans, vents;
rows of skylight domes on low wide parts, a glazed ridge on halls; rows of solar modules only where the 3D model shows a
roof that dark blue (else by era). The roof's colours are its own (house.py, mesh_walls.Roofs.patches).

What it is made like (2026-12-22): asked of the NRW 3D mesh first (mesh_facades.py: how dark, in bands or in single
windows, closed, what stands out; what colour) - each part of a building for itself: a wing in bands, its dark stair
tower, the brick block in front. Walls the model shows closed in the sun stay closed. Where it shows nothing: by use and
era (census Zensus era, OSM start_date).
areas/<area>/area.json can set it, for a building or one of its parts by id:
    "facade": {"way/123": "raster", "way/456": {"style": "gallery", "wall": "#d9d4c6", "spandrel": "#a8483c",
               "frame": "#303236", "kind": "brick" | "render" | "slate", "field": 7.5, "post": 7.5}}
    "not_big": ["way/789"]                                       (keeps house windows)

Which buildings: use profile (use_profile.py) office / retail / department_store / hotel / public / parking, not a
church, tower, castle ... or a historic / heritage building (glass.py's lists), and big (is_big). Only parts with a flat
roof (a pitched roof keeps the house facade). A glass building (glass.py "all") stays glass.

Light on triangles: windows are quads with ONE shared texture per style (8 x 4 cells, every cell its own blinds /
curtains), solid parts multiplied by the building's tint (alpha = 1), glass keeps its own colour (alpha = 0); a second
image holds roughness (G) and metal (B). A band is one quad per floor and wall plus its reveal, a single window ~10
triangles. Each building starts at its own cell, so neighbours differ.
"""
import math

import numpy as np

try:
    import bpy
except ImportError:                                                    # (decide works without Blender)
    bpy = None

import glass as glassmod

BIG_USES = ("office", "retail", "department_store", "hotel", "public", "parking")
STYLES = ("ribbon", "raster", "punched", "panels", "deck", "gallery", "loggia", "shed", "slit", "plain")
HOLES = ("ribbon", "gallery", "punched", "loggia", "shed", "slit", "plain")      # windows set into the wall (geometry)
NX, NY = 8, 4                                   # texture cells: 8 modules x 4 storeys
CW, CH = 64, 128                                # pixels a cell
# big enough (is_big): (m2 on its own, m2 with the height, that height) by use; a tower: 20 m (and 150 m2)
SIZE = {"department_store": (800.0, 250.0, 7.5), "hotel": (800.0, 250.0, 7.5), "parking": (800.0, 250.0, 5.5),
        "office": (800.0, 300.0, 9.0), "retail": (900.0, 450.0, 9.0), "public": (550.0, 300.0, 8.5)}
BIG_TOWER = 20.0
MODULE = {"ribbon": (1.25, 1.5), "raster": (1.35, 1.8), "punched": (2.3, 2.9), "panels": (1.8, 2.6), "deck": (2.4, 2.6),
          "gallery": (1.2, 1.5), "loggia": (3.2, 3.9), "shed": (1.2, 1.6), "slit": (1.1, 1.4), "plain": (2.0, 2.0)}
# single windows: (module width, window width, height, sill over the floor); pair: two of them side by side
PUNCH = {"std": ((2.4, 3.0), 1.30, 1.65, 0.85), "wide": ((3.0, 3.7), 2.10, 1.50, 0.90), "tall": ((2.2, 2.8), 1.10, 2.15, 0.40),
         "square": ((2.6, 3.2), 1.55, 1.55, 0.90), "pair": ((3.2, 4.0), 1.05, 1.60, 0.85)}
PUNCH_W = {"postwar": [("std", 40), ("square", 25), ("wide", 25), ("pair", 10)],
           "late": [("std", 30), ("square", 25), ("wide", 20), ("pair", 25)],
           "modern": [("tall", 45), ("wide", 25), ("std", 15), ("pair", 15)]}
WEIGHTS = {
    "hotel": {"postwar": [("raster", 45), ("punched", 35), ("ribbon", 20)],
              "late": [("punched", 45), ("ribbon", 30), ("raster", 25)],
              "modern": [("punched", 45), ("ribbon", 40), ("raster", 15)]},
    "office": {"postwar": [("ribbon", 45), ("raster", 30), ("punched", 25)],
               "late": [("ribbon", 45), ("punched", 35), ("raster", 20)],
               "modern": [("ribbon", 50), ("punched", 40), ("raster", 10)]},
    "department_store": {"postwar": [("panels", 50), ("ribbon", 25), ("raster", 25)],
                         "late": [("panels", 45), ("ribbon", 40), ("raster", 15)],
                         "modern": [("panels", 40), ("ribbon", 50), ("raster", 10)]},
    "retail": {"postwar": [("ribbon", 40), ("panels", 30), ("punched", 30)],
               "late": [("ribbon", 45), ("panels", 30), ("punched", 25)],
               "modern": [("ribbon", 45), ("panels", 35), ("punched", 20)]},
    "public": {"postwar": [("punched", 40), ("ribbon", 35), ("gallery", 12), ("raster", 13)],
               "late": [("punched", 45), ("ribbon", 45), ("raster", 10)],
               "modern": [("ribbon", 45), ("punched", 50), ("raster", 5)]},
    "parking": {e: [("deck", 100)] for e in ("postwar", "late", "modern")},
}
TOWER_H = 25.0                                  # m over the ground: a tower (1960s-80s high-rises: grid / bands)
TOWER = [("raster", 55), ("ribbon", 30), ("punched", 15)]
# storeys by use: (ground floor, the storeys above) in metres, to count them from the height
STOREYS = {"department_store": (4.6, 4.1), "retail": (4.2, 3.7), "office": (3.9, 3.45), "hotel": (3.9, 3.1),
           "public": (4.0, 3.55), "parking": (2.9, 2.75)}
STOREY_TAG_MAX = {"department_store": 6.0, "retail": 6.0}   # m a storey up to which OSM levels count (else 5.2)
FRAMES = {"postwar": [((0.22, 0.23, 0.25), 35), ((0.66, 0.68, 0.70), 30), ((0.33, 0.26, 0.19), 20), ((0.90, 0.90, 0.88), 15)],
          "late": [((0.22, 0.23, 0.25), 40), ((0.66, 0.68, 0.70), 35), ((0.90, 0.90, 0.88), 15), ((0.33, 0.26, 0.19), 10)],
          "modern": [((0.22, 0.23, 0.25), 60), ((0.66, 0.68, 0.70), 30), ((0.90, 0.90, 0.88), 10)]}
SPANDREL = [((0.24, 0.25, 0.27), 35), ((0.62, 0.63, 0.63), 20), ((0.40, 0.33, 0.26), 15), ((0.80, 0.79, 0.75), 15),
            (None, 15)]                                                # None: the building's wall colour
COPING = [((0.25, 0.26, 0.28), 50), ((0.66, 0.68, 0.70), 50)]
P_PV = {"modern": 0.6, "late": 0.45, "postwar": 0.3}
P_GREEN = {"modern": 0.35, "late": 0.2, "postwar": 0.05}
GREEN_ROOF = (0.40, 0.45, 0.30)
PARAPET_BIG = 0.6


def wpick(options, rng):
    w = np.array([o[1] for o in options], float)
    return options[int(rng.choice(len(options), p=w / w.sum()))][0]


def _stable(*parts):
    import zlib
    return zlib.crc32(repr(parts).encode())


def era_of(f, part, style):
    """postwar | late | modern: OSM start_date (the part's, else the building's), else the Zensus street era"""
    for t in ((part or {}).get("tags") or {}, f.get("tags") or {}):
        y = str(t.get("start_date") or t.get("construction_date") or "")[:4]
        if y.isdigit():
            y = int(y)
            return "postwar" if y < 1980 else ("late" if y < 2005 else "modern")
    return style if style in ("modern", "late") else "postwar"


def candidate(f, cfg=None):
    """a building that may get a big-building facade (use, not a church / historic) -> its use kind or None"""
    cfg = cfg or {}
    osm = f["osm"]
    if osm in set(cfg.get("not_big", [])):
        return None
    use = (f.get("use") or {}).get("kind")
    if osm in (cfg.get("facade") or {}):
        return use if use in BIG_USES else "office"
    if use not in BIG_USES:
        return None
    t = f.get("tags") or {}
    b = (t.get("building") or "").lower()
    name = (t.get("name") or "").lower() + " "
    if b in glassmod.NOT_GLASS_BUILDINGS or t.get("historic") or t.get("heritage") or \
            any(s in name for s in glassmod.NOT_GLASS_NAMES):
        return None
    return use


def is_big(f, parts):
    """big enough, by use: department store / hotel / car park 800 m2, or 250 m2 and 7.5 m high; offices 800 m2, or
    300 m2 and 9 m; shops / public buildings 1000 m2, or 450 m2 and 9 m; any 20 m high (a tower) - so a narrow shop
    house in a row keeps its house windows (height: the highest part over the lowest ground)"""
    area = float(f.get("area") or 0.0)
    try:
        h = max(z for p in parts for q in p["roofs"] for _, _, z in q) - min(p["zg"] for p in parts)
    except ValueError:
        h = 0.0
    a_big, a_low, h_low = SIZE.get((f.get("use") or {}).get("kind"), SIZE["office"])
    return area >= a_big or (area >= a_low and h >= h_low) or (area >= 150.0 and h >= BIG_TOWER)


def hexrgb(v):
    """"#d9d4c6" or (r, g, b) -> sRGB 0-1, or None"""
    if v is None:
        return None
    if isinstance(v, str):
        v = v.lstrip("#")
        return tuple(int(v[i:i + 2], 16) / 255 for i in (0, 2, 4)) if len(v) == 6 else None
    return tuple(float(x) for x in v)


def is_home(f):
    """flats, halls of residence: balconies"""
    t = f.get("tags") or {}
    n = (t.get("name") or "").lower()
    return (t.get("building") or "").lower() in ("apartments", "dormitory", "residential") or "wohn" in n


def shape_of(ring):
    """(long side, short side, area) of a part's outline in its own directions"""
    P = np.asarray(ring, float)[:, :2]
    if np.allclose(P[0], P[-1]):
        P = P[:-1]
    e = np.roll(P, -1, 0) - P
    k = int(np.argmax(np.hypot(*e.T)))
    u = e[k] / max(np.hypot(*e[k]), 1e-9)
    a, b = P @ u, P @ np.array([-u[1], u[0]])
    area = 0.5 * abs(float(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1))))
    w, d = float(np.ptp(a)), float(np.ptp(b))
    return max(w, d), min(w, d), area


def walls_seen(fac, osm, ring, z0, z1):
    """[(L, middle, reading)] of a part's walls on the 3D model (mesh_facades.Facades)"""
    if fac is None or osm not in fac.k or z1 - z0 < 2.0:
        return []
    P = np.asarray(ring, float)[:, :2]
    if np.allclose(P[0], P[-1]):
        P = P[:-1]
    if float(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1))) < 0:
        P = P[::-1]
    out = []
    for a, b in zip(P, np.roll(P, -1, 0)):
        L = float(np.hypot(*(b - a)))
        if L >= 2.5:
            q = fac.wall(osm, a, b, z0 + 0.6, z1 - 0.2)
            if q is not None and q["m2"] >= 6.0 and q["seen"] >= 0.12:
                out.append((L, (a + b) / 2, q))
    return out


def reading(Q):
    """what a part's walls say together: m2, band (0-1: windows in bands), glass, closed, relief, colour, kind"""
    if not Q:
        return None
    q_ = [q for _, _, q in Q]
    lit = [q for q in q_ if q["sun"] >= 0.2]
    dim = [q for q in q_ if q["sun"] < 0.2 and q["shadow"] < 0.6]

    def mean(v, fn):
        w = sum(q["m2"] for q in v)
        return sum(fn(q) * q["m2"] for q in v) / w if w else None
    band = [mean(v, lambda q: q.get("rows", 0) * q.get("cont", 0) if q.get("swing", 0) > 0.25 else 0.0)
            for v in (lit, dim) if sum(q["m2"] for q in v) >= 20.0]
    gl = [mean(v, lambda q: q["glass"]) for v in (lit, dim) if sum(q["m2"] for q in v) >= 20.0]
    m2_lit = sum(q["m2"] for q in lit)
    closed = None
    if m2_lit >= 20.0:
        closed = mean(lit, lambda q: q["glass"]) < 0.10 and mean(lit, lambda q: q.get("rows", 0)) < 0.28 and \
            (not dim or mean(dim, lambda q: q["glass"]) < 0.30)
    elif dim and sum(q["m2"] for q in dim) >= 60.0:
        closed = mean(dim, lambda q: q["glass"]) < 0.02
    rel = [q for q in q_ if "relief" in q and q.get("swing", 0) > 0.3]
    out = {"m2": sum(q["m2"] for q in q_), "band": max(band) if band else 0.0, "glass": max(gl) if gl else 0.0, "closed": closed,
           "relief": mean(rel, lambda q: q["relief"]) if rel else 0.0, "wall": None, "kind": None}
    import mesh_walls as mw
    pick = [q for q in lit if "rgb" in q and q["m2"] >= 8] or [q for q in dim if "rgb" in q and q["m2"] >= 12]
    if pick:
        in_sun = pick[0]["sun"] >= 0.2
        w = np.array([q["m2"] * (max(q["sun"], 0.3) if in_sun else 1.0) for q in pick])
        L, a, b = (np.array([mw.lab(q["rgb"]) for q in pick]) * w[:, None]).sum(0) / w.sum()
        out["L"], out["in_sun"] = float(L), in_sun
        if (a > 6.0 and b > 3.0 and L < 80) if in_sun else (a > 9.0 and b > 6.0 and L < 74):
            out["kind"], out["wall"] = "brick", mw.brick_of(mw._rgb(L, a, b))
        elif in_sun and L >= 80:
            W = mw.lab(mw.WHITE)
            ab = mw.tidy(np.array([a - W[1], b - W[2]]) * mw.BLEACH)
            ab = ab * min(1.0, 22.0 / max(np.hypot(*ab), 1e-6))
            out["kind"] = "render"
            out["wall"] = mw._rgb(92.6 - 1.5 * max(0.0, 91.5 - L), ab[0] - 0.6, ab[1] + 2.6)
        elif in_sun:
            out["kind"], out["wall"] = "slate" if L < 50 else "render", mw._rgb(max(L - 5, 16), a * 1.1, b * 1.1)
        elif L < 60 and out["m2"] >= 25:                               # dark also in the shade
            out["kind"], out["wall"] = "slate", mw._rgb(max(L - 9, 18), a * 0.8, b * 0.4)
    return out


def decide(f, part, cfg, style, seed=0, seen=None, fac=None, share=1.0):
    """the facade of one part of a big building -> dict (style, sizes, colours, roof) or None.
    fac: mesh_facades.Facades - the part's own walls on the NRW 3D mesh decide (bands, single windows, closed, balconies;
    colour); seen (mesh_walls.plan): the whole building's, where the part has none; else by use and era, the building's
    parts of one use alike; share: the part's share of the building's area. area.json's word counts over all of it."""
    use = candidate(f, cfg)
    if use is None:
        return None
    cfg = cfg or {}
    osm = f["osm"]
    pt = part.get("tags") or {}
    if pt.get("tourism") in ("hotel", "hostel", "motel", "apartment") or pt.get("building:part") == "hotel":
        use = "hotel"
    elif pt.get("office") or pt.get("building:part") == "office":
        use = "office"
    elif part.get("on_roof") and use in ("department_store", "retail"):
        use = "office"
    era = era_of(f, part, style)
    rb = np.random.default_rng(_stable(osm, seed, "big") % (2 ** 32))          # the building's
    rp = np.random.default_rng(_stable(osm, use, era, seed, "big_part") % (2 ** 32))   # its parts of one use alike
    given = (cfg.get("facade") or {}).get(part.get("id")) or (cfg.get("facade") or {}).get(osm)
    given = dict(given) if isinstance(given, dict) else ({"style": given} if given else {})
    forced = given.get("style")
    top = max((z for q in part.get("roofs", []) for _, _, z in q), default=0.0)
    h = top - float(part.get("zg", 0.0))
    tall = (top - float(f.get("z_ground") or part.get("zg", 0.0))) >= TOWER_H
    long_, short, area = shape_of(part["ring"]) if part.get("ring") is not None else (30.0, 15.0, 450.0)
    Q = walls_seen(fac, osm, part["ring"], float(part.get("zg", 0.0)), top) if part.get("ring") is not None else []
    r = reading(Q)
    st = wpick(TOWER if tall and use != "parking" else WEIGHTS[use][era], rp)
    frame = wpick(FRAMES[era], rb)
    spandrel = wpick(SPANDREL, rb)
    home = is_home(f)
    why = "by use and era"
    slim = long_ <= 15.5 and area <= 190.0 and h >= max(10.0, 1.1 * long_) and share < 0.45
    if part.get("on_roof") and h < 5.5 and area < 260.0 and not (r and r["glass"] > 0.3):
        st, why = "panels", "a plant room on the roof"
    elif slim and (r is None or r["band"] < 0.45 or (area <= 140.0 and r["band"] < 0.8)):
        st, why = "slit", "a stair tower"
    elif r is not None and r["m2"] >= 40.0 and use != "parking":
        why = f"3D model: bands {r['band']:.2f}, dark {r['glass']:.0%}"
        if r["closed"]:
            st = "shed" if use in ("public", "retail") and h <= 12.0 and area >= 350.0 else "panels"
            why += ", closed"
        elif home:
            st = "loggia" if r["relief"] < -0.15 or r["glass"] > 0.42 else "punched"
        elif r["band"] >= 0.33:
            st = "gallery" if era == "postwar" and use == "public" and h >= 14.0 and abs(r["relief"]) >= 0.3 else "ribbon"
        elif r["band"] >= 0.22:
            st = st if st in ("ribbon", "raster", "punched") else "punched"
        else:
            st = "raster" if st == "raster" and tall else "punched"
    elif r is None and seen is not None and seen.get("glass") is not None and use != "parking":
        if seen["glass"] < 0.12 and (seen.get("rows") or 0) < 0.3:
            st = "panels" if h > 12.0 or area < 350.0 else "shed"
        elif home:
            st = "loggia"
    elif home and st in ("ribbon", "raster"):
        st = "loggia"
    if use == "parking" and r is not None and r["closed"]:
        st, why = "panels", "3D model: closed"
    apart = st == "slit" or "plant" in why or (forced == "gallery" and h < 11.0)   # (a word for the building is not one for its stair
    own = part.get("id") in (cfg.get("facade") or {})                  # towers and plant rooms)
    if forced in STYLES and (own or not apart):
        st, why = forced, "area.json"
    if frame == (0.33, 0.26, 0.19) and (seen or {}).get("kind") == "render":
        frame = (0.22, 0.23, 0.25)
    kind, wall = None, None
    if r is not None and r["wall"] is not None and (r["m2"] >= 25.0):
        kind, wall = r["kind"], r["wall"]
    if apart and not own and st in ("slit", "panels") and h >= 0 and hexrgb(given.get("tower")) and \
            (slim or "plant" in why):
        kind, wall = given.get("tower_kind") or "slate", hexrgb(given["tower"])
    elif hexrgb(given.get("wall")) and (own or not apart):
        kind, wall = given.get("kind") or "render", hexrgb(given["wall"])
    if kind == "brick" and st == "panels" and not forced:
        st = "plain"
    if st == "shed" and kind != "brick" and rb.random() < 0.7:
        kind, wall = "sheet", wall or (0.72, 0.73, 0.73)
    if st == "slit" and kind == "render" and wall is not None and max(wall) < 0.70 and max(wall) - min(wall) < 0.08:
        kind = "slate"                                                 # (grey, dark: small panels)
    # walls the model shows closed (in the sun: sure; in the shade only a short side); unseen: the ends of a long wing
    shut = []
    Lmax = max([L for L, _, _ in Q], default=long_)
    for L, mid, q in Q:
        if (q["sun"] >= 0.25 and q["glass"] < 0.08 and q.get("rows", 0) < 0.2) or \
                (q["sun"] < 0.25 and q["glass"] < 0.03 and q.get("rows", 0) < 0.06 and L < 0.6 * Lmax):
            shut.append((float(mid[0]), float(mid[1])))
    pk = given.get("windows") if given.get("windows") in PUNCH else wpick(PUNCH_W[era], rp)
    mw_ = PUNCH[pk][0] if st == "punched" else MODULE[st]
    d = {"style": st, "use": use, "era": era, "why": f"{use}, {era}: {why}", "part_wall": wall, "part_kind": kind,
         "mw": float(rp.uniform(*mw_)), "phase": (int(rp.integers(NX)), int(rp.integers(NY))),
         "frame": hexrgb(given.get("frame")) or frame, "spandrel": hexrgb(given.get("spandrel")) or
         (None if (seen or {}).get("kind") == "render" else spandrel), "band_c": hexrgb(given.get("spandrel")),
         "coping": float(rb.uniform(0.28, 0.42)), "coping_c": wpick(COPING, rb),
         "sp": float(rp.uniform(0.9, 1.15)), "lt": float(rp.uniform(0.3, 0.5)),            # ribbon
         "slab": float(rp.uniform(0.22, 0.35)), "fin_w": float(rp.uniform(0.2, 0.32)),     # raster
         "fin_d": float(rp.uniform(0.28, 0.45)), "fin_every": 1 if rp.random() < 0.7 else 2,
         "parapet": float(rp.uniform(1.0, 1.15)), "deck_slab": float(rp.uniform(0.3, 0.4)),   # deck
         "punch": pk, "shift": era == "modern" and rp.random() < 0.3, "depth": float(rp.uniform(0.14, 0.24)),
         "end": float(rp.uniform(0.7, 2.2)), "field": given.get("field") or
         (float(rp.uniform(7.0, 8.0)) if era == "postwar" and rp.random() < 0.55 else None),
         "post": float(given.get("post") or rp.choice([3.75, 5.0, 7.5])), "out": float(rp.uniform(0.9, 1.15)),
         "top_plain": bool(given.get("top_plain", rp.random() < 0.6)),
         "rail": given.get("rail") or ("parapet" if rp.random() < 0.6 else "bars"),
         "every": 1 if rp.random() < 0.55 else 2, "gates": st == "shed" and rp.random() < 0.7,
         "shut": shut, "ends_shut": bool(rp.random() < 0.6), "long": long_, "short": short, "area": area,
         "pv": bool(rb.random() < P_PV[era]), "green": bool(rb.random() < P_GREEN[era]),
         "sky": given.get("skylights") if given.get("skylights") is not None else bool(rb.random() < 0.75),
         "seed": int(rb.integers(1 << 30))}
    if r is not None and r["glass"] > 0.55 and st == "ribbon":
        d["sp"], d["lt"] = 0.55, 0.25                                  # nearly all glass
    return d


def is_shut(big, ed_mid, L, high):
    """this wall (its middle, UTM) has no windows: seen so on the 3D model, or - unseen - the end of a long wing"""
    if any(abs(x - ed_mid[0]) < 1.5 and abs(y - ed_mid[1]) < 1.5 for x, y in big["shut"]):
        return True
    if big["style"] in ("ribbon", "gallery") and big["ends_shut"] and L < 0.55 * big["long"] and L <= 16.0 and not big["shut"] \
            and big["why"].endswith("by use and era"):
        return True
    return L < 1.6


def storeys(big, wall, levels_tag):
    """(levels, ground storey, storeys above) of a big building's part: OSM building:levels when it fits the height
    (3-5 m a storey), else counted from the height by its use"""
    g0, up = STOREYS.get(big["use"], (4.0, 3.5))
    lv = None
    if levels_tag:
        per = wall / levels_tag
        if 2.6 <= per <= STOREY_TAG_MAX.get(big["use"], 5.2):          # (shop floors: tall, 1970s stores ~5.5 m)
            lv = levels_tag
    if lv is None:
        lv = 1 + int(round((wall - g0) / up)) if wall > g0 + 1.6 else 1
    lv = max(1, lv)
    if lv == 1:
        return 1, float(np.clip(wall, 2.6, 6.0)), float(np.clip(wall, 2.6, 6.0))
    tall = levels_tag and lv == levels_tag and big["use"] in STOREY_TAG_MAX     # (OSM's storeys on tall shop floors)
    fh = float(np.clip((wall - g0) / (lv - 1), 2.7, 5.4 if tall else 4.6))
    gf = float(np.clip(wall - fh * (lv - 1), 2.8, 6.0))
    return lv, gf, fh


# ----------------------------------------------------------------------------- the wall: zones, UVs, fins

def wall_zones(big, floors, hk, kb, z_wall_top):
    """the pattern from storey kb up: [(z0, z1, "band" | "tex" | "attic" | "cop" | "wall")] and the texture spans
    [(z0, z1, storey)] (a face's v runs over its span)"""
    st = big["style"]
    z_cop = z_wall_top - big["coping"]
    zones, spans, z_end, h = [], [], floors[kb] if kb < len(floors) else z_cop, 3.6
    if st == "slit" and big.get("part_kind") != "brick":
        st = "panels"
    if st in HOLES:                                                    # the wall in its own material, windows set in
        return [(z_end, z_cop, "wall"), (max(z_cop, z_end), 1e9, "cop")], []
    for k in range(kb, len(floors)):
        z0, h = floors[k], hk[k]
        z1 = min(z0 + h, z_cop)
        if z1 - z0 < 1.2:
            break
        if st == "deck":
            lo, hi = big["parapet"], big["deck_slab"]
            a, b = z0 + lo, z0 + h - hi
            if b - a < 0.8 or b > z1:
                zones.append((z0, z1, "band"))
            else:
                zones += [(z0, a, "band"), (a, b, "tex"), (b, z1, "band")]
                spans.append((a, b, k))
        elif st == "raster":
            a = z0 + big["slab"]
            zones += [(z0, a, "band"), (a, z1, "tex")]
            spans.append((a, z0 + h, k))
        else:
            zones.append((z0, z1, "tex"))
            spans.append((z0, z0 + h, k))
        z_end = z1
    while st == "panels" and z_cop > z_end + 0.02:                     # (panels: up to the coping)
        z1 = min(z_end + h, z_cop)
        zones.append((z_end, z1, "tex"))
        spans.append((z_end, z_end + h, len(spans)))
        z_end = z1
    if z_cop > z_end + 0.02:
        zones.append((z_end, z_cop, "attic"))
    zones.append((max(z_cop, z_end), 1e9, "cop"))
    return zones, spans


def windows(big, L, floors, hk, kb, z_top, ops, hidden, key):
    """(2026-12-22) the windows set into a wall of length L from storey kb up, clear of the openings already there (ops:
    (t0, t1, z0, z1, ...)) and of what stands in front (hidden(s, z) -> True) -> [(s0, s1, z0, z1, what, storey, n)] in
    metres along the wall; n: texture modules in it"""
    st = big["style"]
    z_cop = z_top - big["coping"] - 0.12
    rng = np.random.default_rng(_stable(big["seed"], key) % (2 ** 32))
    out = []

    def clear(s0, s1, z0, z1):
        """the free pieces of a band (doors, shop fronts cut out)"""
        seg = [(s0, s1)]
        for o in ops:
            if o[2] < z1 + 0.15 and o[3] > z0 - 0.15:
                a, b = o[0] * L - 0.3, o[1] * L + 0.3
                seg = [q for x, y in seg for q in ((x, min(y, a)), (max(x, b), y)) if q[1] - q[0] > 0.9]
        return seg

    def cut_hidden(s0, s1, z):
        """without the pieces something stands in front of"""
        n = max(1, int(round((s1 - s0) / 1.5)))
        x = np.linspace(s0, s1, n + 1)
        res, cur = [], None
        for i in range(n):
            if hidden((x[i] + x[i + 1]) / 2, z):
                if cur:
                    res.append(tuple(cur))
                cur = None
            elif cur:
                cur[1] = x[i + 1]
            else:
                cur = [x[i], x[i + 1]]
        if cur:
            res.append(tuple(cur))
        return res
    if st in ("ribbon", "gallery"):
        end = min(big["end"], 0.12 * L) if L > 6 else 0.35
        fields = [(end, L - end)]
        if big["field"] and L > 1.6 * big["field"]:
            n = max(2, int(round((L - 2 * end) / big["field"])))
            x = np.linspace(end, L - end, n + 1)
            fields = [(x[i] + (0.14 if i else 0.0), x[i + 1] - (0.14 if i < n - 1 else 0.0)) for i in range(n)]
        for k in range(kb, len(floors)):
            sp = big["sp"]
            lt = big["lt"] if st == "ribbon" else max(big["lt"], hk[k] - sp - 1.75)   # (over a gallery: a light band too)
            z0, z1 = floors[k] + sp, min(floors[k] + hk[k] - lt, z_cop)
            if k == len(floors) - 1:
                z1 = min(z1, floors[k] + 3.2)
            if z1 - z0 < 0.8:
                continue
            for f0, f1 in fields:
                for s0, s1 in clear(f0, f1, z0, z1):
                    for a, b in cut_hidden(s0, s1, (z0 + z1) / 2):
                        if b - a > 0.8:
                            out.append((a, b, z0, z1, "strip", k, max(1, int(round((b - a) / big["mw"])))))
    elif st == "punched":
        _, w, h, sill = PUNCH[big["punch"]]
        pair = big["punch"] == "pair"
        n = max(1, int(round((L - 0.6) / big["mw"])))
        mw = (L - 0.6) / n
        ww = min(w, (mw - 0.5) / (2 if pair else 1))
        if ww < 0.55:
            return []
        blank = set()
        if n >= 8 and rng.random() < 0.35:                             # a closed field (a stair, a duct) in a long wall
            blank = {int(rng.integers(1, n - 1))}
        for k in range(kb, len(floors)):
            h_ = min(h, hk[k] - sill - 0.45)
            z0, z1 = floors[k] + sill, floors[k] + sill + h_
            if h_ < 0.9 or z1 > z_cop:
                continue
            for i in range(n):
                if i in blank:
                    continue
                c = 0.3 + (i + 0.5) * mw
                if big["shift"]:
                    c += float(rng.choice([-0.28, 0.0, 0.28])) * max(0.0, mw - ww - 0.7)
                for cc in ((c - ww / 2 - 0.12, c + ww / 2 + 0.12) if pair else (c,)):
                    s0, s1 = cc - ww / 2, cc + ww / 2
                    if len(clear(s0, s1, z0, z1)) == 1 and clear(s0, s1, z0, z1)[0] == (s0, s1) and not hidden(cc, (z0 + z1) / 2):
                        out.append((s0, s1, z0, z1, "win", k, 2 if ww > 1.7 else 1))
    elif st == "loggia":
        n = max(1, int(round((L - 0.8) / big["mw"])))
        mw = (L - 0.8) / n
        odd = int(rng.integers(2))
        balc = L >= 9.0
        for k in range(kb, len(floors)):
            for i in range(n):
                c = 0.4 + (i + 0.5) * mw
                lo = balc and k > 0 and (big["every"] == 1 or i % 2 == odd)
                w_ = (mw - 0.55) if lo else min(1.35, mw - 0.8)
                z0 = floors[k] + (0.05 if lo else 0.85)
                z1 = floors[k] + min(hk[k] - 0.32, 2.45)
                s0, s1 = c - w_ / 2, c + w_ / 2
                if w_ < 0.6 or z1 > z_cop or z1 - z0 < 1.0 or hidden(c, (z0 + z1) / 2):
                    continue
                q = clear(s0, s1, z0, z1)
                if len(q) == 1 and q[0] == (s0, s1):
                    out.append((s0, s1, z0, z1, "loggia" if lo else "win", k, 2 if lo else 1))
    elif st == "shed":
        z1 = z_cop - 0.25                                              # (right under the roof)
        z0 = z1 - (1.3 if z1 - floors[0] > 5 else 0.9)
        if z0 > floors[min(kb, len(floors) - 1)] + 1.8 and L > 8.0:
            for s0, s1 in clear(1.0, L - 1.0, z0, z1):
                for a, b in cut_hidden(s0, s1, (z0 + z1) / 2):
                    if b - a > 2.0:
                        out.append((a, b, z0, z1, "strip", len(floors) - 1, max(1, int(round((b - a) / big["mw"])))))
    elif st == "slit" and L >= 3.2:
        w_ = min(1.8, 0.35 * L)
        z0, z1 = floors[min(max(kb, 1), len(floors) - 1)] + 0.3, z_cop - 0.9
        if z1 - z0 > 3.0 and not hidden(L / 2, z0 + 1.0) and len(clear(L / 2 - w_ / 2, L / 2 + w_ / 2, z0, z1)) == 1 and \
                rng.random() < 0.6:
            out.append((L / 2 - w_ / 2, L / 2 + w_ / 2, z0, z1, "slit", 0, max(1, int(round((z1 - z0) / 1.6)))))
    return out


def set_in(B, ed, big, wins, mats, Z, rep, wall_mat, hidden=None):
    """the windows of windows(): the glass set back in the wall with its reveal, and what goes with the style - sills,
    joints between the fields, escape balconies with their posts, balcony parapets
    mats: strip, win, slit (texture materials), sill, dark (joints), parapet, rail, slab"""
    pu, pv = big["phase"]
    L = ed.L
    P = lambda s, z, out=0.0: ed.P(s / L, z, out)                      # noqa: E731
    for j, (s0, s1, z0, z1, what, k, n) in enumerate(wins):
        dep = {"strip": 0.16, "win": big["depth"], "loggia": 1.25, "slit": 0.12}[what]
        m = mats["slit"] if what == "slit" else (mats["win"] if what in ("win", "loggia") else mats["strip"])
        c0 = (pu + (int(s0 / 1.3) + k * 3) % NX) % NX if what != "strip" else pu + int(round(s0 / big["mw"]))
        row = (k + pv) % NY
        if what == "slit":                                             # its modules run up the wall
            uv = [(c0 / NX, 0.0), ((c0 + 1) / NX, 0.0), ((c0 + 1) / NX, n / NY), (c0 / NX, n / NY)]
        else:
            uv = [(c0 / NX, row / NY), ((c0 + n) / NX, row / NY), ((c0 + n) / NX, (row + 1) / NY), (c0 / NX, (row + 1) / NY)]
        a, b, c, d = P(s0, z0, -dep), P(s1, z0, -dep), P(s1, z1, -dep), P(s0, z1, -dep)
        B.face([a, b, c, d], m, want=ed.nout, uv=uv)
        o = [P(s0, z0), P(s1, z0), P(s1, z1), P(s0, z1)]
        sill = mats["sill"] if what in ("win", "strip") else wall_mat
        B.face([o[0], o[1], b, a], sill if what != "loggia" else mats["slab"], want=Z)
        B.face([o[3], o[2], c, d], wall_mat, want=-Z)
        B.face([o[0], a, d, o[3]], wall_mat, want=ed.u)
        B.face([o[1], b, c, o[2]], wall_mat, want=-ed.u)
        if what == "loggia":                                           # its parapet
            q = P((s0 + s1) / 2, z0 + 0.47, 0.03)
            B.box(q, ed.u * ((s1 - s0) / 2 + 0.06), ed.nout * 0.05, Z * 0.5, mats["parapet"], skip=())
            rep["big_loggias"] = rep.get("big_loggias", 0) + 1
        rep["facade_windows"] = rep.get("facade_windows", 0) + n
    if big["style"] == "ribbon" and big["band_c"] is not None:         # (area.json "spandrel") coloured panels under the
        for s0, s1, z0, z1, what, k, n in wins:                        # windows
            a, b = z0 - big["sp"] + 0.12, z0 - 0.04
            B.face([P(s0, a, 0.02), P(s1, a, 0.02), P(s1, b, 0.02), P(s0, b, 0.02)], mats["parapet"], want=ed.nout)
    if big["style"] == "ribbon" and big["field"]:                      # a dark joint between the fields
        xs = sorted({round((a_[1] + b_[0]) / 2, 2) for a_ in wins for b_ in wins if a_[5] == b_[5] and 0.1 < b_[0] - a_[1] < 0.5})
        zs = [q[2] for q in wins], [q[3] for q in wins]
        for x in xs:
            z0, z1 = min(zs[0]) - big["sp"] + 0.05, max(zs[1]) + 0.2
            B.face([P(x - 0.05, z0, 0.012), P(x + 0.05, z0, 0.012), P(x + 0.05, z1, 0.012), P(x - 0.05, z1, 0.012)], mats["dark"],
                   want=ed.nout)
    if big["style"] == "gallery":
        out = big["out"]
        by = {}
        for q in wins:
            by.setdefault(q[5], []).append(q)
        lo_all, posts = None, set()
        for k, qs in sorted(by.items()):
            if big["top_plain"] and k == max(by) and k >= 3:           # (the top storey: a plain window band)
                continue
            s0, s1 = min(q[0] for q in qs) - 0.3, max(q[1] for q in qs) + 0.3
            zf = qs[0][2] - big["sp"]                                  # the floor
            if k == 0:
                continue
            lo_all = zf if lo_all is None else lo_all
            s0, s1 = max(s0, 0.0), min(s1, L)
            half = (s1 - s0) / 2
            B.box(P((s0 + s1) / 2, zf - 0.09, out / 2), ed.u * half, ed.nout * (out / 2), Z * 0.09, mats["slab"], skip=((1, -1),))
            if big["rail"] == "parapet":
                B.box(P((s0 + s1) / 2, zf + 0.42, out - 0.04), ed.u * half, ed.nout * 0.05, Z * 0.50, mats["parapet"], skip=())
            else:
                q4 = [P(s0, zf, out - 0.03), P(s1, zf, out - 0.03), P(s1, zf + 1.0, out - 0.03), P(s0, zf + 1.0, out - 0.03)]
                B.face(q4, mats["bars"], want=ed.nout, uv=[(0, 0), (s1 - s0, 0), (s1 - s0, 1), (0, 1)])
                B.box(P((s0 + s1) / 2, zf + 1.02, out - 0.03), ed.u * half, ed.nout * 0.03, Z * 0.025, mats["rail"], skip=())
            n = max(1, int(round((s1 - s0) / big["post"])))
            posts |= {round(s0 + (s1 - s0) * i / n, 2) for i in range(n + 1)} if not posts else set()
            rep["galleries"] = rep.get("galleries", 0) + 1
        if posts and lo_all is not None:
            top_ = max(k for k in by if not (big["top_plain"] and k == max(by) and k >= 3))      # up to the last balcony's
            z1 = by[top_][0][2] - big["sp"] + (0.95 if top_ == max(by) or big["top_plain"] else 0.0)     # parapet
            z0 = lo_all - 0.18 if hidden is not None and hidden(L / 2, lo_all - 1.5) else min(q[2] for q in wins) - big["sp"]
            for s in posts:
                s = min(max(s, 0.08), L - 0.08)
                B.box(P(s, (z0 + z1) / 2, out + 0.03), ed.u * 0.07, ed.nout * 0.07, Z * ((z1 - z0) / 2), mats["rail"],
                      skip=((2, -1),))


def fix_uv(B, faces, mat, ped, big, spans, mw):
    """the pattern's faces: u = modules (mw m wide) along the wall from the building's own cell, v = the storey's
    span"""
    uvl = B.uv
    a = np.asarray(ped.a, float)
    pu, pv = big["phase"]
    for f in faces:
        if f.material_index != mat:
            continue
        zc = sum(lp.vert.co.z for lp in f.loops) / len(f.loops)
        sp = next((s for s in spans if s[0] - 1e-3 <= zc <= s[1] + 1e-3), None)
        if sp is None:
            continue
        z0, z1, k = sp
        row = (k + pv) % NY
        for lp in f.loops:
            co = lp.vert.co
            s = (co.x - a[0]) * ped.u[0] + (co.y - a[1]) * ped.u[1]
            lp[uvl].uv = ((s / mw + pu) / NX, (row + min(max((co.z - z0) / (z1 - z0), 0.0), 1.0)) / NY)


def module_width(L, big):
    return L / max(1, int(round(L / big["mw"])))


def fins(B, ed, big, z0, z1, ops, mat, Z):
    """raster: fins standing out at the module joints (not at the wall's ends), from z0 to z1; over a door they
    start above it -> how many"""
    L = ed.L
    mw = module_width(L, big)
    nm = int(round(L / mw))
    n = 0
    hw, hd = big["fin_w"] / 2, big["fin_d"] / 2
    for m in range(big["fin_every"], nm, big["fin_every"]):
        t = m * mw / L
        lo = z0
        for o in ops:
            if o[0] - hw / L < t < o[1] + hw / L and o[2] < lo + 0.1:
                lo = max(lo, o[3] + 0.15)
        if z1 - lo < 1.0:
            continue
        c = ed.P(t, (lo + z1) / 2, hd)
        B.box(c, ed.u * hw, ed.nout * hd, Z * ((z1 - lo) / 2), mat, skip=((1, -1),))
        n += 1
    return n


def ledges(B, ed, zs, mat, Z, ops=(), d=0.09, h=0.06):
    """a sill ledge along the wall at each z (ribbon windows, car park decks), not across an opening (a door);
    its ends reach round a corner"""
    ext = d / max(ed.L, 1e-6)
    n = 0
    for z in zs:
        segs = [(-ext, 1 + ext)]
        for o in ops:
            if o[2] - 0.1 < z < o[3] + 0.1:
                segs = [q for a, b in segs for q in ((a, min(b, o[0] - 0.05 / ed.L)), (max(a, o[1] + 0.05 / ed.L), b))
                        if q[1] - q[0] > 0.3 / ed.L]
        for a, b in segs:
            a_, b_ = ed.P(a, z, d / 2), ed.P(b, z, d / 2)
            B.box((a_ + b_) / 2 + Z * (h / 2), (b_ - a_) / 2, ed.nout * (d / 2), Z * (h / 2), mat, skip=((1, -1),))
            n += 1
    return n


# ----------------------------------------------------------------------------- the roof

def _inside(px, py, P):
    P = np.asarray(P, float)
    x0, y0 = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    c = ((y0[None] > py[:, None]) != (y1[None] > py[:, None])) & \
        (px[:, None] < (x1 - x0)[None] * (py[:, None] - y0[None]) / np.where(y1 - y0 == 0, 1e-12, y1 - y0)[None] + x0[None])
    return (c.sum(1) % 2) == 1


def _edge_dist(px, py, P):
    P = np.asarray(P, float)
    a, b = P, np.roll(P, -1, 0)
    ab = b - a
    l2 = np.maximum((ab * ab).sum(1), 1e-12)
    X = np.c_[px, py]
    t = np.clip(((X[:, None] - a[None]) * ab[None]).sum(2) / l2[None], 0, 1)
    d = X[:, None] - a[None] - t[..., None] * ab[None]
    return np.sqrt((d * d).sum(2)).min(1)


def _round(r, k=8):
    return [(r * math.cos(2 * math.pi * i / k), r * math.sin(2 * math.pi * i / k)) for i in range(k)]


def skylights(B, big, free, ga, gb, u, v, z_roof, area, levels, mats, Z, rep, rng):
    """daylight from above: a low wide part (1-2 storeys, over 220 m2) gets rows of square domes, a hall a glazed ridge"""
    if not big["sky"] or levels > 2 or area < 220.0 or big["style"] == "deck":
        return
    rows, cols = np.nonzero(free)
    if len(rows) < 60:
        return
    step = float(ga[1] - ga[0]) if len(ga) > 1 else 1.0
    if big["style"] == "shed" and rng.random() < 0.6:                  # glazed ridges across the hall
        n = max(1, int(round(np.ptp(gb[rows]) / 14.0)))
        for i in range(n):
            jb = int(rows.min() + (i + 0.5) / n * np.ptp(rows))
            run = np.nonzero(free[max(jb - 1, 0):jb + 2].all(0))[0]
            if len(run) < 6:
                continue
            br = np.nonzero(np.diff(run) > 1)[0]
            seg = max(np.split(run, br + 1), key=len)
            if len(seg) < 6:
                continue
            a0, a1, b = ga[seg[0]] + 0.5, ga[seg[-1]] - 0.5, gb[jb]
            w, h = 1.3, 0.85
            q = lambda a_, b_, z: np.r_[u * a_ + v * b_, z_roof + z]   # noqa: E731
            for sg in (-1, 1):
                B.face([q(a0, b + sg * w, 0.25), q(a1, b + sg * w, 0.25), q(a1, b, 0.25 + h), q(a0, b, 0.25 + h)], mats["sky"],
                       want=np.r_[v * sg, 1.0])
                B.face([q(a0, b + sg * w, 0.0), q(a1, b + sg * w, 0.0), q(a1, b + sg * w, 0.25), q(a0, b + sg * w, 0.25)],
                       mats["alu"], want=np.r_[v * sg, 0.0])
            for a_, sg in ((a0, -1), (a1, 1)):
                B.face([q(a_, b - w, 0.0), q(a_, b + w, 0.0), q(a_, b + w, 0.25), q(a_, b, 0.25 + h), q(a_, b - w, 0.25)], mats["alu"],
                       want=np.r_[u * sg, 0.0])
            free[max(jb - 2, 0):jb + 3, seg[0]:seg[-1] + 1] = False
            rep["roof_ridges"] = rep.get("roof_ridges", 0) + 1
        return
    pa, pb = float(rng.choice([4.0, 5.0, 6.0])), float(rng.choice([6.0, 7.5, 9.0]))      # rows of domes
    s = float(rng.choice([1.2, 1.5])) / 2
    max_n = int(min(60, area / 28.0))
    n = 0
    for b in np.arange(gb[rows].min() + 2.0, gb[rows].max(), pb):
        for a in np.arange(ga[cols].min() + 2.0, ga[cols].max(), pa):
            ia, ib = int(round((a - ga[0]) / step)), int(round((b - gb[0]) / step))
            if n >= max_n or not free[max(ib - 1, 0):ib + 2, max(ia - 1, 0):ia + 2].all():
                continue
            c = u * a + v * b
            q = lambda x, y, z: np.r_[c + u * x + v * y, z_roof + z]   # noqa: E731
            B.box(np.r_[c, z_roof + 0.16], np.r_[u, 0.0] * s, np.r_[v, 0.0] * s, Z * 0.16, mats["white"], skip=((2, -1), (2, 1)))
            r0 = [q(-s, -s, 0.32), q(s, -s, 0.32), q(s, s, 0.32), q(-s, s, 0.32)]
            top = q(0, 0, 0.32 + 0.45 * s)
            for i in range(4):
                B.face([r0[i], r0[(i + 1) % 4], top], mats["sky"], want=Z)
            free[max(ib - 1, 0):ib + 2, max(ia - 1, 0):ia + 2] = False
            n += 1
    if n:
        rep["skylights"] = rep.get("skylights", 0) + n


def roof_kit(B, Q, z_at, cover, big, levels, mats, Z, rep, wall_m):
    """on a big flat roof: skylights (sky_lights), a lift / stair housing, air-handling units with fans, vents, rows of solar modules -
    kept 1.6 m in from the parapet and off what stands on the roof (another part: cover)"""
    Q = np.asarray(Q, float)
    x, y = Q[:, 0], Q[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    if area < 120.0:
        return
    rng = np.random.default_rng(big["seed"] + len(Q))
    k = max(range(len(Q)), key=lambda i: float(np.hypot(*(Q[(i + 1) % len(Q)] - Q[i]))))
    u = Q[(k + 1) % len(Q)] - Q[k]
    u = u / max(float(np.hypot(*u)), 1e-9)
    v = np.array([-u[1], u[0]])
    A, Bv = Q @ u, Q @ v
    step = 1.0
    ga = np.arange(A.min() + step / 2, A.max(), step)
    gb = np.arange(Bv.min() + step / 2, Bv.max(), step)
    if len(ga) < 3 or len(gb) < 3:
        return
    GA, GB = np.meshgrid(ga, gb)                                       # rows: b, columns: a
    PX = GA * u[0] + GB * v[0]
    PY = GA * u[1] + GB * v[1]
    fx, fy = PX.ravel(), PY.ravel()
    free = _inside(fx, fy, Q) & (_edge_dist(fx, fy, Q) >= 1.6)
    zr = np.full(len(fx), np.nan)
    for i in np.nonzero(free)[0]:
        z = z_at(fx[i], fy[i])
        zr[i] = np.nan if z is None else z
        if z is None:
            free[i] = False
            continue
        if cover is not None:
            zc = cover(fx[i], fy[i])
            if zc is not None and zc > z - 0.3:
                free[i] = False
    free = free.reshape(GA.shape)
    zr = zr.reshape(GA.shape)
    if free.sum() < 12:
        return
    z_roof = float(np.nanmedian(zr[free]))

    def place(w, d, margin):
        """a free rectangle w (along u) x d cells -> (ia, ib) its corner cell or None"""
        nw, nd = int(math.ceil(w / step)), int(math.ceil(d / step))
        mg = int(math.ceil(margin / step))
        cand = np.argwhere(free)
        rng.shuffle(cand)
        for ib, ia in cand[:200]:
            b0, b1, a0, a1 = ib - mg, ib + nd + mg, ia - mg, ia + nw + mg
            if b0 < 0 or a0 < 0 or b1 > free.shape[0] or a1 > free.shape[1]:
                continue
            if free[b0:b1, a0:a1].all():
                free[max(0, b0):b1, max(0, a0):a1] = False
                return ia, ib, nw, nd
        return None

    def box_at(r, h, mat):
        ia, ib, nw, nd = r
        ca, cb = ga[ia] - step / 2 + nw * step / 2, gb[ib] - step / 2 + nd * step / 2
        c = u * ca + v * cb
        cz = z_roof + h / 2
        B.box((c[0], c[1], cz), np.r_[u, 0.0] * (nw * step / 2 - 0.05), np.r_[v, 0.0] * (nd * step / 2 - 0.05),
              Z * (h / 2), mat, skip=((2, -1),))
        return c, nw * step, nd * step
    skylights(B, big, free, ga, gb, u, v, z_roof, area, levels, mats, Z, rep, rng)
    if big["style"] == "slit":
        return                                                         # (a stair tower's roof: bare)
    n_lift = (1 if levels >= 3 else 0) + (1 if area > 2500 and levels >= 3 else 0)
    for _ in range(n_lift):                                            # lift / stair housing (the wall's colour)
        r = place(float(rng.uniform(2.6, 3.6)), float(rng.uniform(3.2, 5.0)), 0.6)
        if r is not None:
            box_at(r, float(rng.uniform(2.5, 3.1)), wall_m)
            rep["roof_housing"] = rep.get("roof_housing", 0) + 1
    n_ahu = int(np.clip(area / 320.0, 1, 7) * rng.uniform(0.6, 1.0))
    for _ in range(max(1, n_ahu)):                                     # air-handling units with fans on top
        long_ = float(rng.uniform(2.4, 6.0))
        r = place(*((long_, float(rng.uniform(1.4, 2.2))) if rng.random() < 0.6 else
                    (float(rng.uniform(1.4, 2.2)), long_)), 0.8)
        if r is None:
            continue
        h = float(rng.uniform(1.3, 2.1))
        c, w, d = box_at(r, h, mats["alu"])
        nf = 1 if max(w, d) < 3.5 else 2
        for j in range(nf):
            s = (j + 0.5) / nf - 0.5
            off = (u * w * s) if w >= d else (v * d * s)
            p = np.array([c[0] + off[0], c[1] + off[1], z_roof + h])
            B.tube(p, p + Z * 0.14, _round(min(w, d) * 0.28), mats["alu_dark"], caps=True)
        rep["roof_units"] = rep.get("roof_units", 0) + 1
    for _ in range(int(area / 450.0)):                                 # vents / skylight boxes
        r = place(float(rng.uniform(0.7, 1.2)), float(rng.uniform(0.7, 1.2)), 0.5)
        if r is not None:
            box_at(r, float(rng.uniform(0.4, 0.9)), mats["alu"])
    if big["pv"] and area >= 200.0:                                    # solar rows facing south (tilt 12 deg)
        south = -1.0 if v[1] > 0 else 1.0                              # the side of the row that is low: +-v
        tilt = math.radians(12.0)
        dh, rise = 1.70 * math.cos(tilt), 1.70 * math.sin(tilt)
        nb = int(math.ceil(dh / step))
        rows_ = 0
        ib = 0
        while ib + nb <= free.shape[0]:
            band = free[ib:ib + nb].all(0)
            ia = 0
            while ia < len(band):
                if not band[ia]:
                    ia += 1
                    continue
                ja = ia
                while ja + 1 < len(band) and band[ja + 1]:
                    ja += 1
                L = (ja - ia + 1) * step
                ncol = int((L - 0.2) / 1.04)
                if ncol >= 3:
                    a0 = ga[ia] - step / 2 + (L - ncol * 1.04) / 2
                    a1 = a0 + ncol * 1.04
                    b_lo, b_hi = gb[ib] - step / 2, gb[ib] - step / 2 + dh
                    if south > 0:                                      # the low edge on the south side
                        b_lo, b_hi = b_hi, b_lo
                    z0, z1 = z_roof + 0.25, z_roof + 0.25 + rise
                    q = [np.r_[u * a0 + v * b_lo, z0], np.r_[u * a1 + v * b_lo, z0],
                         np.r_[u * a1 + v * b_hi, z1], np.r_[u * a0 + v * b_hi, z1]]
                    B.face(q, mats["pv"], want=Z, uv=[(0, 0), (ncol, 0), (ncol, 1), (0, 1)])
                    free[ib:ib + nb, ia:ja + 1] = False
                    rep["pv_modules"] = rep.get("pv_modules", 0) + ncol
                    rows_ += 1
                ia = ja + 1
            ib += nb + 1                                               # a row of 1.7 m, a gap of 1 m
        if rows_:
            rep["pv_rows"] = rep.get("pv_rows", 0) + rows_


# ----------------------------------------------------------------------------- textures (one shared per style)

def _glass(rgb, rm, x0, x1, y0, y1, rng, blinds=True, dark=1.0):
    """a pane between pixel columns x0:x1, rows y0:y1 (rows from the bottom): dark glass, the sky brighter at the
    top, a faint reflection streak; behind it blinds / curtains / the room"""
    h, w = y1 - y0, x1 - x0
    if h < 2 or w < 2:
        return
    yy = (np.arange(h)[:, None] + 0.5) / h
    xx = (np.arange(w)[None, :] + 0.5) / w
    base = np.array([0.11, 0.13, 0.16]) * rng.uniform(0.85, 1.15) * dark
    col = base[None, None, :] + (0.10 * yy ** 1.5)[..., None] * np.array([0.8, 0.9, 1.0])[None, None, :]
    streak = np.exp(-((xx - yy * 0.6 - rng.uniform(-0.3, 0.5)) ** 2) / 0.01) * 0.04
    col = col + streak[..., None]
    r_ = np.full((h, w), 0.05)
    m_ = np.full((h, w), 0.25)
    if blinds:
        k = rng.random()
        if k < 0.46:                                                   # venetian blinds from the top
            fr = rng.uniform(0.15, 0.75) if rng.random() < 0.8 else 1.0
            down = yy[:, 0] > 1 - fr
            tone = rng.uniform(0.62, 0.82)
            slat = ((np.arange(h) % 3) == 0)[:, None]
            bl = np.where(slat, tone * 0.8, tone)                         # (h, 1)
            sel = np.broadcast_to(down[:, None], (h, w))
            col = np.where(sel[..., None], bl[..., None] * np.array([1.0, 1.0, 0.98]), col)
            r_ = np.where(sel, 0.6, r_)
            m_ = np.where(sel, 0.0, m_)
        elif k < 0.60:                                                 # curtains at the sides
            cw = rng.uniform(0.15, 0.3)
            side = (xx < cw) | (xx > 1 - cw)
            ccol = np.array(rng.choice([(0.70, 0.66, 0.58), (0.78, 0.77, 0.74), (0.55, 0.45, 0.38)]))
            fold = 0.85 + 0.15 * np.sin(xx * 60.0)
            sel = np.broadcast_to(side, (h, w))
            col = np.where(sel[..., None], (ccol[None, None, :] * fold[..., None]), col)
            r_ = np.where(sel, 0.8, r_)
            m_ = np.where(sel, 0.0, m_)
        elif k < 0.70:                                                 # a lit room / a light ceiling
            ceil = yy > 0.82
            sel = np.broadcast_to(ceil, (h, w))
            col = np.where(sel[..., None], col + 0.08, col)
    rgb[y0:y1, x0:x1] = np.clip(col, 0, 1)
    rm[y0:y1, x0:x1, 1] = r_
    rm[y0:y1, x0:x1, 2] = m_


def _cells(fn, seed):
    rgb = np.full((NY * CH, NX * CW, 3), 0.5)
    alpha = np.ones((NY * CH, NX * CW))
    rm = np.ones((NY * CH, NX * CW, 3))
    rm[..., 1], rm[..., 2] = 0.85, 0.0
    rng = np.random.default_rng(seed)
    for j in range(NY):
        for i in range(NX):
            sl = (slice(j * CH, (j + 1) * CH), slice(i * CW, (i + 1) * CW))
            fn(rgb[sl], alpha[sl], rm[sl], rng, i, j)
    return rgb, alpha, rm


def _noise(shape, rng, amp):
    return (rng.random(shape) - 0.5) * 2 * amp


def tex_ribbon(rgb, al, rm, rng, i, j):
    """a module of the window band: frame (tinted: the frame colour) round the pane, an opening sash in some"""
    rgb[:] = 0.5
    rm[..., 1], rm[..., 2] = 0.35, 0.6
    fw = 3
    _glass(rgb, rm, fw, CW - fw, fw + 1, CH - fw, rng)
    al[:] = 0.0
    al[:, :fw] = al[:, CW - fw:] = 1.0
    al[:fw + 1, :] = al[CH - fw:, :] = 1.0
    rgb[al > 0.5] = 0.5
    rgb[:, :1] = rgb[:, CW - 1:] = 0.36                               # the joint between two mullions
    if rng.random() < 0.35:                                            # an opening sash: a frame inset
        for (y0, y1, x0, x1) in ((fw + 4, fw + 6, fw + 3, CW - fw - 3), (CH - fw - 6, CH - fw - 4, fw + 3, CW - fw - 3)):
            rgb[y0:y1, x0:x1], al[y0:y1, x0:x1] = 0.46, 1.0
        for x0 in (fw + 3, CW - fw - 5):
            rgb[fw + 4:CH - fw - 4, x0:x0 + 2], al[fw + 4:CH - fw - 4, x0:x0 + 2] = 0.46, 1.0
    rm[al > 0.5, 1], rm[al > 0.5, 2] = 0.35, 0.6


def tex_raster(rgb, al, rm, rng, i, j):
    """between two fins: a panel at the bottom (tinted: the spandrel colour), the window over it (dark frames)"""
    pan = int(CH * 0.30)
    al[:] = 0.0
    rgb[:pan] = 0.5 + _noise((pan, CW, 1), rng, 0.008)
    al[:pan] = 1.0
    rgb[pan - 2:pan] = 0.40
    rm[:pan, :, 1], rm[:pan, :, 2] = 0.45, 0.35
    fr = np.array([0.17, 0.18, 0.19])
    rgb[pan:, :] = fr
    rm[pan:, :, 1], rm[pan:, :, 2] = 0.4, 0.5
    _glass(rgb, rm, 3, CW - 3, pan + 3, CH - 4, rng)
    if rng.random() < 0.5:                                             # a sash: the frame down the middle
        rgb[pan + 3:CH - 4, CW // 2 - 1:CW // 2 + 1] = fr


def _tex_punched(dark):
    def fn(rgb, al, rm, rng, i, j):
        """the wall (tinted) with a window: reveal in shade, a metal sill, two casements and a top light"""
        rgb[:] = 0.5 + _noise((CH, CW, 1), rng, 0.012)
        al[:] = 1.0
        rm[..., 1], rm[..., 2] = 0.9, 0.0
        x0, x1 = int(CW * 0.24), int(CW * 0.76)
        y0, y1 = int(CH * 0.27), int(CH * 0.81)
        rgb[y0:y1, x0:x1] = 0.5 * 0.74                                 # the reveal (wall colour, darker)
        rgb[y1 - 5:y1, x0:x1] = 0.5 * 0.5                              # its top in shade
        rgb[y0:y1, x0:x0 + 3] = 0.5 * 0.6
        rgb[y0:y1, x1 - 2:x1] = 0.5 * 0.88
        fc = np.array([0.22, 0.23, 0.25]) if dark else np.array([0.86, 0.86, 0.84])
        fx0, fx1, fy0, fy1 = x0 + 3, x1 - 2, y0 + 1, y1 - 5
        rgb[fy0:fy1, fx0:fx1] = fc
        al[fy0:fy1, fx0:fx1] = 0.0
        rm[fy0:fy1, fx0:fx1, 1], rm[fy0:fy1, fx0:fx1, 2] = 0.4, 0.2 if dark else 0.0
        tl = fy0 + int((fy1 - fy0) * 0.74)
        _glass(rgb, rm, fx0 + 2, fx1 - 2, fy0 + 2, tl - 1, rng)
        _glass(rgb, rm, fx0 + 2, fx1 - 2, tl + 1, fy1 - 2, rng, blinds=False)
        mid = (fx0 + fx1) // 2
        rgb[fy0:tl, mid - 1:mid + 1] = fc                              # two casements
        rgb[y0 - 3:y0, x0 - 2:x1 + 2] = (0.70, 0.71, 0.72)             # the sill (aluminium)
        al[y0 - 3:y0, x0 - 2:x1 + 2] = 0.0
        rm[y0 - 3:y0, x0 - 2:x1 + 2, 1], rm[y0 - 3:y0, x0 - 2:x1 + 2, 2] = 0.4, 0.6
        rgb[y0 - 5:y0 - 3, x0 - 2:x1 + 2] = 0.5 * 0.72                 # its shadow on the wall
    return fn


def tex_panels(rgb, al, rm, rng, i, j):
    """closed cladding: two panels a module wide, two a storey high, joints darker (all tinted)"""
    al[:] = 1.0
    rm[..., 1], rm[..., 2] = 0.55, 0.2
    hh = CH // 2
    for py in range(2):
        for px in range(2):
            y0, x0 = py * hh, px * (CW // 2)
            k = rng.uniform(0.93, 1.06)
            grad = (1.0 - 0.025 * (np.arange(hh) / hh))[:, None, None]
            rgb[y0:y0 + hh, x0:x0 + CW // 2] = 0.5 * k * grad + _noise((hh, CW // 2, 1), rng, 0.006)
    rgb[:, :2] = rgb[:, CW // 2 - 1:CW // 2 + 1] = 0.5 * 0.42           # the joints
    rgb[:2, :] = rgb[hh - 1:hh + 1, :] = 0.5 * 0.42
    rm[:, :2, 1] = rm[:2, :, 1] = 0.8


def tex_deck(rgb, al, rm, rng, i, j):
    """the open strip of a car park deck: the dark deck, the ceiling lit over it, a column every second module,
    the roofs of parked cars over the parapet"""
    al[:] = 0.0
    yy = (np.arange(CH) + 0.5)[:, None] / CH
    rgb[:] = (0.06 + 0.12 * np.clip((yy - 0.6) / 0.4, 0, 1) ** 2)[..., None] * np.ones((1, CW, 3))
    rm[..., 1], rm[..., 2] = 0.9, 0.0
    if i % 2 == 0:                                                     # a lamp on the ceiling
        x0 = int(rng.uniform(0.2, 0.6) * CW)
        rgb[CH - 9:CH - 6, x0:x0 + 18] = 0.92
    if rng.random() < 0.6:                                             # a car
        c = np.array(rng.choice([(0.85, 0.85, 0.84), (0.10, 0.10, 0.11), (0.55, 0.56, 0.58), (0.45, 0.08, 0.07),
                                 (0.12, 0.20, 0.38), (0.30, 0.31, 0.33)]))
        x0 = int(rng.uniform(0.05, 0.25) * CW)
        x1 = int(x0 + rng.uniform(0.6, 0.85) * CW)
        x1 = min(x1, CW - 2)
        top = int(CH * rng.uniform(0.18, 0.28))
        rgb[:top, x0:x1] = c
        rgb[top - 4:top, x0 + 4:x1 - 4] = c * 1.1
        rgb[max(0, top - 14):top - 4, x0 + 6:x1 - 6] = (0.08, 0.09, 0.11)   # its windows
        rm[:top, x0:x1, 1], rm[:top, x0:x1, 2] = 0.3, 0.3
    if i % 2 == 0:                                                     # a column
        rgb[:, :5] = (0.48, 0.48, 0.46)
        rm[:, :5, 1] = 0.9


def tex_win(rgb, al, rm, rng, i, j):
    """a window set into the wall: frame (tinted) round two casements, or one with a top light; its glass, blinds"""
    rgb[:] = 0.5
    al[:] = 1.0
    rm[..., 1], rm[..., 2] = 0.4, 0.2
    fw = 4
    two = rng.random() < 0.6
    tl = int(CH * 0.76) if not two or rng.random() < 0.3 else CH - fw
    mid = CW // 2
    for x0, x1 in (((fw, mid - 2), (mid + 2, CW - fw)) if two else ((fw, CW - fw),)):
        k = rng.bit_generator.state                                    # both casements: the same blinds
        _glass(rgb, rm, x0, x1, fw, tl - (0 if tl == CH - fw else 2), rng)
        if two and x0 == fw:
            rng.bit_generator.state = k
        al[fw:tl - (0 if tl == CH - fw else 2), x0:x1] = 0.0
    if tl < CH - fw:
        _glass(rgb, rm, fw, CW - fw, tl + 2, CH - fw, rng, blinds=False)
        al[tl + 2:CH - fw, fw:CW - fw] = 0.0
    rgb[:2], rgb[:, :1], rgb[:, CW - 1:] = 0.36, 0.40, 0.40


def tex_slit(rgb, al, rm, rng, i, j):
    """a glazed strip up a stair tower: panes between slim frames, a landing behind every second one"""
    rgb[:] = 0.5
    al[:] = 1.0
    rm[..., 1], rm[..., 2] = 0.4, 0.5
    _glass(rgb, rm, 4, CW - 4, 3, CH - 3, rng, blinds=False, dark=0.9)
    al[3:CH - 3, 4:CW - 4] = 0.0
    if j % 2 == 0:
        rgb[CH // 2 - 8:CH // 2 + 6, 4:CW - 4] = (0.42, 0.42, 0.41)


TEX = {"win": tex_win, "slit": tex_slit, "ribbon": tex_ribbon, "raster": tex_raster, "punched": _tex_punched(False), "punched_dark": _tex_punched(True),
       "panels": tex_panels, "deck": tex_deck}


# ----------------------------------------------------------------------------- churches (2026-12-22)

CHURCHES = ("church", "cathedral", "chapel", "monastery_church", "basilica")


def is_church(f):
    """a church (OSM building / name, use profile landmark): tall arched windows, no house windows, roof windows ..."""
    t = f.get("tags") or {}
    n = (t.get("name") or "").lower()
    return (f.get("use") or {}).get("kind") == "landmark" and \
        ((t.get("building") or "").lower() in CHURCHES or "kirche" in n or "kapelle" in n or n.startswith(("st. ", "sankt ", "hoher dom")))


def church_windows(seed, L, H, z0, tower, over, pitched_gable):
    """a church wall of length L and height H over z0 -> ([(s, width, z_lo, z_hi)] arched windows, [s] buttresses)
    tower: belfry openings at the top, slits under them; over: a wall over a lower roof (clerestory)"""
    rng = np.random.default_rng(seed)
    if L < 2.2 or H < 2.6:
        return [], []
    if tower:
        out = []
        w = min(1.5, 0.2 * L)
        h = min(3.6, 0.22 * H)
        if H > 12:
            n = 2 if L > 5.5 else 1
            out += [(L * (i + 0.5) / n if n == 1 else L / 2 + (i - 0.5) * 1.7 * w, w, z0 + H - h - 1.6, z0 + H - 1.6) for i in range(n)]
        for z in np.arange(z0 + 5.0, z0 + H - h - 5.0, 6.5):
            out.append((L / 2, 0.55, z, z + 1.5))
        return out, []
    if over:
        h = min(4.5, 0.58 * H)
        w = float(np.clip(0.5 * h, 0.8, 1.8))
        sill = 0.24 * H
    else:
        w = float(np.clip(0.15 * H, 0.9, 2.6))
        h = float(np.clip(0.52 * H, 1.6, 11.0))
        sill = float(np.clip(0.24 * H, 1.3, 4.5))
    if pitched_gable and L > 6.0:                                      # the gable: one large window, two beside it
        out = [(L / 2, min(1.6 * w, 4.4), z0 + sill, z0 + min(sill + 1.15 * h, H - 0.8))]
        if L > 13.0:
            out += [(L * k, w, z0 + sill, z0 + min(sill + h, H - 0.8)) for k in (0.2, 0.8)]
        return out, []
    mod = max(4.2, 2.5 * w)
    n = max(1, int((L - 1.0) / mod))
    st = (L - 1.0) / n
    xs = [0.5 + (i + 0.5) * st for i in range(n)]
    but = [0.5 + i * st for i in range(n + 1)] if H > 7.5 and n >= 2 and not over and rng.random() < 0.8 else []
    return [(x, w, z0 + sill, z0 + min(sill + h, H - 0.7)) for x in xs], but


def tex_church():
    """8 arched windows side by side (128 x 512 px each): 0-3 pointed (Gothic: mullions, tracery), 4-7 round (Romanesque):
    the wall round the arch (tinted), its frame, leaded glass"""
    cw, ch, n = 128, 512, 8
    rgb, al = np.full((ch, cw * n, 3), 0.5), np.ones((ch, cw * n))
    rm = np.ones((ch, cw * n, 3))
    rm[..., 1], rm[..., 2] = 0.9, 0.0
    rng = np.random.default_rng(77)
    y, x = np.mgrid[0:ch, 0:cw]
    X, Y = (x + 0.5) / cw - 0.5, (y + 0.5) / cw                        # in window widths
    top = ch / cw
    for k in range(n):
        gothic = k < 4

        def inside(m):
            """in the opening, m (window widths) from its edge"""
            r = 0.5 - m
            if gothic:                                                 # two arcs of radius ~ the width
                R = 1.0 - m
                ys = top - 0.90
                arch = (np.hypot(X - 0.5, Y - ys) < R) & (np.hypot(X + 0.5, Y - ys) < R)
            else:
                ys = top - 0.52
                arch = np.hypot(X, Y - ys) < r
            return np.where(Y > ys, arch, np.abs(X) < r) & (Y > m)
        op, gl = inside(0.03), inside(0.13)
        c = np.full((ch, cw, 3), 0.5)
        frame = op & ~gl
        c[frame] = 0.62                                                # dressed stone, its left side and arch in shade
        c[frame & (X < 0) & (Y < top - 0.5)] = 0.40
        c[frame & (Y > top - 0.6)] = 0.46
        base = np.array([0.10, 0.12, 0.15]) * rng.uniform(0.85, 1.15)
        g = base + 0.05 * rng.random((ch, cw, 1)) * np.array([1.0, 1.0, 1.1])
        dia = (((X * 9 + Y * 9) % 1.0) < 0.10) | (((X * 9 - Y * 9) % 1.0) < 0.10)      # the leads
        g = np.where(dia[..., None], 0.05, g)
        tone = rng.random((int(top * 5) + 2, 5))[(Y * 5).astype(int), np.clip(((X + 0.5) * 5).astype(int), 0, 4)]
        g = g + np.where(tone > 0.75, 0.05, 0.0)[..., None] * np.array([0.6, 0.8, 1.2])
        mull = np.zeros((ch, cw), bool)
        if gothic:
            nm = 1 if k % 2 else 2
            for i in range(nm):
                mull |= (np.abs(X - (i + 1) / (nm + 1) * 0.8 + 0.4) < 0.025) & (Y < top - 0.62)
            rr = np.hypot(X, Y - (top - 0.55))
            mull |= (np.abs(rr - 0.17) < 0.025) | ((np.abs(X) < 0.018) & (rr < 0.17)) | ((np.abs(Y - top + 0.55) < 0.018) & (rr < 0.17))
        mull |= (Y % 0.8 < 0.02)                                       # saddle bars
        g = np.where(mull[..., None], 0.42, g)
        c[gl] = g[gl]
        s = slice(k * cw, (k + 1) * cw)
        rgb[:, s] = c
        al[:, s] = np.where(op, np.where(frame, 1.0, 0.0), 1.0)
        rm[:, s, 1] = np.where(gl, 0.25, 0.9)
    return rgb, al, rm


def put_church(B, ed, wins, buttress, seed, gothic, mat, wall_mat, Z, z_foot, H, rep):
    """the arched windows (flush quads: two triangles each) and buttresses of one wall"""
    r = np.random.default_rng(seed)
    k = int(r.integers(4)) + (0 if gothic else 4)
    L = ed.L
    for s, w, z0, z1 in wins:
        if z1 - z0 < 0.8:
            continue
        v0 = max(0.0, 1.0 - (z1 - z0) / (4.0 * w))                     # (the texture is 4 widths high: cut off below)
        a, b = (s - w / 2) / L, (s + w / 2) / L
        B.face([ed.P(a, z0, 0.02), ed.P(b, z0, 0.02), ed.P(b, z1, 0.02), ed.P(a, z1, 0.02)], mat, want=ed.nout,
               uv=[(k / 8, v0), ((k + 1) / 8, v0), ((k + 1) / 8, 1.0), (k / 8, 1.0)])
        rep["church_windows"] = rep.get("church_windows", 0) + 1
    for s in buttress:
        s = min(max(s, 0.4), L - 0.4)
        h = 0.72 * H
        B.box(ed.P(s / L, z_foot + h / 2, 0.4), ed.u * 0.38, ed.nout * 0.42, Z * (h / 2), wall_mat, skip=((1, -1), (2, -1)))
        rep["buttresses"] = rep.get("buttresses", 0) + 1


def texture(name):
    """(rgba, rm) of a style's cells: rgba = colour (sRGB) + alpha (1: multiplied by the tint), rm: G roughness,
    B metal"""
    base = name.split("_")[0]
    rgb, al, rm = tex_church() if name == "church" else _cells(TEX[name], 1000 + (STYLES.index(base) if base in STYLES else 20 + len(base)) * 17 + ("dark" in name))
    rgba = np.concatenate([np.clip(rgb, 0, 1), al[..., None]], -1).astype(np.float32)
    return rgba, np.clip(rm, 0, 1).astype(np.float32)


def material(name):
    """the shared material of a style ("punched_dark": punched with dark frames)"""
    import garages as g
    mname = f"bigfacade_{name}"
    m = bpy.data.materials.get(mname)
    if m is not None:
        return m
    rgba, rm = texture(name)
    img = g._rgba_packed(f"bigfacade_{name}", rgba)
    img.colorspace_settings.name = "sRGB"
    rimg = bpy.data.images.get(f"bigfacade_{name}_rm")
    if rimg is None:
        h, w = rm.shape[:2]
        rimg = bpy.data.images.new(f"bigfacade_{name}_rm", w, h, alpha=False)
        rimg.colorspace_settings.name = "Non-Color"
        px = np.ones((h, w, 4), np.float32)
        px[..., :3] = rm
        rimg.pixels.foreach_set(px.ravel())
        rimg.pack()
    m = bpy.data.materials.new(mname)
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    m["kind"], m["shared"] = "bigfacade", 1
    nt = m.node_tree
    bsdf = next(nd for nd in nt.nodes if nd.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.location = (-1150, 300)
    nt.links.new(g.tint_nodes(nt, tex.outputs["Color"], tex.outputs["Alpha"]), bsdf.inputs["Base Color"])
    rt = nt.nodes.new("ShaderNodeTexImage")
    rt.image = rimg
    rt.location = (-900, -150)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-600, -150)
    nt.links.new(rt.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    m.diffuse_color = (0.45, 0.46, 0.48, 1.0)
    return m


def style_key(big):
    return {"gallery": "ribbon", "punched": "win", "loggia": "win", "shed": "ribbon"}.get(big["style"], big["style"])


def tint_of(big, wall):
    """the colour the texture's solid parts take: ribbon - the frames, raster - the panels, punched / panels - the
    wall, deck - (columns are the texture's own)"""
    st = big["style"]
    if st in HOLES:
        return big["frame"]
    if st == "raster":
        return big["spandrel"] if big["spandrel"] is not None else wall
    return wall
