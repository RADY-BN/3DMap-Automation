"""big buildings (2026-12-18): offices, hotels, department stores, big shops, public buildings and car parks with a
flat roof get a facade the way such buildings are built, not house windows:

    ribbon     window bands (Fensterband): a spandrel of the building's own wall at each floor, a glazed strip with
               mullions every 1.25-1.5 m, a metal sill ledge (offices, shops, schools of the 1960s-2000s)
    raster     a grid (Rasterfassade): concrete fins standing out every module (geometry), a floor band at each
               slab, tall windows with a panel under each (the 1970s hotel / office tower)
    punched    regular office windows in the wall (Lochfassade): 2.3-2.9 m modules, a window with reveal, sill,
               two casements and a top light (offices, public buildings, hotels)
    panels     closed panel cladding (department stores: the floors above the shop are sales floors, no windows):
               1.8-2.6 m panels with joints, each a little lighter or darker
    deck       a car park: a concrete parapet at each deck, the open strip over it (columns, ceiling lights, car roofs)
and on the flat roof: a higher parapet with a metal coping, a lift / stair housing, air-handling units with fans,
vents, rows of solar modules (by era), sometimes a green roof.

Which buildings: use profile (use_profile.py) office / retail / department_store / hotel / public / parking, not a
church, tower, castle ... or a historic / heritage building (glass.py's lists), and big (is_big: 800-1000 m2, or
250-450 m2 and 7.5-9 m high by use, or a 20 m tower; a narrow shop house keeps its house windows). Only parts with a
flat roof (a pitched roof keeps the house facade). A glass building
(glass.py "all") stays glass; on a curved glass facade the straight walls get this.
The style is drawn by use and era (census Zensus era, OSM start_date); areas/<area>/area.json can set it:
    "facade": {"way/123": "raster", "osm:way/456": "punched"}   (a building, or one of its parts by id)
    "not_big": ["way/789"]                                       (keeps house windows)

The texture: ONE shared material per style (like the other house materials): an 8 x 4 cell image (8 modules x 4
storeys, every cell its own blinds / curtains / interior), the solid parts multiplied by the building's tint colour
(alpha = 1), glass, frames, sills keep their own colour (alpha = 0); a second image holds roughness (G) and metal
(B). Each building starts at its own cell, so neighbours differ. Windows are texture: far fewer triangles than
the house windows (each a frame, reveal and sill of its own).
"""
import math

import numpy as np

try:
    import bpy
except ImportError:                                                    # (decide works without Blender)
    bpy = None

import glass as glassmod

BIG_USES = ("office", "retail", "department_store", "hotel", "public", "parking")
STYLES = ("ribbon", "raster", "punched", "panels", "deck")
NX, NY = 8, 4                                   # texture cells: 8 modules x 4 storeys
CW, CH = 64, 128                                # pixels a cell
# big enough (is_big): (m2 on its own, m2 with the height, that height) by use; a tower: 20 m (and 150 m2)
SIZE = {"department_store": (800.0, 250.0, 7.5), "hotel": (800.0, 250.0, 7.5), "parking": (800.0, 250.0, 5.5),
        "office": (800.0, 300.0, 9.0), "retail": (1000.0, 450.0, 9.0), "public": (1000.0, 450.0, 9.0)}
BIG_TOWER = 20.0
MODULE = {"ribbon": (1.25, 1.5), "raster": (1.35, 1.8), "punched": (2.3, 2.9), "panels": (1.8, 2.6), "deck": (2.4, 2.6)}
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
    "public": {"postwar": [("punched", 50), ("ribbon", 35), ("raster", 15)],
               "late": [("punched", 45), ("ribbon", 45), ("raster", 10)],
               "modern": [("ribbon", 50), ("punched", 45), ("raster", 5)]},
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


def decide(f, part, cfg, style, seed=0, seen=None):
    """the facade of one part of a big building -> dict (style, sizes, colours, roof) or None.
    The colours and the roof kit are the building's, the style and module its parts' of one use (all LoD2 parts
    of a building alike); a tower on a shop (a part on the roof, an OSM part tagged hotel / office) can differ
    seen (2026-12-22, mesh_walls.plan): the facade on the NRW 3D mesh - window bands and grids of glass only where it is
    that dark; a mostly solid wall gets single windows (punched), its fields the wall's colour"""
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
    forced = (cfg.get("facade") or {}).get(part.get("id")) or (cfg.get("facade") or {}).get(osm)
    if isinstance(forced, dict):
        forced = forced.get("style")
    tall = (max((z for q in part.get("roofs", []) for _, _, z in q), default=0.0) - float(f.get("z_ground") or
                                                                                    part.get("zg", 0.0))) >= TOWER_H
    st = forced if forced in STYLES else wpick(TOWER if tall and use != "parking" else WEIGHTS[use][era], rp)
    frame = wpick(FRAMES[era], rb)
    spandrel = wpick(SPANDREL, rb)
    why = ""
    if seen is not None and seen.get("glass") is not None:
        gl, rows = seen["glass"], seen.get("rows") or 0.0
        if forced not in STYLES and ((st == "ribbon" and gl < 0.38 and rows < 0.75) or
                                     (st == "raster" and gl < 0.30 and rows < 0.60)):
            st, why = "punched", f"; 3D model: {gl:.0%} glass"
        elif forced not in STYLES and st == "deck" and gl < 0.25 and rows < 0.40:
            st, why = "panels", f"; 3D model: closed ({gl:.0%} dark)"     # a closed car park
        if seen.get("kind") == "render":
            spandrel = None                                            # (the fields between the fins: the wall's colour)
            if frame == (0.33, 0.26, 0.19):
                frame = (0.22, 0.23, 0.25)
    d = {"style": st, "use": use, "era": era, "why": f"{use}, {era}" + (" (area.json)" if forced in STYLES else "") + why,
         "mw": float(rp.uniform(*MODULE[st])), "phase": (int(rp.integers(NX)), int(rp.integers(NY))),
         "frame": frame, "spandrel": spandrel, "coping": float(rb.uniform(0.28, 0.42)),
         "coping_c": wpick(COPING, rb),
         "sp": float(rp.uniform(0.9, 1.15)), "lt": float(rp.uniform(0.3, 0.5)),            # ribbon
         "slab": float(rp.uniform(0.22, 0.35)), "fin_w": float(rp.uniform(0.2, 0.32)),     # raster
         "fin_d": float(rp.uniform(0.28, 0.45)), "fin_every": 1 if rp.random() < 0.7 else 2,
         "parapet": float(rp.uniform(1.0, 1.15)), "deck_slab": float(rp.uniform(0.3, 0.4)),   # deck
         "punched_dark": bool(rb.random() < (0.55 if era == "modern" else 0.35)),
         "pv": bool(rb.random() < P_PV[era]), "green": bool(rb.random() < P_GREEN[era]),
         "seed": int(rb.integers(1 << 30))}
    return d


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
    """the pattern from storey kb up: [(z0, z1, "band" | "tex" | "attic" | "cop")] and the texture spans
    [(z0, z1, storey)] (a face's v runs over its span)"""
    st = big["style"]
    z_cop = z_wall_top - big["coping"]
    zones, spans, z_end = [], [], floors[kb] if kb < len(floors) else z_cop
    for k in range(kb, len(floors)):
        z0, h = floors[k], hk[k]
        z1 = min(z0 + h, z_cop)
        if z1 - z0 < 1.2:
            break
        if st == "ribbon" or st == "deck":
            lo, hi = (big["sp"], big["lt"]) if st == "ribbon" else (big["parapet"], big["deck_slab"])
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
    if z_cop > z_end + 0.02:
        zones.append((z_end, z_cop, "attic"))
    zones.append((max(z_cop, z_end), 1e9, "cop"))
    return zones, spans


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


def roof_kit(B, Q, z_at, cover, big, levels, mats, Z, rep, wall_m):
    """on a big flat roof: a lift / stair housing, air-handling units with fans, vents, rows of solar modules -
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
        if k < 0.38:                                                   # venetian blinds from the top
            fr = rng.uniform(0.15, 0.75) if rng.random() < 0.8 else 1.0
            down = yy[:, 0] > 1 - fr
            tone = rng.uniform(0.62, 0.82)
            slat = ((np.arange(h) % 3) == 0)[:, None]
            bl = np.where(slat, tone * 0.8, tone)                         # (h, 1)
            sel = np.broadcast_to(down[:, None], (h, w))
            col = np.where(sel[..., None], bl[..., None] * np.array([1.0, 1.0, 0.98]), col)
            r_ = np.where(sel, 0.6, r_)
            m_ = np.where(sel, 0.0, m_)
        elif k < 0.52:                                                 # curtains at the sides
            cw = rng.uniform(0.15, 0.3)
            side = (xx < cw) | (xx > 1 - cw)
            ccol = np.array(rng.choice([(0.70, 0.66, 0.58), (0.78, 0.77, 0.74), (0.55, 0.45, 0.38)]))
            fold = 0.85 + 0.15 * np.sin(xx * 60.0)
            sel = np.broadcast_to(side, (h, w))
            col = np.where(sel[..., None], (ccol[None, None, :] * fold[..., None]), col)
            r_ = np.where(sel, 0.8, r_)
            m_ = np.where(sel, 0.0, m_)
        elif k < 0.62:                                                 # a lit room / a light ceiling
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


TEX = {"ribbon": tex_ribbon, "raster": tex_raster, "punched": _tex_punched(False), "punched_dark": _tex_punched(True),
       "panels": tex_panels, "deck": tex_deck}


def texture(name):
    """(rgba, rm) of a style's cells: rgba = colour (sRGB) + alpha (1: multiplied by the tint), rm: G roughness,
    B metal"""
    rgb, al, rm = _cells(TEX[name], 1000 + STYLES.index(name.split("_")[0]) * 17 + ("dark" in name))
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
    return "punched_dark" if big["style"] == "punched" and big["punched_dark"] else big["style"]


def tint_of(big, wall):
    """the colour the texture's solid parts take: ribbon - the frames, raster - the panels, punched / panels - the
    wall, deck - (columns are the texture's own)"""
    st = big["style"]
    if st == "ribbon":
        return big["frame"]
    if st == "raster":
        return big["spandrel"] if big["spandrel"] is not None else wall
    return wall
