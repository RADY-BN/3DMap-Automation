r"""
house.py - a house built from its measured shape and German building rules (no photo, no AI model): the NRW LoD2
building (footprint, walls, roof faces from airborne laser scanning) plus OSM (storeys, roof storeys, entrance)
and the street, dressed the way houses in Paderborn are built:

    walls      render (fine, rough or smooth) or clinker - or render with a clinker ground floor, a slate / wood /
               brick clad gable, render bands at the floors, window surrounds; a plinth (render, clinker,
               concrete); ground floor raised 45 cm
    windows    the house's own set: width, height, 1-3 casements, top light, glazing bars, frame colour (white,
               brown, anthracite), curtains / blinds; floor-to-ceiling on the garden side (modern); roller
               shutters (some down), a shutter box on the wall or folding shutters; a slot grid per wall; no
               windows on walls shared with a neighbour
    entrance   door (modern, wood, glass; with a side light or a top light), canopy (flat metal, glass, a small
               tiled roof, concrete slab, none), steps (concrete, clinker), lamp, letterbox
    garden     terrace at the garden door (concrete slabs, pavers, clinker, decking) with an awning, a glass roof
               or a pergola; privacy screens between row houses; balconies (cantilevered or on posts; railing of
               glass, bars, boards or a closed panel)
    roof       LoD2 roof faces as a slab: eaves / verge overhang, fascia and soffit, ridge tiles, gutters,
               downpipes; dormers (shed / gabled) or roof windows for a used roof storey, solar modules on the
               slope facing south most, a chimney
    massing    (massing.py, only with --massing; 2026-12-21: off by default, the walls follow the outline as OSM /
               LoD2 draw it) not a box: the stairwell / entrance / middle bay of a wall set back or standing out,
               rounded corners and a set-back top storey with a roof terrace on flat roofs. Shapes that come from
               data stay either way: ALKIS overhangs / arcades, passages (ALKIS, OSM building_passage)
Kit: garages.py (walls with openings, roof slab, plinth, gutters), house_parts.py (windows, doors, entrance,
terrace, balcony, dormer, solar modules), cc0.py (photo materials: render, clinker, roof tiles, slate, wood,
paving, concrete - CC0 from ambientCG, in textures\cc0).

    blender -b -P house.py -- lieth way/336569829
    blender -b -P house.py -- lieth way/336569829 --wall e6e3dc --roof 5c4142 --door 3a3d42 --seed 2
    blender -b -P house.py -- lieth way/336569829 --massing          (bays, rounded corners, set-back top storey)
    blender -b -P house.py -- lieth way/336569829 --steps 0          (front door at the ground; default 1 step)

Writes buildings\<name>\<name>_procedural.glb (+ .json): placed like the pipeline's models - the model's (0, 0, 0)
on the building's origin_utm32 at the LoD2 ground height, glTF axes (+Y up), metres.

A whole area (every house, one object each, straight into the scene):  blender -b -P place_area.py -- lieth
--procedural --save areas\lieth\lieth_procedural.blend  (build_area below):
    parts      every LoD2 part (BuildingPart) goes to the OSM building that covers most of it; each part gets its own
               walls and roof, the biggest one the entrance and OSM's storeys; no LoD2: the OSM outline with a
               roof from OSM (storeys, roof:shape; gabled along the long side)
    hidden     a party wall that the neighbour's roof covers all along is left out; a window / door with
               something built in front of it (a garage, a lower neighbour, the house's own annex) too; the door
               goes to the next wall facing the street when the street wall has no room for it
    style      style_plan: a row (OSM group) shares what was built together (facade, roof, windows, canopy,
               mostly the wall colour); each house its own door (half the rows), terrace, awning, balcony,
               dormers, solar modules; all weighted by the era of the street (Zensus 100 m cell ->
               describe.ERA_STYLE: late = 1980s-2000s, modern, postwar, rebuilt, oldtown); garages take their
               house's colours
    shops      a building with shops / offices / a pharmacy ... inside (OSM POIs): shop windows on the ground floor
    storeys    OSM building:levels, else counted from the eaves by the building's storey model (census "use" from
               use_profile.py, else the LoD2 use code): houses 2.8-3.1 m by era, shops / business a 3.5 m ground floor
               + 3.15 m, public 3.45 m; drawn with a taller ground floor (3.2-4.6 m) under shop windows
    absorbed   a house with no LoD2 part of its own inside another house's LoD2 block (one LoD2 building over
               several OSM houses) is built with that house, not as a windowless box on its facade
    slopes     (2026-12-18, terrain.py: NRW DGM1) the storeys start at the ground of the walls facing the street,
               not at LoD2's one ground height (the lowest point); the walls reach down to the lowest ground in
               front of them; openings the terrain would cover are left out; a wall over a lower street / yard
               gets a storey of its own with windows (no door / shop front hanging in the air) and a lower plinth
    glass      (2026-12-18, glass.py) glass curtain walls - mirror glass, mullions, a spandrel at each floor - on
               buildings OSM / area.json calls glass, and on the curved facades of offices, shops, hotels, public
               buildings; the object gets the property "glass" (why) to check against photos
    big        (2026-12-18, bigfacade.py) big offices, hotels, department stores, shops, public buildings, car parks
               with a flat roof: window bands, a fin grid, office windows, closed panels or car park decks (one
               shared texture per style, fins / ledges as geometry) above the shop fronts, storeys counted by use,
               a parapet with a metal coping and a roof with a lift housing, air-handling units, solar rows; the
               object gets the property "facade" (style)
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]   # (scripts in procedural\, data\, trellis\)
import garages as g                                                    # noqa: E402
import house_parts as hp                                               # noqa: E402
import facade                                                          # noqa: E402
import massing                                                         # noqa: E402
import weather                                                         # noqa: E402
import glass as glassmod                                               # noqa: E402
import mesh_facades                                                    # noqa: E402
import mesh_walls                                                      # noqa: E402
import bigfacade as bigmod                                             # noqa: E402
import describe                                                        # noqa: E402

MASSING = False     # (2026-12-21) invented massing (massing.py: bays out / back, rounded corners, set-back top
#                     storey) only when asked (place_area / house --massing); off: the walls follow the outline

Z = g.Z
WALL, ROOF, PLINTH = (0.90, 0.89, 0.86), (0.36, 0.26, 0.26), (0.34, 0.34, 0.35)
FRAME, DOOR, SHUTTER = (0.93, 0.93, 0.91), (0.23, 0.25, 0.27), (0.58, 0.60, 0.61)
CLINKER, CONCRETE, ANTHRACITE = (0.33, 0.23, 0.21), (0.62, 0.61, 0.58), (0.23, 0.24, 0.26)
Z0 = 0.45                                       # ground floor above the ground (3 steps) - set_steps() below
STEPS, STEP_H = 1, 0.16     # (2026-12-21) steps up to a front door: 0 = the door at the ground, 1 / 2 = that many
#                             (16 cm each, no handrail); the ground floor (Z0) sits that high and no raised ground
#                             floor (Hochparterre: basement windows go in light wells). 3 = as before: 45 cm, 3 steps,
#                             4-6 to a raised ground floor, handrails. place_area / house --steps N
GROUND_KINDS = ("DOOR", "SF", "SD", "SHOP", "T2", "TG", "PS", "RC")     # openings that start at the floor
DEBUG = bool(__import__('os').environ.get('HOUSE_DEBUG'))


def set_steps(n):
    """at most n steps up to a front door (see STEPS); sets the ground floor's height Z0 to match"""
    global STEPS, Z0
    STEPS = max(0, int(n))
    Z0 = 0.45 if STEPS >= 3 else round(STEPS * STEP_H, 2)
    hp.STEPS_MAX = None if STEPS >= 3 else STEPS


set_steps(STEPS)
# storeys (when OSM has no building:levels) and their heights, by the building's storey model (use_profile.py:
# census "use" -> storeys; without it from the LoD2 use code). Fitted on the tagged buildings of Lieth + the inner
# ring (2026-12-08): houses by era - the old 2.8 m everywhere put one storey too many on 27 % of the inner-ring
# houses; shops / business (fn 1100 / 2000) a taller ground floor - 61 % exact instead of 53 % (one too many: 34 % ->
# 20 %); public 3.45 m - 64 % exact instead of 42 %
STOREY_RES = {"late": 2.8, "modern": 2.8, "de": 2.8, "oldtown": 2.9, "postwar": 3.0, "rebuilt": 3.1}
STOREY_RES_CAP = {"late": 3.1, "modern": 3.1, "de": 3.1}            # drawn at most (other eras 3.4 m)
STOREY_SHOP = (3.5, 3.15)                                           # ground floor, storeys above (counting)
STOREY_PUBLIC, STOREY_PARKING = 3.45, 2.9
# windows, doors: window_set() / DOOR_SIZE below (the house's own set, from its style)


# ----------------------------------------------------------------------------- textures (added to garages' kit)

def rooflight_pattern(rng):
    """roof window 0.78 x 1.40 m: anthracite frame, glass reflecting the sky"""
    W, H = 0.78, 1.40
    V, U = g._grid()
    x, y = U * W, V * H
    frame = (x < 0.07) | (x > W - 0.07) | (y < 0.07) | (y > H - 0.09)
    sky = 0.30 + 0.25 * (y / H) + 0.03 * g._noise(g.TEX_N, rng, ((3, 1.0),))
    gl = np.dstack([sky * 0.85, sky * 0.93, sky * 1.05])

    def alb(c, frame=frame, gl=gl):
        out = gl.copy()
        out[frame] = c
        return out
    return alb, 0.012 * frame, (W, H)


def shutter_pattern(rng):
    """roller shutter slats, 4 cm, 2 x 2 m"""
    V, U = g._grid()
    fv = (V * 50) % 1.0
    fine = g._noise(g.TEX_N, rng, ((150, 1.0),))
    f = (0.82 + 0.22 * np.sin(np.pi * fv)) * np.where(fv < 0.06, 0.6, 1.0) * (1 + 0.01 * fine)
    return (lambda c, f=f: np.asarray(c)[None, None, :] * f[..., None]), 0.004 * np.sin(np.pi * fv), (2.0, 2.0)


g.EXTRA["rooflight"] = rooflight_pattern
g.EXTRA["shutter"] = shutter_pattern


# ----------------------------------------------------------------------------- the house

def feasible(prof, z_need, margin, L, step=0.1):
    """longest t-interval (t0, t1) where the wall reaches z_need, margin (m) kept from the ends"""
    n = max(2, int(L / step) + 1)
    ts = np.linspace(margin / L, 1 - margin / L, n) if L > 2 * margin else np.array([])
    ok = [t for t in ts if g.zprof(prof, t) >= z_need]
    if not ok:
        return None
    best, cur = None, [ok[0], ok[0]]
    for t in ok[1:]:
        if t - cur[1] <= 1.5 / n + 1e-9:
            cur[1] = t
        else:
            best = cur if best is None or cur[1] - cur[0] > best[1] - best[0] else best
            cur = [t, t]
    best = cur if best is None or cur[1] - cur[0] > best[1] - best[0] else best
    return best[0], best[1]


def simplify(Q, ang=4.0, short=0.35):
    """drop corners that are (nearly) straight and tiny jogs (LoD2 rings carry extra points)"""
    Q = [np.asarray(q, float) for q in Q]
    changed = True
    while changed and len(Q) > 3:
        changed = False
        for i in range(len(Q)):
            p, q, r = Q[i - 1], Q[i], Q[(i + 1) % len(Q)]
            a, b = q - p, r - q
            la, lb = float(np.hypot(*a)), float(np.hypot(*b))
            turn = math.degrees(abs(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)))
            if turn < ang or min(la, lb) < short and turn < 30:
                del Q[i]
                changed = True
                break
    return np.array(Q)


def roof_line(P, n, d, z):
    """where the horizontal line at height z crosses the roof plane polygon: (S, T, t, [(s0, s1), ...])"""
    S = g.unit(np.cross(Z, n))
    T = np.cross(n, S)
    s = P @ S
    tt = P @ T
    t_line = (z - d * n[2]) / T[2]
    xs = []
    for i in range(len(P)):
        j = (i + 1) % len(P)
        if (tt[i] - t_line) * (tt[j] - t_line) < 0:
            xs.append(s[i] + (s[j] - s[i]) * (t_line - tt[i]) / (tt[j] - tt[i]))
    xs.sort()
    return S, T, t_line, [(xs[k], xs[k + 1]) for k in range(0, len(xs) - 1, 2)]


def window_set(sty):
    """the house's windows: kind -> (width, height, sill, casements, shutter, texture kind)"""
    ws = sty["win"]
    w2, hh = ws["w2"], ws["h"]
    n2 = 3 if w2 >= 1.7 else 2
    sill = 0.90 if hh < 1.45 else 0.80
    out = {}

    def add(key, w, h, sl, n, shut, transom=None):
        tr = ws["transom"] if transom is None else transom
        out[key] = (w, h, sl, n, shut, hp.win_kind(w, h, n, bool(tr) and h > 1.2, ws["bars"], ws["slim"]))
    add("W2", w2, hh, sill, n2, True)
    add("W1", 0.88 if ws["slim"] else 0.76, hh, sill, 1, True)
    add("W3", round(w2 + 0.5, 2), hh, sill, 3, True)                    # living room, 3 casements
    add("WK", round(max(0.88, w2 - 0.25), 2), min(hh, 1.135), 1.05, 2, True, transom=False)   # kitchen: higher sill
    ws_w, ws_h = ws.get("bath", (0.76, 0.76))
    add("WS", ws_w, ws_h, 2.26 - ws_h, 1, False, transom=False)        # bath / WC: small, top at 2.26 m
    add("WT", 0.88 if ws["slim"] else 0.76, 1.26, 0.70, 1, False, transom=False)   # stairs, over a landing
    add("T1", 1.01 if ws["slim"] else 0.88, 2.20, 0.0, 1, True, transom=False)     # French window (Juliet)
    add("T2", 2.01 if w2 >= 1.5 else 1.76, 2.20, 0.0, 2, True, transom=False)
    add("TG", round(w2 + 0.25, 2), 2.20, 0.0, n2, True, transom=False)
    add("P", 0.60, 0.60, 0.0, 1, False, transom=False)
    add("SHOP", 2.40, 2.45, -0.30, 3, False, transom=False)
    return out


DOOR_SIZE = {"": (1.1, 2.1), "_side": (1.55, 2.1), "_top": (1.1, 2.55)}
# (2026-12-22) entrances of big buildings: styles of their own, wide and high (house_parts.door_pattern)
#   slide   automatic glass doors between fixed panes, a top light; double: two glazed leaves; flats: a glazed door, a side
#           pane and a top light; portal: a church's wooden double door; gate: a hall's sectional door
DOOR_BIG = ("slide", "double", "flats", "portal", "gate")
DOOR_2ND = (2.1, 2.45)      # further entrances of a big building (double)
GATE = (3.5, 3.7)


def big_entrance(f, use, bigf, levels, main_wall, rng):
    """the main entrance by what the building is and how big: (style, width, height, canopy) or None (a house's door)
    main_wall: the longest free wall (m) - the door has to fit it"""
    kind, area = use.get("kind"), float(f.get("area") or 0.0)
    b = (f.get("tags") or {}).get("building")
    if kind == "landmark":
        church = b in ("church", "cathedral", "chapel", "monastery", "basilica") or "kirche" in ((f.get("tags") or {}).get("name") or "").lower()
        if church and area >= 120:
            q = ("portal", 2.6 if area > 900 else 2.1, 3.7 if area > 900 else 3.0, "none")
        elif area >= 250:
            q = ("portal", 2.0, 2.9, "none")
        else:
            return None
    elif kind in ("residential", "mixed"):
        if levels < 4 and area < 350:
            return None
        q = ("flats", 2.3 if area >= 500 else 2.0, 2.5, None)          # a block of flats: letterboxes, side pane
    elif kind == "parking":
        q = ("double", 2.1, 2.4, "flat")
    elif bigf is not None and kind in ("department_store", "retail", "hotel") or area >= 1200:
        q = ("slide", 5.2 if area >= 3000 else 4.2, 3.0, "portal")
    elif bigf is not None or area >= 450:
        q = ("slide", 4.2 if area >= 900 and rng.random() < 0.6 else 3.2, 2.8, "portal")
    elif area >= 180:
        q = ("double", 2.1, 2.5, wpick([("glass", 45), ("flat", 40), ("none", 15)], rng))
    else:
        q = ("double", 1.8, 2.4, wpick([("glass", 45), ("flat", 35), ("none", 20)], rng))
    if q[0] == "slide" and main_wall < q[1] + 1.4:
        q = ("double", 2.1, 2.5, q[3])
    if main_wall < q[1] + 0.8:
        return ("double", 1.6, 2.4, q[3]) if main_wall >= 2.4 and kind != "landmark" else None
    return q


def clip_poly(poly, za, zb):
    """the part of the (t, z) polygon with za <= z <= zb (Sutherland-Hodgman), or None"""
    def clip(pts, inside, zc):
        out = []
        for i in range(len(pts)):
            cur, prev = pts[i], pts[i - 1]
            if inside(cur):
                if not inside(prev):
                    out.append((prev[0] + (cur[0] - prev[0]) * (zc - prev[1]) / (cur[1] - prev[1]), zc))
                out.append(cur)
            elif inside(prev):
                out.append((prev[0] + (cur[0] - prev[0]) * (zc - prev[1]) / (cur[1] - prev[1]), zc))
        return out
    pts = clip(poly, lambda p: p[1] >= za - 1e-9, za)
    if len(pts) >= 3:
        pts = clip(pts, lambda p: p[1] <= zb + 1e-9, zb)
    return pts if len(pts) >= 3 else None


def build_wall_zoned(B, ed, zb, prof, openings, zones):
    """garages.build_wall with the wall cut into height zones [(z_lo, z_hi, material)]: a clinker ground floor,
    render bands, a clad gable"""
    if len(zones) == 1:
        return g.build_wall(B, ed, zb, prof, openings, zones[0][2])
    cuts = sorted({0.0, 1.0} | {min(max(o[k], 0.0), 1.0) for o in openings for k in (0, 1)})
    for s, f in zip(cuts[:-1], cuts[1:]):
        if f - s < 1e-4:
            continue
        ops = sorted((o for o in openings if o[0] <= s + 1e-6 and f <= o[1] + 1e-6), key=lambda o: o[2])
        pieces, z = [], zb
        for o in ops:
            if o[2] > z + 0.01:
                pieces.append((z, o[2]))
            z = max(z, o[3])
        pieces.append((z, None))
        for zlo, ztop in pieces:
            if ztop is None:
                inner = [(t, zz) for t, zz in prof if s + 1e-6 < t < f - 1e-6]
                top = [(f, g.zprof(prof, f))] + inner[::-1] + [(s, g.zprof(prof, s))]
                if max(zz for _, zz in top) < zlo + 0.02:
                    continue
                top = [(t, max(zz, zlo + 0.01)) for t, zz in top]
            else:
                top = [(f, ztop), (s, ztop)]
            poly = [(s, zlo), (f, zlo)] + top
            for za, zz_b, mat in zones:
                pc = clip_poly(poly, za, zz_b)
                if pc:
                    B.face([ed.P(t, zz) for t, zz in pc], mat, want=ed.nout)


SHOP_GF = ("shop", "food", "shop2", "office")                     # use profile ground floors that get a shop front


def street_facing(ed, streets, reach=(1.5, 4.0, 7.0, 10.0, 14.0), near=3.0):
    """a street runs in front of the wall (within 14 m out from it); streets: [(n, 2) arrays] in the house frame"""
    if not streets:
        return False
    P = np.array([ed.P(t, 0.0, d)[:2] for t in (0.2, 0.5, 0.8) for d in reach])
    for S in streets:
        a, b = S[:-1], S[1:]
        ab = b - a
        l2 = np.maximum((ab * ab).sum(1), 1e-9)
        t = np.clip(((P[:, None, :] - a[None]) * ab[None]).sum(2) / l2[None], 0, 1)
        d = np.hypot(*(P[:, None, :] - a[None] - t[..., None] * ab[None]).transpose(2, 0, 1))
        if float(d.min()) < near:
            return True
    return False


def part_stretches(ed, R, d_min=0.6, d_max=4.0, step=0.25, clip=False):
    """where a building part (ALKIS: an overhang, an arcade, a passage; R: its ring in the house frame) runs along
    the wall, and how deep into the house it goes -> [(s0, s1, depth)] metres along the wall. Deeper than d_max (or
    than the stretch is long: the wall only meets the end of a strip that runs along another wall): left out, or
    cut to d_max (clip: passages)"""
    L = ed.L
    if L < 1.0:
        return []
    ts = np.arange(step / 2, L, step)
    pts = np.array([ed.P(t / L, 0.0, -0.15)[:2] for t in ts])
    ins = inside_np(pts[:, 0], pts[:, 1], R)
    out, k = [], 0
    while k < len(ts):
        if not ins[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(ts) and ins[j + 1]:
            j += 1
        s0, s1 = max(0.0, ts[k] - step / 2), min(L, ts[j] + step / 2)
        if s1 - s0 >= 1.2:
            ds = []
            for t in np.linspace(s0 + 0.2, s1 - 0.2, 5):
                d = 0.15
                while d < d_max + 0.5:
                    p = ed.P(t / L, 0.0, -(d + 0.05))[:2]
                    if not inside_np(np.array([p[0]]), np.array([p[1]]), R)[0]:
                        break
                    d += 0.1
                ds.append(d)
            dd = float(np.median(ds))
            if dd >= d_min and (clip or (dd <= d_max and dd <= s1 - s0)):
                out.append((float(s0), float(s1), min(dd, d_max)))
        k = j + 1
    return out


def recess_reveal(B, ed, o, d, wall_m, top_m):
    """the sides and the ceiling of a recess / passage (o: t0, t1, z0, z1) d deep, no back"""
    t0, t1, z0, z1 = o[:4]
    dv = -ed.nout * d
    p00, p10, p11, p01 = ed.P(t0, z0), ed.P(t1, z0), ed.P(t1, z1), ed.P(t0, z1)
    B.face([p00, p01, p01 + dv, p00 + dv], wall_m, want=ed.u)
    B.face([p10, p11, p11 + dv, p10 + dv], wall_m, want=-ed.u)
    B.face([p01, p11, p11 + dv, p01 + dv], top_m, want=-Z)


def storey_model(f):
    """res | shop | public | parking: from the use profile (use_profile.py), else from the LoD2 use code"""
    m = (f.get("use") or {}).get("storeys")
    if m:
        return m
    fn = (f.get("fn") or "").split("_")[-1]
    return "shop" if fn in ("1100", "2000") else ("public" if fn.startswith("3") else "res")


def count_storeys(model, eaves, z0f, pitched, era):
    """storeys from the height of the eaves above the ground (OSM without building:levels)"""
    knee = 1.0 if pitched else 0.35
    if model == "shop":
        g_, u_ = STOREY_SHOP
        h = eaves - knee
        return max(1, 1 + int(round((h - g_) / u_))) if h > g_ + 1.5 else max(1, int(round(h / u_)))
    if model == "public":
        return max(1, int(round((eaves - Z0 - knee) / STOREY_PUBLIC)))
    if model == "parking":
        return max(1, int(round((eaves - knee) / STOREY_PARKING)))
    return max(1, int(round((eaves - z0f - knee) / STOREY_RES.get(era, 2.8))))


def storey_heights(model, levels, wall, era, lo, shop):
    """-> (ground storey, storeys above) in metres; wall: from the ground floor up to the eaves less the knee wall.
    A shop ground floor is taller (3.2-4.6 m); the storeys above share the rest (2.7-3.6 m)"""
    if model == "shop" and shop:
        if levels == 1:
            gf = float(np.clip(wall, 2.6, 4.6))
            return gf, gf
        up = float(np.clip((wall - 3.6) / (levels - 1), 2.7, 3.6))
        return float(np.clip(wall - (levels - 1) * up, 3.2, 4.6)), up
    cap = {"public": 4.0, "parking": 3.2, "shop": 3.6}.get(model, STOREY_RES_CAP.get(era, 3.4))
    fh = float(np.clip(wall / levels, lo, cap))
    return fh, fh


def build_house(f, lod2, nbr_rings, origin, cols, seed=0, front=None, B=None, main=True, cover=None, shop=False,
                chimney_p=1.0, ring=None, upper=None, basement=None, streets=None, terrain=None, glass=None,
                big=None, low_rings=()):
    """f: census building; lod2: compact LoD2 building (or one part of it: {"ground", "roofs", "zg"});
    nbr_rings: neighbours' outlines (UTM; other parts of the same building too); origin (E, N, H)
    cols: the house's style (style_plan: colours, facade, windows, door, canopy, terrace, balcony, dormers, PV)
    B: add to this Builder (one mesh for all parts of a building); main: the main part (front door, OSM storeys,
    chimney); cover(x, y) -> height of a neighbour's roof over a point (local frame) or None: a shared wall that
    is covered all along is left out (nobody sees it), an opening with something built in front of it is too;
    shop: shop windows on the ground floor (not at the back); ring: the ground ring to use (default: the longest)
    upper: the set-back top storey of a flat roof (massing.py), built on the roof terrace: {"lower": the ring under it}
    basement: basement windows (style_plan, fitted to the building in build_area: basement_fit) or None
    streets: street lines near the house ([(n, 2)] in its frame): which walls face a street (shop fronts, no
    balconies to the street)
    The use profile (census "use", use_profile.py) decides: shop fronts on the street walls (gf shop / food / shop2 /
    office), balconies (any / back: not to the street / none), house door or a glass entrance at street level,
    terrace and basement windows only for houses and flats
    terrain(x, y) -> the ground height (scene frame) from the NRW DGM (terrain.py) or None: the ground floor goes to the
    street side's ground and every wall reaches down to the ground in front of it (a slope: an exposed plinth)
    big: bigfacade.decide() for a big building's part (used when its roof is flat) or None
    low_rings: outlines of the building's own lower parts: a wall over them gets windows, no door / shop front / garden
    -> (bmesh Builder, report)"""
    sty = cols
    use = f.get("use") or {}
    if use and not use.get("house_door", True) and use.get("kind") != "landmark":   # a business entrance
        r_ = np.random.default_rng(g.stable(f["osm"], seed, "biz_door") % (2 ** 32))
        sty = dict(cols, door=wpick([("glass_side", 45), ("glass", 30), ("glass_top", 25)], r_),
                   canopy=wpick([("glass", 45), ("flat", 35), ("none", 20)], r_), handrail=None)
    E0, N0, H0 = origin
    wz = getattr(B, "weather", None)                                   # weathering charts (weather.py), if on
    rnd = np.random.default_rng(g.stable(f["osm"], seed, "house", main) % (2 ** 32))
    ring = ring if ring is not None else max(lod2["ground"], key=len)
    ring = [tuple(q) for q in ring]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    Q = simplify(np.array(g.clean_ring(g.ring_ccw([(x - E0, y - N0) for x, y in ring[:-1]]))))
    n = len(Q)
    if n < 3:
        raise ValueError("ground ring has fewer than 3 corners")
    roof = g.Roof([[(x - E0, y - N0, z - H0) for x, y, z in p] for p in lod2["roofs"]])
    if not roof:
        raise ValueError("no roof faces")
    zg = lod2["zg"] - H0
    pitched = roof.pitched()
    bigf = big if (big is not None and not pitched and upper is None and
                   not (glass is not None and glass["mode"] == "all")) else None   # (bigfacade.py)
    edges = [g.Edge(Q[i], Q[(i + 1) % n]) for i in range(n)]
    shared = []
    for ed in edges:
        mid = (ed.a + ed.b) / 2
        shared.append(any(min(g.seg_dist(mid, np.array(r[k]) - (E0, N0), np.array(r[k + 1]) - (E0, N0))
                              for k in range(len(r) - 1)) < 0.4 for r in nbr_rings))
    over = [bool(not shared[i] and any(min(g.seg_dist((ed.a + ed.b) / 2, np.array(r[k]) - (E0, N0), np.array(r[k + 1]) - (E0, N0))
                                           for k in range(len(r) - 1)) < 0.4 for r in low_rings)) for i, ed in enumerate(edges)]
    eaves_z = min(float(P[:, 2].min()) for P, _, _ in roof.p) - zg
    top_z = roof.top() - zg
    # ---- terrain (2026-12-18): LoD2 gives ONE ground height per building, its lowest point (zg). On a slope the
    # storeys start at the street side's ground (zr: the terrain along the walls facing the front); the walls still
    # reach down to the lowest ground in front of them (zg is lowered where the terrain is lower than LoD2 says)
    zr, gnd = zg, None
    if terrain is not None and upper is None:
        def gnd(ed, t0=0.0, t1=1.0, out=1.2):
            ts = np.linspace(t0, t1, max(2, int(abs(t1 - t0) * ed.L / 0.75) + 1))
            return np.asarray(terrain(ed.a[0] + ed.e[0] * ts + ed.nout[0] * out,
                                      ed.a[1] + ed.e[1] * ts + ed.nout[1] * out), float)
        fr = front if front is not None else \
            np.array([math.sin(math.radians(f.get("front_deg") or 180)), math.cos(math.radians(f.get("front_deg") or 180))])
        okw = [i for i in range(n) if not shared[i] and not over[i] and edges[i].L > 1.5]
        fw = [i for i in okw if float(edges[i].nout[:2] @ fr) > 0.3] or okw
        if fw:
            zs = np.concatenate([gnd(edges[i]) for i in fw])
            if np.isfinite(zs).all():
                zr = float(np.median(zs))
        z_low = min(float(np.min(gnd(ed))) for ed in edges)
        if np.isfinite(z_low) and z_low < zg - 0.05:                   # LoD2 ground above the real ground
            eaves_z, top_z = eaves_z + (zg - z_low + 0.1), top_z + (zg - z_low + 0.1)
            zg = z_low - 0.1
        zr = min(max(zr, zg), zg + max(0.0, eaves_z - 2.6))           # (at least one storey under the eaves)
    dzr = zr - zg                                                      # storey base above the lowest ground
    tags = f.get("tags", {}) if main else {}
    z0f = Z0 if upper is None else 0.0                                 # the top storey stands on the terrace
    gfm = use.get("gf") if use and upper is None else None
    shopfront = bool(shop and gfm in SHOP_GF)                          # (without a use profile: the old SHOP windows)
    if upper is None and use and (shopfront or (not use.get("house_door", True) and
                                                use.get("kind") not in ("public", "landmark"))):
        z0f = 0.06                                                     # shops, offices: the floor at street level
    model, era_s = storey_model(f), sty.get("style")
    try:
        levels = max(1, int(float(tags.get("building:levels"))))
        per_ = (eaves_z - dzr - 0.5) / levels                          # (2026-12-22) OSM counts another part's storeys
        if upper is None and not 2.0 <= per_ <= (6.0 if shop else 4.8):   # (3 storeys on a 20 m high part): counted
            raise ValueError
    except (TypeError, ValueError):
        levels = count_storeys(model, eaves_z - dzr, z0f, pitched, era_s)
    else:
        if lod2.get("levels_top") and upper is None:                   # (mesh guide) OSM counts the storeys up to the
            h_, up_ = eaves_z - dzr - 0.5, lod2["levels_top"] - lod2["levels_base"]   # top one: this part has fewer
            less = max(1, levels - max(1, int(round(up_ / 3.1))))
            if abs(h_ / less - 3.1) < abs(h_ / levels - 3.1):
                levels = less
    if upper is not None:
        levels = 1
    try:
        roof_levels = int(float(tags.get("roof:levels")))
    except (TypeError, ValueError):
        roof_levels = 1 if pitched and top_z - eaves_z > 2.6 else 0
    flats = tags.get("building") in ("apartments", "dormitory") or levels >= 3   # balconies at the back
    knee = 1.0 if roof_levels else 0.35
    bsm = basement if upper is None and not shop else None
    if bsm is not None:                                                # a raised ground floor (storeys: as before)
        z0f = bsm["z0"]
    gfh, fh = storey_heights(model, levels, eaves_z - dzr - z0f - knee, era_s,
                             RAISED_FH if bsm and bsm["type"] == "raised" else 2.6, shop and upper is None)
    if bigf is not None:                                               # a big building: storeys by its use (OSM
        try:                                                           # levels when they fit the height)
            lt_ = max(1, int(float(tags.get("building:levels"))))
        except (TypeError, ValueError):
            lt_ = None
        levels, gfh, fh = bigmod.storeys(bigf, eaves_z - dzr - z0f - knee, lt_)
    floors = [zr + z0f] + [zr + z0f + gfh + i * fh for i in range(levels - 1)]     # the bottom of each storey

    def storey_h(k):
        return gfh if k == 0 else fh
    church = bigmod.is_church(f)                                       # (2026-12-22) arched windows, nothing on the roof
    attic = [floors[-1] + storey_h(levels - 1) + i * 2.65 for i in range(roof_levels)] if not church else []
    if front is None:
        front = np.array([math.sin(math.radians(f.get("front_deg") or 180)), math.cos(math.radians(f.get("front_deg") or 180))])
    score = [float(ed.nout[:2] @ front) for ed in edges]
    free = [i for i in range(n) if not shared[i] and not over[i] and edges[i].L > 1.5]
    i_front = max(free, key=lambda i: score[i]) if free else None
    i_back = min(free, key=lambda i: score[i]) if free else None
    if not main:                                                       # an annex: windows, no entrance
        i_front = None
    era = massing.era_of(sty.get("style"))                             # massing: own generators, seeded by the row
    gkey = f.get("group") or f["osm"]
    mrng = lambda tag: np.random.default_rng(g.stable(gkey, seed, "massing", tag, main, upper is not None) % (2 ** 32))   # noqa: E731
    dec = massing.decide(era, mrng("decide"))
    corners = massing.round_corners(Q, shared, score, era, mrng("corners")) \
        if MASSING and not pitched and bigf is None else {}
    trim = [(corners[i][1] if i in corners else 0.0, corners[(i + 1) % n][1] if (i + 1) % n in corners else 0.0)
            for i in range(n)]
    WIN = window_set(sty)

    def buried(ed, o):
        """the ground in front of the opening reaches over its bottom (a slope: terrain); a door / shop front / garden
        door: 40 cm over its bottom (the floor is one level along a sloping street; DGM1 smooths kerbs)"""
        if gnd is None or o is None:
            return False
        tol = 0.4 if (len(o) > 4 and o[4] in GROUND_KINDS) else -0.02     # a door / shop front: the street may be a
        return float(np.max(gnd(ed, o[0], o[1], 0.6))) > o[2] + tol     # bit higher there (one floor level a part)

    def floating(ed, o):
        """an opening that needs the ground (a door, a shop front, a garden door) 1.5 m or more above the ground in
        front of it (a slope: the wall over the lower street / yard)"""
        if gnd is None or o is None:
            return False
        return float(np.min(gnd(ed, o[0], o[1], 0.6))) < o[2] - 1.5

    def step_up(ed, o):
        """a shop front / shop door along a sloping street: its bottom up to the ground in front of it (the shop's
        floor steps up with the street; the glass keeps its top) -> the opening, or None when too little is left"""
        if gnd is None or o[4] not in ("SF", "SD", "DOOR"):
            return o
        gz_ = gnd(ed, o[0], o[1], 0.6)
        lift = (float(np.max(gz_)) + 0.05 if o[4] == "SF" else float(np.median(gz_)) + 0.02) - o[2]
        if lift <= 0.1:
            return o
        if o[4] == "SF":
            if o[3] - o[2] - lift < 1.0:
                return None
            q = (o[0], o[1], o[2] + lift, o[3], o[4])
        else:
            if lift > 1.0:
                return None
            q = (o[0], o[1], o[2] + lift, o[3] + lift, o[4])
        if o in shop_meta:                                             # the glass texture for the new size
            us_, _ = shop_meta[o]
            W_, H_ = (o[1] - o[0]) * ed.L, q[3] - q[2]
            if o[4] == "SF":
                shop_meta[q] = (us_, hp.shop_kind(round(W_, 2), round(H_, 2), max(1, int(round(W_ / 1.6))),
                                                  2.3 if (us_["transom"] and H_ > 2.8) else 0.0))
            else:
                shop_meta[q] = (us_, hp.shop_kind(round(W_, 2), round(H_, 2), 4 if W_ > 2.4 else (2 if W_ > 1.5 else 1),
                                                  2.3 if H_ > 2.7 else 0.0, door=True))
        rep["stepped_shopfronts"] = rep.get("stepped_shopfronts", 0) + 1
        return q

    def blocked(ed, o):
        """something (a garage, a lower neighbour) stands in front of the opening up to its bottom"""
        if cover is None:
            return False
        for t in (o[0], (o[0] + o[1]) / 2, o[1]):
            p = ed.P(t, 0.0, 0.35)
            zc = cover(p[0], p[1])
            if zc is not None and zc > o[2] - 0.15:
                return True
        return False

    B = B if B is not None else g.Builder()
    if bigf is not None and bigf.get("part_wall") is not None:         # (2026-12-22) the part's own walls on the 3D model:
        pk_ = bigf["part_kind"]                                        # a dark stair tower, a brick block, light bands
        near_ = pk_ == ("brick" if sty["wall_kind"] == "brick" else "render") and \
            np.linalg.norm(to_lab(bigf["part_wall"]) - to_lab(sty["wall"])) < 6.0
        if not near_:
            sty = dict(sty, wall=bigf["part_wall"], sides={}, base=None, gable=None, band=None,
                       wall_kind=pk_ if pk_ in ("brick", "slate", "sheet") else
                       (sty["wall_kind"] if sty["wall_kind"].startswith("plaster") else "plaster_smooth"),
                       plinth_kind="plinth" if sty["plinth_kind"] == "brick" and pk_ != "brick" else sty["plinth_kind"])
            if pk_ == "brick" and g.cc0.available():
                sty["brick_set"] = g.cc0.ranked("brick", sty["wall"])[0]
    for k_, s_ in (("brick", sty.get("brick_set")), ("stone", sty.get("stone_set"))):
        if s_:                                                         # the row's own clinker / stone set (cc0)
            B.kind_map[k_] = f"{k_}.{s_}"
    wall_m = B.mat(sty["wall_kind"], sty["wall"], 0.9)
    side_c = {}                                                        # (2026-12-22) sides of another material (3D mesh)

    def side_of(ed):
        """(kind, colour) of a wall that differs from the house's main one, or None"""
        sd = sty.get("sides")
        if not sd:
            return None
        return sd.get(str(int(round(math.degrees(math.atan2(ed.nout[0], ed.nout[1])) / 45.0)) % 8 * 45))

    def side_mat(ed):
        q = side_of(ed)
        if q is None:
            return wall_m
        if q not in side_c:
            side_c[q] = B.mat("brick" if q[0] == "brick" else "plaster", q[1], 0.9)
        return side_c[q]
    plinth_m = B.mat(sty["plinth_kind"], sty["plinth"], 0.85)
    sill_m = B.mat("sill", sty["sill"], 0.4, 0.5, textured=False) if sty["sill_kind"] == "alu" else \
        B.mat(sty["sill_kind"], sty["sill"], 0.8)
    shutter_m = B.mat("shutter", sty["shutter"], 0.5)
    zinc = B.mat("zinc", g.ZINC, 0.45, 0.6, textured=False)
    mats = {
        "zinc": zinc, "steps": B.mat(sty["steps_kind"], sty["steps"], 0.8), "concrete": B.mat("concrete", CONCRETE, 0.8),
        "steel": B.mat("steel", hp.STEEL, 0.4, 0.6, textured=False), "lamp": B.mat("lamp", ANTHRACITE, 0.5, textured=False),
        "glass": B.mat("glass", hp.GLASS_C, material_=hp.glass_material()),
        "alu": B.mat("alu", hp.ALU, 0.35, 0.8, textured=False), "alu_dark": B.mat("alu", ANTHRACITE, 0.45, 0.5, textured=False),
        "wood": B.mat("siding", sty["wood"], 0.7), "decking": B.mat("decking", sty["decking"], 0.7),
    }
    roof_mat_ = B.mat(sty["roof_kind"], sty["roof"], 0.7)
    fascia = B.mat(sty["fascia_kind"], sty["fascia"], 0.6)
    mats["tiles"], mats["fascia"] = roof_mat_, fascia
    rep = {"levels": levels, "roof_levels": roof_levels, "storey_m": round(fh, 2), "ground_storey_m": round(gfh, 2),
           "storey_base_m": round(dzr, 2),
           "storey_model": model, "windows": 0, "doors": 0,
           "roof_windows": 0, "shared_walls": int(sum(shared))}
    bw, pan_m = {}, [None]                                             # big building: wall -> first patterned storey
    if bigf is not None:
        big_m = B.mat("bigfacade", bigmod.tint_of(bigf, sty["wall"]), material_=bigmod.material(bigmod.style_key(bigf)),
                      tint=bigmod.tint_of(bigf, sty["wall"]))
        cop_m = B.mat("cap", bigf["coping_c"], 0.4, 0.6, textured=False)
        conc_m = B.mat("concrete", (0.70, 0.69, 0.66), 0.85)
        if bigf["style"] in bigmod.HOLES:
            wc_ = np.asarray(sty["wall"], float)
            pc_ = bigf["band_c"] or (tuple(np.clip(wc_ * 1.03, 0, 0.94)) if wc_.mean() > 0.5 else (0.80, 0.79, 0.75))
            bmats = {"strip": big_m if bigf["style"] != "slit" else None, "win": big_m, "slit": big_m,
                     "sill": B.mat("alu", (0.72, 0.73, 0.74), 0.4, 0.6, textured=False),
                     "dark": B.mat("alu", (0.20, 0.20, 0.22), 0.5, 0.3, textured=False), "slab": conc_m,
                     "parapet": B.mat("plaster_smooth" if bigf["style"] == "gallery" else "plaster", pc_, 0.8),
                     "rail": B.mat("alu", bigf["frame"], 0.45, 0.6, textured=False),
                     "bars": B.mat("railing", bigf["frame"], material_=hp.cutout_material("bars", bigf["frame"]))}
        rep["big_facade"] = bigf["style"]
        rep["big_walls"] = 0
    if pitched:
        profs = [[(t, z - 0.05) for t, z in g.wall_top(e.a, e.b, roof, zg + eaves_z)] for e in edges]
    else:
        zt = [roof.z(*q) or zg + eaves_z for q in g.offset_ring(Q, [-0.05] * n)]
        profs = [[(0.0, zt[i]), (1.0, zt[(i + 1) % n])] for i in range(n)]

    htype = "flats" if flats else ("row" if (f.get("type") or "").startswith("A") and any(shared) else "detached")
    if DEBUG:
        print("  walls", f["osm"], [(i, round(e.L, 1), shared[i], round(score[i], 2)) for i, e in enumerate(edges)],
              "front", i_front, "back", i_back)
    ents = {}                                                          # OSM entrances: metres along their wall
    for ex, ey in (f.get("entrances") or []) if main else []:
        p = np.array([ex - E0, ey - N0])
        k = min(range(n), key=lambda i: g.seg_dist(p, edges[i].a, edges[i].b))
        if g.seg_dist(p, edges[k].a, edges[k].b) < 1.0:
            ents.setdefault(k, []).append(float((p - edges[k].a) @ edges[k].u[:2]))
    plans = {}

    def plan_of(i, role):
        """the wall's layout (facade.plan: columns by the rooms behind it), made once per wall and role"""
        if (i, role) not in plans and bigf is not None:                # a big building: its windows are bigfacade.py's;
            L_ = edges[i].L                                            # one main entrance, further doors where OSM has
            x_, ds = [e for e in sorted(ents.get(i, ())) if dw / 2 + 0.4 < e < L_ - dw / 2 - 0.4], []   # entrances or
            rr = np.random.default_rng(g.stable(f["osm"], seed, "bigdoor", i, main) % (2 ** 32))        # every ~45 m
            if role == "front" and main:
                x0 = min(x_, key=lambda e: abs(e - L_ / 2)) if x_ else L_ * float(wpick([(0.5, 50), (0.3, 25), (0.7, 25)], rr))
                ds.append((x0, False))
            if role in ("front", "front2") and L_ > 55 and not x_ and main:
                ds += [(L_ * (k_ + 0.5) / int(L_ // 38), True) for k_ in range(int(L_ // 38))]
            elif L_ >= 8.0 and main:
                ds += [(e, True) for e in x_]
            if not x_ and role == "back" and L_ >= 14.0 and main:
                ds.append((L_ * float(rr.uniform(0.2, 0.8)), "gate" if bigf["gates"] or use.get("kind") in ("retail", "department_store")
                           else True))
            out_ = []
            for x0, second in ds:
                if all(abs(x0 - q["x"]) > dw / 2 + 2.6 for q in out_):
                    out_.append({"x": x0, "fl": 0, "kind": "DOOR", "sym": "D", "second": second})
            plans[(i, role)] = out_
        if (i, role) not in plans:
            rr = np.random.default_rng(g.stable(f["osm"], seed, "facade", i, role, main) % (2 ** 32))
            plans[(i, role)] = facade.plan(edges[i].L, role, htype, levels, rr, WIN, dw, ents.get(i, ()),
                                           bool(sty.get("mirror")), margin=max(0.6, max(trim[i]) + 0.45))
        return plans[(i, role)]

    dstyle = sty["door"]
    big_d = None
    if use and main and upper is None and not lod2.get("on_roof"):
        big_d = big_entrance(f, use, bigf, levels, max([edges[i].L for i in free], default=0.0),
                             np.random.default_rng(g.stable(f["osm"], seed, "big_door") % (2 ** 32)))
        if big_d is not None and big_d[2] > gfh + z0f + 0.25 and big_d[2] > gfh - 0.25:   # (a low ground floor)
            big_d = (big_d[0], big_d[1], max(2.2, round(gfh - 0.35, 1)), big_d[3])
        if big_d is not None:
            dstyle = big_d[0]
            sty = dict(sty, door=dstyle, canopy=big_d[3] or (sty["canopy"] if sty["canopy"] != "roof" else "flat"),
                       door_c=(0.24, 0.17, 0.12) if dstyle == "portal" else
                       (bigf["frame"] if bigf is not None else wpick([((0.22, 0.23, 0.25), 50), ((0.66, 0.68, 0.70), 35),
                                                                     ((0.90, 0.90, 0.88), 15)],
                                                                    np.random.default_rng(g.stable(f["osm"], seed, "door_c") % (2 ** 32)))),
                       handrail=None if dstyle == "slide" else sty["handrail"])
            rep["big_door"] = f"{dstyle} {big_d[1]:.1f} x {big_d[2]:.1f} m"
    dw, dh = big_d[1:3] if big_d is not None else DOOR_SIZE["_side" if dstyle.endswith("_side") else ("_top" if dstyle.endswith("_top") else "")]
    if i_front is not None:                                            # the entrance: the street wall, else the
        zf0 = floors[0]                                                # free wall next best facing the street
        drops = ([max(0.12, STEPS * 0.22)] if STEPS < 3 else []) + [1.4]   # (2026-12-21) first a spot where the
        placed = False                                             # ground is near the floor (few steps), else as before
        for drop in drops:
            for i in sorted(free, key=lambda i: -score[i]):                # where the door fits (height, a garage)
                if score[i] < -0.3:
                    break
                ed = edges[i]
                d_ops = [q for q in plan_of(i, "front") if q["kind"] == "DOOR"]
                if not d_ops:
                    continue
                found = None
                for dx in [0.0] + [s_ * k * 0.5 for k in range(1, 13) for s_ in (1, -1)]:   # planned spot, else
                    tcd = (d_ops[0]["x"] + dx) / ed.L                                       # slid along the wall
                    if tcd < (max(0.3, trim[i][0] + 0.3) + dw / 2) / ed.L or \
                            tcd > 1 - (max(0.3, trim[i][1] + 0.3) + dw / 2) / ed.L:
                        continue
                    o = (tcd - dw / 2 / ed.L, tcd + dw / 2 / ed.L, zf0, zf0 + dh)
                    if gnd is not None:                                    # the ground at the door: at most 40 cm
                        zd_ = gnd(ed, o[0], o[1], 1.0)                     # over the floor, ~8 steps under it
                        if zd_.max() > zf0 + 0.4 or zd_.min() < zf0 - drop:
                            continue
                    if g.prof_min(profs[i], o[0], o[1]) >= o[3] + 0.3 and not blocked(ed, o):
                        found = dx
                        break
                if found is not None:
                    i_front = i
                    if found:                                              # move the door column with it
                        for q in d_ops:
                            q["x"] += found
                        for q in plan_of(i, "front"):
                            if q["sym"] == "D" and q["kind"] != "DOOR":
                                q["x"] += found
                    if i_back == i:
                        i_back = min((j for j in free if j != i), key=lambda j: score[j], default=None)
                    placed = True
                    break
            if placed:
                break

    def win(kind, tc, ed, zf, _ops=None):
        """an opening of kind centred at tc (moved in from a corner when it would not fit: 30 cm kept)"""
        w, h, sill, _, _, _ = WIN[kind]
        half, keep = w / 2 / ed.L, 0.30 / ed.L
        if 2 * half + 2 * keep > 1:
            return None
        tc = min(max(tc, keep + half), 1 - keep - half)
        z0 = zf + sill
        return (tc - half, tc + half, z0, z0 + h, kind)

    def cellar(i, ed, ops):
        """basement windows ("K") under the ground floor's windows (bsm): under each or each second, some left out;
        clear of the entrance steps, the garden door and its terrace, what stands in front (a garage, a neighbour)"""
        kr = np.random.default_rng(g.stable(f["osm"], seed, "basement", i, main) % (2 ** 32))
        gf = sorted((o for o in ops if o[4] in ("W1", "W2", "W3", "WK", "WS") and o[2] < floors[0] + 1.8),
                    key=lambda o: o[0])
        doors = [o for o in ops if o[4] == "DOOR" or (o[4] in ("T1", "T2", "TG") and o[2] < floors[0] + 0.3)]
        if i == i_back and main and any(o[4] in ("T2", "TG") for o in doors):
            return []                                                  # the terrace lies in front
        zgl = zg if gnd is None else min(max(float(np.median(gnd(ed, 0.0, 1.0, 0.6))), zg), floors[0] - 0.4)
        if bsm["type"] == "raised":                                    # under the ground floor's slab
            z1 = floors[0] - 0.18
            z0 = max(z1 - bsm["h"], zgl + 0.12)
        else:                                                          # down into the light well
            z0, z1 = zgl + 0.03, zgl + 0.03 + bsm["h"]
        if z1 - z0 < 0.28:
            return []
        start = int(kr.integers(2))
        out = []
        for k, o in enumerate(gf):
            skip = (not bsm["all"] and (k + start) % 2 == 1) | (kr.random() < 0.12)
            if skip:
                continue
            w = min(bsm["w"], (o[1] - o[0]) * ed.L)
            tc = (o[0] + o[1]) / 2
            ob = (tc - w / 2 / ed.L, tc + w / 2 / ed.L, z0, z1, "K")
            if ob[0] < (0.35 + trim[i][0]) / ed.L or ob[1] > 1 - (0.35 + trim[i][1]) / ed.L:
                continue
            clear = [(d[0] - (0.7 if d[4] == "DOOR" else 0.3) / ed.L, d[1] + (0.7 if d[4] == "DOOR" else 0.3) / ed.L)
                     for d in doors]
            if any(ob[0] < b and ob[1] > a for a, b in clear) or any(ob[0] < q[1] + 0.3 / ed.L and ob[1] > q[0] - 0.3 / ed.L
                                                                     for q in out) or blocked(ed, ob):
                continue
            out.append(ob)
        return out

    # height zones of the wall: clinker ground floor, render bands, the gable clad from the eaves up
    z_gable = zg + eaves_z
    gable_m = B.mat(sty["gable"][0], sty["gable"][1], 0.8) if sty.get("gable") and pitched else None
    base_m = B.mat(sty["base"][0], sty["base"][1], 0.85) if sty.get("base") else None
    band_m = B.mat(sty["wall_kind"], sty["band"], 0.85) if sty.get("band") else None
    z_base = (floors[1] - 0.10) if levels >= 2 else floors[0] + 0.85

    def zones_for(prof, wall_m=wall_m, base_m=base_m, band_m=band_m, gable_m=gable_m):
        z_top = 1e9
        if gable_m is not None and max(z for _, z in prof) > z_gable + 0.6:
            z_top = z_gable
        zs = [(-1e9, base_m if base_m is not None else wall_m)]
        if base_m is not None:
            zs.append((z_base, wall_m))
        if band_m is not None:
            for zf in floors[1:]:
                if zf - 0.16 > zs[-1][0]:
                    zs.append((zf - 0.16, band_m))
                    zs.append((zf + 0.02, wall_m))
        out = []
        for k, (za, m) in enumerate(zs):
            zb_ = zs[k + 1][0] if k + 1 < len(zs) else 1e9
            za, zb_ = max(za, -1e9), min(zb_, z_top)
            if zb_ > za:
                out.append((za, zb_, m))
        if z_top < 1e9:
            out.append((z_top, 1e9, gable_m))
        return out

    # ---- massing (massing.py): walls standing back / out, rounded corners, the set-back top storey
    roles = {}
    for i in range(n):
        if shared[i] or edges[i].L < 1.5:
            continue
        if upper is not None:                                          # top storey: glass doors to the terrace
            lo_ring = upper["lower"]
            mid = (edges[i].a + edges[i].b) / 2
            dmin = min(g.seg_dist(mid, lo_ring[k], lo_ring[(k + 1) % len(lo_ring)]) for k in range(len(lo_ring)))
            roles[i] = "back" if dmin > 0.8 else "side"
        else:
            roles[i] = "side" if over[i] else "front" if i == i_front else ("back" if i == i_back or score[i] <= -0.6 else
                                                      ("front2" if score[i] >= 0.6 else "side"))
    spans = {}
    if MASSING and upper is None and not shop and bigf is None:
        pr_ = np.random.default_rng(g.stable(f["osm"], seed, "relief", main) % (2 ** 32))
        for i, role in roles.items():
            zs_ = [z for _, z in profs[i]]
            sp = massing.relief(edges[i].L, role, htype, plan_of(i, role), WIN, dw, dec, pr_, pitched,
                                max(zs_) - min(zs_) < 0.25, sty["shutters"] == "klapp", trim[i][0], edges[i].L - trim[i][1],
                                shared[(i - 1) % n], shared[(i + 1) % n])
            if sp:
                spans[i] = sp
    per_edge, flat_pcs = massing.pieces(Q, spans, corners)
    for k, pc in enumerate(flat_pcs):
        pc["ci"] = k
        pc["edge"] = g.Edge(pc["a"], pc["b"])
    for i, lst in enumerate(per_edge):
        for pc in lst:
            pc["shared"] = shared[i]
            pc["plain"] = len(lst) == 1 and pc["kind"] == "main" and pc["s0"] == 0.0 and abs(pc["s1"] - edges[i].L) < 1e-9
    Qc = np.array([pc["a"] for pc in flat_pcs])
    top = None
    if MASSING and not pitched and upper is None and main and bigf is None:
        top = massing.top_storey(Q, shared, score, levels, era, mrng("top"), g.offset_ring, f.get("_same_row", True))
        if top is not None and top_z - (floors[-1] - zg) < 2.55:
            top = None
    if top is not None:
        z_pav = floors[-1] + 0.05                                      # the terrace: the top storey's floor
        z_cap = z_pav + 0.15
        zt_c = [z_cap] * len(Qc)
        profs = [[(t, min(z, z_cap)) for t, z in p] for p in profs]     # the storeys below end at the terrace
    elif not pitched:
        zt_c = [roof.z(*q) or zg + eaves_z for q in g.offset_ring(Qc, [-0.05] * len(Qc))]

    def piece_prof(i, pc):
        if pc.get("kind") == "recess":
            return pc["prof"]
        if pc["plain"] and top is None:
            return profs[i]
        if pitched:
            return [(t, z - 0.05) for t, z in g.wall_top(pc["edge"].a, pc["edge"].b, roof, zg + eaves_z)]
        k = pc["ci"]
        return [(0.0, zt_c[k]), (1.0, zt_c[(k + 1) % len(zt_c)])]
    accent_m = None
    if dec["accent"] and spans:                                        # the bays in another material
        if sty["wall_kind"] in ("brick", "stone"):
            accent_m = B.mat("plaster_smooth", (0.90, 0.89, 0.86), 0.85)
        elif dec["accent_brick"]:
            accent_m = B.mat("brick", (0.45, 0.28, 0.22), 0.9)
        else:
            accent_m = B.mat(sty["wall_kind"], shade(sty["wall"], 0.84), 0.9)

    rep["hidden_walls"] = 0
    shop_spans, plinth_holes = [], {}
    terrace_door, balcony_doors, balc_w = None, [], {}
    want_balc = sty["balcony_p"] > 0 and rnd.random() < sty["balcony_p"]
    balc_rule = use.get("balconies", "any") if use else "any"
    if balc_rule == "none":
        want_balc = False
    house_like = not use or use.get("kind") in ("residential", "mixed")
    garden_done = [getattr(B, "garden_doors", 0)]                      # garden doors of the building so far
    #                                                                    (all its LoD2 parts: one Builder)
    st_wall = [bool(streets is not None and not shared[i] and not over[i] and edges[i].L >= 2.0 and street_facing(edges[i], streets))
               for i in range(n)]
    low_z = {}                                                         # walls over ground a storey below the ground
    if gnd is not None:                                                # floor (a slope): their own lower storey
        for i in range(n):
            if not shared[i] and edges[i].L >= 2.0:
                zl_ = float(np.median(gnd(edges[i], 0.0, 1.0, 0.6)))
                if np.isfinite(zl_) and floors[0] - zl_ > 2.4:
                    low_z[i] = zl_
    kw = {}                                                            # walls on a street a storey or more higher
    if gnd is not None and levels >= 2:                                # than the ground floor (a corner on a slope):
        for i in range(n):                                             # their shop fronts on that storey
            if not shared[i] and edges[i].L >= 2.5 and i not in low_z:
                zl_ = float(np.median(gnd(edges[i], 0.0, 1.0, 0.6)))
                if np.isfinite(zl_) and zl_ - (floors[0] - z0f) > 1.2:
                    k_ = int(np.argmin([abs(floors[k] - z0f - zl_) for k in range(levels - 1)]))
                    if k_ > 0:
                        kw[i] = k_
    sf_walls = set()
    if shopfront:                                                      # the walls that get a shop front
        sf_walls = {i for i in range(n) if not shared[i] and not over[i] and edges[i].L >= 2.5 and i not in low_z and
                    (st_wall[i] or i == i_front or (streets is None and score[i] >= 0.6))}
    hd_wall = max(sf_walls, key=lambda i: score[i]) if sf_walls and main and use.get("house_door") and \
        use.get("upper") == "flats" else None
    shop_units, shop_meta = [], {}
    rec, pas, rc_info = {}, {}, {}                                     # ALKIS overhangs / arcades, passages
    if upper is None and use and levels >= 2 and not lod2.get("bridge"):
        polys_r = [(p["kind"], np.asarray(p["ring"], float)[:, :2] - (E0, N0)) for p in use.get("parts", [])
                   if p.get("kind") in ("overhang", "arcade") and p.get("inside", 0) >= 0.6]
        polys_p = [np.asarray(p["ring"], float)[:, :2] - (E0, N0) for p in use.get("parts", [])
                   if p.get("kind") == "passage"]
        for line in use.get("passages", []) or []:                    # OSM passages: 3 m wide bands
            P_ = np.asarray(line, float)[:, :2] - (E0, N0)
            if any(inside_np(P_[:, 0], P_[:, 1], R_).any() for R_ in polys_p):
                continue
            for a_, b_ in zip(P_[:-1], P_[1:]):
                u_ = b_ - a_
                l_ = float(np.hypot(*u_))
                if l_ < 0.5:
                    continue
                u_ = u_ / l_
                v_ = np.array([-u_[1], u_[0]]) * 1.5
                polys_p.append(np.array([a_ + v_ - u_ * 0.5, b_ + v_ + u_ * 0.5, b_ - v_ + u_ * 0.5, a_ - v_ - u_ * 0.5]))
        for i in range(n):
            if shared[i] or edges[i].L < 2.0:
                continue
            p_ = sorted(x for R_ in polys_p for x in part_stretches(edges[i], R_, d_min=1.0, d_max=12.0, clip=True))
            r_ = sorted((s0, s1, d, k) for k, R_ in polys_r for s0, s1, d in part_stretches(edges[i], R_, d_max=4.5)
                        if all(s1 <= p[0] or s0 >= p[1] for p in p_))
            def behind(s0, s1, d):                                     # (2026-12-22) at least 2 m of house behind it,
                ed_ = edges[i]                                         # else one looks through the house from both sides
                return all(g.inside(*ed_.P((s0 + (s1 - s0) * t_) / ed_.L, 0.0, -(d + 2.0))[:2], Q) for t_ in (0.1, 0.5, 0.9))
            r_ = [q for q in r_ if behind(q[0], q[1], q[2])]

            def half(s0, s1, d):                                       # a passage right through: each end reaches the
                ed_, t_ = edges[i], (s0 + s1) / 2 / edges[i].L         # middle (else its far end stands in the other's
                w_ = next((x for x in np.arange(0.5, 26.0, 0.5) if not g.inside(*ed_.P(t_, 0.0, -float(x))[:2], Q)), 26.0)
                return min(d, max(0.4, float(w_) / 2 - 0.05))          # opening, seen from behind)
            p_ = [(q[0], q[1], half(q[0], q[1], q[2])) for q in p_]
            if p_:
                pas[i] = p_
            if r_:
                rec[i] = r_
    z_cut = (floors[1] - 0.25) if levels >= 2 else None               # recesses / passages: up to the slab

    def shop_layout(i, ed):
        """the ground floor of a street wall as shop fronts: glass between narrow piers, a glass door per shop
        (at the OSM entrance when there is one), the door to the flats above at one end, a band for the sign
        over the glass; shop2: the first floor in glass too -> openings (t0, t1, z0, z1, kind SF / SD / DOOR);
        a wall on a street a storey (or more) higher (slope: kw): the shop fronts on that storey"""
        L = ed.L
        a, b = max(0.35, trim[i][0] + 0.35), L - max(0.35, trim[i][1] + 0.35)
        if b - a < 2.0:
            return []
        rr = np.random.default_rng(g.stable(f["osm"], seed, "shopfront", i, main) % (2 ** 32))
        k0 = kw.get(i, 0)
        zf = floors[k0]
        two = gfm == "shop2" and levels >= 2 and k0 == 0
        hk = gfh if k0 == 0 else fh
        z_gf_top = floors[k0 + 1] if levels >= k0 + 2 else zf + hk
        band = float(np.clip(hk * 0.18, 0.45, 0.8))
        z_glass = (z_gf_top - 0.35) if two else min(zf + hk - band, zf + 3.6)
        z_glass = max(z_glass, zf + 2.3)
        if z_glass > g.prof_min(profs[i], a / L, b / L) - 0.3:
            return []
        out, hd = [], None
        if i == hd_wall:                                               # the door to the flats above
            cand = [e for e in sorted(ents.get(i, [])) if a + dw / 2 <= e <= b - dw / 2]
            x = min(cand, key=lambda e: min(e - a, b - e)) if cand else \
                ((a + dw / 2 + 0.1) if rr.random() < 0.5 else (b - dw / 2 - 0.1))
            hd = (x - dw / 2, x + dw / 2)
            out.append((hd[0] / L, hd[1] / L, zf, zf + dh, "DOOR"))
        spans = [(a, b)] if hd is None else [(a, hd[0] - 0.45), (hd[1] + 0.45, b)]
        for s0, s1, _ in pas.get(i, []):                               # no shop where a passage goes through
            spans = [q for sa, sb in spans for q in ((sa, min(sb, s0 - 0.3)), (max(sa, s1 + 0.3), sb)) if q[1] > q[0]]
        for s0, s1, _, _ in rec.get(i, []):                            # a shop is either under the overhang or not
            spans = [q for sa, sb in spans for q in ((sa, min(sb, s0 - 0.1)), (max(sa, s0 + 0.1), min(sb, s1 - 0.1)),
                                                      (max(sa, s1 + 0.1), sb)) if q[1] > q[0] + 0.05]
        po = use.get("pois") or {}
        if gfm == "office":
            cats = [("office", 1)]
        elif use.get("vacant"):
            cats = [("vacant", 1)]
        else:
            cats = [("shop", po.get("shop", 0) + po.get("big", 0) + 0.5 * (gfm != "food")),
                    ("food", po.get("food", 0) + 0.5 * (gfm == "food")), ("vacant", 0.5 * po.get("vacant", 0))]
        for sa, sb in spans:
            if sb - sa < 1.6:
                continue
            ulen = float(rr.uniform(14.0, 30.0)) if two else float(rr.uniform(6.0, 11.0))
            nu = max(1, int(round((sb - sa) / ulen)))
            cut = np.linspace(sa, sb, nu + 1)
            for k in range(nu):
                ua, ub = cut[k] + (0.25 if k else 0.0), cut[k + 1] - (0.25 if k < nu - 1 else 0.0)
                us = hp.shop_unit_style(rr, wpick(cats, rr))
                ul = ub - ua                                           # (2026-12-22) wider: two leaves, big shops sliding
                sdw = 1.4 if ul < 3.2 else (1.9 if ul < 7.0 or rr.random() < 0.55 else 2.6)    # doors (4 panes)
                if (gfm == "shop2" or (po.get("big") and ul >= 9.0)) and ul >= 7.0:
                    sdw = 3.6
                pts = [e for e in ents.get(i, []) if ua + sdw / 2 + 0.2 <= e <= ub - sdw / 2 - 0.2 and
                       (hd is None or abs(e - (hd[0] + hd[1]) / 2) > 1.5)]
                if pts:
                    xd = pts[0]
                elif ub - ua < sdw + 1.0:
                    xd = (ua + ub) / 2
                else:
                    xd = wpick([(ua + sdw / 2 + 0.3, 1), ((ua + ub) / 2, 1), (ub - sdw / 2 - 0.3, 1)], rr)
                zd = min(z_glass, zf + 3.0)
                o = (max(ua, xd - sdw / 2) / L, min(ub, xd + sdw / 2) / L, zf, zd, "SD")
                out.append(o)
                shop_meta[o] = (us, hp.shop_kind(round((o[1] - o[0]) * L, 2), round(zd - zf, 2), 4 if sdw > 2.4 else (2 if sdw > 1.5 else 1),
                                                 2.3 if zd - zf > 2.7 else 0.0, door=True))
                for pa, pb in ((ua, xd - sdw / 2 - 0.2), (xd + sdw / 2 + 0.2, ub)):
                    if pb - pa < 0.8:
                        continue
                    nseg = int(math.ceil((pb - pa) / 3.2))
                    pw = (pb - pa - (nseg - 1) * 0.35) / nseg
                    if pw < 0.8:
                        nseg, pw = 1, pb - pa
                    for j in range(nseg):
                        x0 = pa + j * (pw + 0.35)
                        z0 = zf + us["riser"]
                        rows = [(z0, z_glass)]
                        if two:                                        # the first floor: glass too
                            rows.append((floors[1] + 0.15, floors[1] + min(fh, 4.2) - 0.55))
                        for zz0, zz1 in rows:
                            if zz1 - zz0 < 0.8:
                                continue
                            o = (x0 / L, (x0 + pw) / L, zz0, zz1, "SF")
                            out.append(o)
                            shop_meta[o] = (us, hp.shop_kind(round(pw, 2), round(zz1 - zz0, 2), max(1, int(round(pw / 1.6))),
                                                             2.3 if (us["transom"] and zz1 - zz0 > 2.8) else 0.0))
                z_sign = (floors[1] + min(fh, 4.2) - 0.55) if two else z_glass
                z_band = (floors[2] if two and levels >= 3 else (floors[1] + fh if two else z_gf_top)) - 0.08
                shop_units.append((i, ua / L, ub / L, z_sign, min(z_band, g.prof_min(profs[i], ua / L, ub / L) - 0.2), us,
                                   z_glass, xd / L))
        return out
    def put_arches(B, ed, i, prof, pops, high):
        """a church's wall: tall arched windows, a tower's belfry (bigfacade.church_windows), clear of its door and of
        lower roofs in front of it"""
        zt_ = min(z for _, z in prof)
        z0_ = max(zg, zr)
        if cover is not None:                                          # a lower roof in front: the windows over it
            zc_ = [cover(*ed.P(t_, 0.0, 0.5)[:2]) for t_ in (0.15, 0.5, 0.85)]
            zc_ = [z for z in zc_ if z is not None]
            if len(zc_) >= 2:
                z0_, high = max(z0_, max(zc_)), True
        L_q, S_q, _ = bigmod.shape_of(Q)
        tower_ = L_q <= 16.0 and (zt_ - zg) > 1.7 * L_q
        top_ = max(z for _, z in prof)
        ks_ = g.stable(f["osm"], seed, "church", round(float(ed.a[0]), 1), round(float(ed.a[1]), 1)) % (2 ** 32)
        wins_, but_ = bigmod.church_windows(ks_, ed.L, zt_ - z0_, z0_, tower_, high, pitched and top_ > zt_ + 1.5)
        door_ = [(o[0] * ed.L - 0.4, o[1] * ed.L + 0.4, o[3] + 0.5) for o in pops if o[4] == "DOOR"]
        ok_ = []
        for s_, w_, a_, b_ in wins_:
            for d0, d1, dz in door_:
                if s_ + w_ / 2 > d0 and s_ - w_ / 2 < d1:
                    a_ = max(a_, dz)
            if b_ - a_ > 1.0 and (cover is None or (cover(*ed.P(s_ / ed.L, 0.0, 0.4)[:2]) or -1e9) < a_ + 0.3):
                ok_.append((s_, w_, a_, b_))
        but_ = [s_ for s_ in but_ if all(not (d0 - 0.3 < s_ < d1 + 0.3) for d0, d1, _ in door_)]
        gothic_ = g.stable(f["osm"], "arch") % 100 < 60
        m_ = B.mat("bigfacade", sty["wall"], material_=bigmod.material("church"), tint=sty["wall"])
        bigmod.put_church(B, ed, ok_, but_, ks_, gothic_, m_, wall_m, Z, zg, zt_ - zg, rep)

    # ---- glass curtain walls (glass.py, 2026-12-18): the whole building (OSM / area.json) or its curved facade
    cw, zcw = {}, {}
    if glass is not None and not (glass["mode"] == "curved" and pitched):   # (a round tower under a cone: not glass)
        runs_ = glassmod.curved_runs(edges, shared)
        on_run = {i for r_ in runs_ for i in r_}
        if glass["mode"] == "all":
            chains_ = runs_ + [[i] for i in range(n) if not shared[i] and edges[i].L >= 0.3 and i not in on_run]
        else:
            chains_ = runs_
        for c_ in chains_:                                             # modules: the run divided evenly
            tot_ = sum(edges[i].L for i in c_)
            mw_ = tot_ / max(1, int(round(tot_ / glassmod.MODULE_W)))
            off_ = 0.0
            for i in c_:
                cw[i] = (off_, mw_)
                off_ += edges[i].L
        if cw:
            cw_m = B.mat("curtain", glassmod.TONES[glass["tone"]], material_=glassmod.curtain_material(),
                         tint=glassmod.TONES[glass["tone"]])
            z1_cw = (zg + eaves_z) if pitched else 1e9                 # (a gable stays wall)
            rep["glass"] = glass["why"]
            rep["glass_walls"] = 0
    for i, ed in enumerate(edges):
        prof = profs[i]
        ops, extra = [], []
        if shared[i] and cover is not None:                            # a party wall inside the neighbour: skip
            ts = sorted(set(np.linspace(0.02, 0.98, max(3, int(ed.L / 0.6) + 2)).tolist()) |
                        {min(max(t, 0.02), 0.98) for t, _ in prof})      # (every 60 cm: a gap anywhere - build it)
            zc = [cover(*ed.P(t, 0.0, 0.2)[:2]) for t in ts]
            if all(z is not None and z >= zprof_ok - 0.05 for z, zprof_ok in zip(zc, (g.zprof(prof, t) for t in ts))):
                rep["hidden_walls"] += 1
                continue
        if not shared[i] and ed.L >= 1.5:
            role = roles[i]
            lay = plan_of(i, role)
            ns = max(1, len({round(q["x"], 1) for q in lay}))
            for q in sorted(lay, key=lambda q: (q["kind"] != "DOOR", q["fl"])):
                fl, kind = q["fl"], q["kind"]
                if fl >= levels:
                    continue
                if sf_walls and (kind == "DOOR" or (i in sf_walls and kw.get(i, 0) <= fl <
                                                     kw.get(i, 0) + (2 if gfm == "shop2" and i not in kw else 1))):
                    continue                                           # the shop front (shop_layout) instead
                zf = floors[int(fl)] + (storey_h(int(fl)) / 2 if fl % 1 else 0.0)
                if shop and not sf_walls and int(fl) == 0 and fl % 1 == 0 and role != "back" and kind not in ("DOOR",) \
                        and ed.L >= 3.4:
                    kind = "SHOP"
                elif kind == "W3" and fl == 0 and sty["win"]["tall_ground"] and role != "front":
                    kind = "TG"
                elif q["sym"] == "P" and fl == 1 and want_balc and not flats and role == "back" and \
                        not (balc_rule == "back" and st_wall[i]):
                    kind = "T2"                                        # a balcony on the garden side
                if kind == "T2" and fl >= 1 and (balc_rule == "none" or (balc_rule == "back" and st_wall[i])):
                    kind = "W3"                                        # no balcony here (use profile)
                elif kind in ("T2", "TG") and fl < 1 and not house_like:
                    kind = "W3"                                        # no garden door on an office / shop
                # glass doors to the garden (2026-12-08): only on the garden (back) wall and not where it faces a
                # street; a 1-2 storey house gets one. (A set-back top storey keeps its doors to the roof terrace.)
                if kind in ("T2", "TG") and fl < 1 and upper is None:
                    if st_wall[i] or (i != i_back and i_back is not None) or (levels <= 2 and garden_done[0] >= 1):
                        kind = "W3"
                    else:
                        garden_done[0] += 1
                        B.garden_doors = garden_done[0]
                if kind == "DOOR":
                    dw_, dh_ = (dw, dh) if not q.get("second") else (GATE if q["second"] == "gate" else DOOR_2ND)
                    if dw_ + 0.6 > ed.L:
                        continue
                    dh_ = min(dh_, storey_h(0) - 0.3) if q.get("second") else dh_
                    tcd = min(max(q["x"] / ed.L, (0.3 + dw_ / 2) / ed.L), 1 - (0.3 + dw_ / 2) / ed.L)
                    o = (tcd - dw_ / 2 / ed.L, tcd + dw_ / 2 / ed.L, zf, zf + dh_, "DOOR")
                else:
                    o = win(kind, q["x"] / ed.L, ed, zf, ops)
                    if o and kind == "WT" and fl < 1:                  # first landing: above the door and its canopy
                        d_top = [r[3] for r in ops if r[4] == "DOOR" and r[0] < o[1] and r[1] > o[0]]
                        if d_top and o[2] < max(d_top) + 0.9:
                            z0 = max(d_top) + 0.9
                            o = (o[0], o[1], z0, z0 + (o[3] - o[2]), kind)
                if DEBUG and o:
                    print("   ", f["osm"], i, role, round(ed.L, 1), kind, fl, round(q["x"], 2), "prof",
                          g.prof_min(prof, o[0], o[1]) >= o[3] + 0.3, "blocked", blocked(ed, o), "overlap",
                          not all(o[0] > r[1] + 0.3 / ed.L or o[1] < r[0] - 0.3 / ed.L or o[2] > r[3] + 0.2 or o[3] < r[2] - 0.2
                                  for r in ops))
                if o and g.prof_min(prof, o[0], o[1]) >= o[3] + 0.3 and not blocked(ed, o) and \
                        not buried(ed, o) and all(o[0] > r[1] + 0.3 / ed.L or o[1] < r[0] - 0.3 / ed.L or o[2] > r[3] + 0.2 or o[3] < r[2] - 0.2
                            for r in ops):
                    ops.append(o)
                    if q.get("balc_w"):
                        balc_w[o] = (q["balc_w"], q["balc_c"] / ed.L)
            if not ops and bigf is None and 1.9 <= ed.L < 4.2 and abs(score[i]) > 0.5 and upper is None and not sf_walls:
                for zf in floors:                                      # (2026-12-22) a narrow wall to the street or the garden
                    o = win("W2" if ed.L >= 2.4 else "W1", 0.5, ed, zf)   # (staggered row houses): a window on each floor
                    if o and g.prof_min(prof, o[0], o[1]) >= o[3] + 0.3 and not blocked(ed, o) and not buried(ed, o):
                        ops.append(o)
            if i in sf_walls:                                          # shop front on the ground floor
                for o in shop_layout(i, ed):
                    o = step_up(ed, o)
                    if o is not None and not blocked(ed, o) and not buried(ed, o) and \
                            all(o[0] > r[1] + 0.05 / ed.L or o[1] < r[0] - 0.05 / ed.L or
                                                  o[2] > r[3] + 0.1 or o[3] < r[2] - 0.1 for r in ops):
                        ops.append(o)
            if (i in pas or i in rec) and z_cut is not None:          # passages through, recesses (ALKIS)
                keep, moved = [], {r: [] for r in rec.get(i, [])}
                for o in ops:
                    low = o[2] < z_cut - 0.05
                    x0, x1 = o[0] * ed.L, o[1] * ed.L
                    if low and any(x0 < s1 + 0.25 and x1 > s0 - 0.25 for s0, s1, _ in pas.get(i, [])):
                        continue
                    tgt = None
                    for r in rec.get(i, []):
                        if low and x0 < r[1] and x1 > r[0]:
                            tgt = r if (x0 >= r[0] - 1e-6 and x1 <= r[1] + 1e-6) else "drop"
                            break
                    if tgt is None:
                        keep.append(o)
                    elif tgt != "drop":
                        moved[tgt].append(o)
                ops = keep
                for s0, s1, d in pas.get(i, []):
                    o_ = (s0 / ed.L, s1 / ed.L, zr, min(z_cut, floors[0] + 4.2), "PS")
                    ops.append(o_)
                    rc_info[o_] = (d, "passage")
                    rep["passages"] = rep.get("passages", 0) + 1
                for r in rec.get(i, []):
                    s0, s1, d, rk = r
                    o_ = (s0 / ed.L, s1 / ed.L, zg, z_cut, "RC")
                    ops.append(o_)
                    rc_info[o_] = (d, rk)
                    rep[rk + "s"] = rep.get(rk + "s", 0) + 1
                    er = g.Edge(ed.P(s0 / ed.L, 0.0, -d)[:2], ed.P(s1 / ed.L, 0.0, -d)[:2])
                    sub = []
                    for o in moved[r]:
                        q_ = ((o[0] * ed.L - s0) / er.L, (o[1] * ed.L - s0) / er.L) + tuple(o[2:])
                        if o in shop_meta:
                            shop_meta[q_] = shop_meta[o]
                        sub.append(q_)
                    extra.append({"edge": er, "kind": "recess", "plain": False, "ops": sub, "ci": None,
                                  "prof": [(0.0, z_cut), (1.0, z_cut)]})
                    for k_, su in enumerate(shop_units):               # its shops: signs onto the back wall
                        if not isinstance(su[0], g.Edge) and su[0] == i and su[1] * ed.L >= s0 - 1e-6 and \
                                su[2] * ed.L <= s1 + 1e-6:
                            shop_units[k_] = (er, (su[1] * ed.L - s0) / er.L, (su[2] * ed.L - s0) / er.L, su[3],
                                              min(su[4], z_cut - 0.05), dict(su[5], awning_p=0.0, blade_p=0.0), su[6],
                                              (su[7] * ed.L - s0) / er.L)
            for zf in attic:                                           # roof storeys: windows in the gables
                w, h, sill, _, _, _ = WIN["W2"]
                iv = feasible(prof, zf + sill + h + 0.3, 0.6, ed.L)
                if iv is None:
                    continue
                span = (iv[1] - iv[0]) * ed.L                          # where the whole window fits
                c0, c1 = iv[0] + w / 2 / ed.L, iv[1] - w / 2 / ed.L
                if c1 < c0:
                    continue
                na = max(1, min(int((span + 1.4) / (w + 1.4)), ns))
                for k in range(na):
                    tc = (c0 + c1) / 2 if na == 1 else c0 + (c1 - c0) * k / (na - 1)
                    o = win("W2", tc, ed, zf, ops)
                    if o and g.prof_min(prof, o[0], o[1]) >= o[3] + 0.3 and not blocked(ed, o) and not buried(ed, o):
                        ops.append(o)
            if pitched:                                                # a small window in the gable peak
                zp = (attic[-1] + 2.65) if attic else (floors[-1] + storey_h(levels - 1))
                tpk = max(prof, key=lambda p: p[1])[0]
                o = win("P", tpk, ed, zp + 0.2, ops)
                if o and g.prof_min(prof, o[0], o[1]) >= o[3] + 0.35 and not blocked(ed, o) and not buried(ed, o) and \
                        all(o[2] > q[3] + 0.5 or o[0] > q[1] or o[1] < q[0] for q in ops):
                    ops.append(o)
            if i in low_z:                                             # over a lower street / yard (slope, terrain):
                zl0 = low_z[i] + 0.15                                  # a door / shop / garden door of the ground floor
                keep_ = []                                             # would hang in the air -> a window; under the
                for o in ops:                                          # ground floor a storey of its own with windows
                    if o[2] < floors[0] + 0.6 and o[4] in ("DOOR", "SHOP", "SF", "SD", "TG", "T2") and floating(ed, o):
                        w_ = win("W3", (o[0] + o[1]) / 2, ed, floors[0])
                        if w_ and g.prof_min(prof, w_[0], w_[1]) >= w_[3] + 0.3 and not blocked(ed, w_) and \
                                all(w_[0] > r[1] + 0.3 / ed.L or w_[1] < r[0] - 0.3 / ed.L or w_[2] > r[3] + 0.2 or
                                    w_[3] < r[2] - 0.2 for r in keep_):
                            keep_.append(w_)
                        continue
                    keep_.append(o)
                ops = keep_
                if floors[0] - zl0 >= 2.3:
                    for o in [q for q in ops if q[4] in ("W1", "W2", "W3", "WK", "WS") and
                              floors[0] - 0.05 <= q[2] <= floors[0] + 1.6]:
                        w_ = win("W3", (o[0] + o[1]) / 2, ed, zl0)
                        if w_ and w_[3] > floors[0] - 0.3:             # a low storey: a smaller window
                            w_ = (w_[0], w_[1], w_[2], floors[0] - 0.3, w_[4])
                        if w_ and w_[3] - w_[2] >= 0.7 and not buried(ed, w_) and not blocked(ed, w_) and \
                                all(w_[0] > r[1] + 0.3 / ed.L or w_[1] < r[0] - 0.3 / ed.L or w_[2] > r[3] + 0.2 or
                                    w_[3] < r[2] - 0.2 for r in ops):
                            ops.append(w_)
                            rep["lower_storey_windows"] = rep.get("lower_storey_windows", 0) + 1
            if bsm is not None and i not in low_z:                     # basement windows in the plinth
                ops += [o for o in cellar(i, ed, ops) if not buried(ed, (o[0], o[1], o[2] + 0.05) + tuple(o[3:]))]
        if church:
            ops = [o for o in ops if o[4] == "DOOR"]
        if i in cw:                                                    # a glass wall: the ground floor's openings stay
            low_ = any(o[4] in ("SHOP", "SF", "SD", "DOOR", "PS", "RC") and o[2] < floors[0] + 0.6 for o in ops)
            zcw[i] = floors[1] if (levels >= 2 and len(floors) > 1 and low_) else floors[0]
            ops = [o for o in ops if o[3] <= zcw[i] + 0.05 or o[4] in ("DOOR", "SD", "PS", "RC") or o[2] >= z1_cw - 0.05]
        elif bigf is not None and shared[i] and ed.L >= 0.3:          # its party wall over the neighbour: panels
            bw[i] = -1
            if use.get("kind") == "public" and bigf["style"] in ("ribbon", "gallery", "punched", "loggia") and ed.L >= 4.0:
                bw[i] = 0                                              # (wings of one institute: windows over the lower one)
        elif bigf is not None and not shared[i] and ed.L >= 0.3:       # a big building: the pattern from the storey
            z_keep = max([o[3] for o in ops if o[4] in ("SF", "SD", "SHOP", "RC", "PS")] + [-1e9])   # over the shop
            kb = next((k for k in range(levels) if floors[k] >= z_keep - 0.35), levels)           # fronts up
            if kb < levels:
                ops = [o for o in ops if o[3] <= floors[kb] + 0.05 or o[4] in ("DOOR", "SD", "PS", "RC")]
                bw[i] = kb
        ped = ed
        for pc in per_edge[i] + extra:                                 # the wall's pieces (massing.py) + recesses
            ed = pc["edge"]
            prof = piece_prof(i, pc)
            if pc.get("kind") == "recess":                             # the ground floor's wall under an overhang
                pops = pc["ops"]
            elif pc["plain"]:
                pops = ops
            elif pc["kind"] == "main":                                 # openings onto their piece
                L_, s0_, s1_ = ped.L, pc["s0"], pc["s1"]
                pops = []
                for o in ops:
                    a_, b_ = o[0] * L_, o[1] * L_
                    if a_ >= s0_ + (0.12 if s0_ > 1e-6 else -1e-6) and b_ <= s1_ - (0.12 if s1_ < L_ - 1e-6 else -1e-6):
                        q_ = ((a_ - s0_) / (s1_ - s0_), (b_ - s0_) / (s1_ - s0_)) + tuple(o[2:])
                        if g.prof_min(prof, q_[0], q_[1]) < q_[3] + 0.08:   # a stand-out under a pitched roof
                            continue                                       # is a bit lower
                        pops.append(q_)
                        if o in balc_w:
                            bw_, bc_ = balc_w[o]
                            balc_w[q_] = (bw_, (bc_ * L_ - s0_) / (s1_ - s0_))
                        if o in shop_meta:
                            shop_meta[q_] = shop_meta[o]
                        if o in rc_info:
                            rc_info[q_] = rc_info[o]
            else:
                pops = []
            pw_m = accent_m if accent_m is not None and pc.get("span") and \
                pc["span"][1] - pc["span"][0] <= 0.45 * ped.L else side_mat(ped)      # a narrow bay only
            geo = [(o[0], o[1], o[2], o[3]) for o in pops]
            if pc.get("ci") is not None:
                shop_spans += [(pc["ci"], (o[0], o[1])) for o in pops if o[4] == "SHOP" or
                               (o[4] in ("SF", "SD", "DOOR", "RC", "PS") and o[2] < floors[0] + 0.6)]
            sd_ = side_of(ped)
            zones = zones_for(prof, pw_m) if sd_ is None else zones_for(prof, pw_m, None, None, None)
            bwi = bw.get(i) if pc.get("kind") != "recess" else None
            if bwi is not None:                                        # big building: bands, pattern, attic, coping
                bst_ = bigf if bwi >= 0 else dict(bigf, style="panels", mw=2.2)   # (a party wall: closed panels)
                shut_ = bwi >= 0 and bigf["style"] not in ("panels", "deck") and \
                    bigmod.is_shut(bigf, ((ped.a + ped.b) / 2)[:2] + (E0, N0), ped.L, 0.0)
                if shut_ and bigf["style"] == "raster":                # (a closed wall: no grid on it)
                    bst_ = dict(bigf, style="ribbon")
                zb0 = floors[max(bwi, 0)]
                bz, bspans = bigmod.wall_zones(bst_, floors, [storey_h(k) for k in range(levels)], max(bwi, 0),
                                               min(z for _, z in prof))
                if bwi < 0:
                    wc_ = sd_[1] if sd_ is not None else sty["wall"]
                    pan_m[0] = B.mat("bigfacade", wc_, material_=bigmod.material("panels"), tint=wc_)
                bm_ = big_m if sd_ is None or bwi < 0 else B.mat(
                    "bigfacade", bigmod.tint_of(bigf, sd_[1]), material_=bigmod.material(bigmod.style_key(bigf)),
                    tint=bigmod.tint_of(bigf, sd_[1]))
                if bwi >= 0 and bst_["style"] == "slit":               # a stair tower: small panels in its colour
                    wc_ = sd_[1] if sd_ is not None else sty["wall"]
                    bm_ = B.mat("bigfacade", wc_, material_=bigmod.material("panels"), tint=wc_)
                mm_ = {"wall": pw_m, "band": pw_m if bigf["style"] != "deck" else conc_m, "attic": pw_m, "tex": bm_ if bwi >= 0 else pan_m[0], "cop": cop_m}
                zones = [(za, min(zb, zb0), m) for za, zb, m in zones if za < zb0] + [(za, zb, mm_[k_]) for za, zb, k_ in bz]
                nf0 = len(B.bm.faces)
                wins = []
                if bwi >= 0 and bigf["style"] in bigmod.HOLES and not shut_:
                    def hidden(s_, z_, _ed=ed):
                        q_ = _ed.P(s_ / _ed.L, 0.0, 0.35)
                        zc_ = cover(q_[0], q_[1]) if cover is not None else None
                        return (zc_ is not None and zc_ > z_ - 0.2) or \
                            (gnd is not None and float(gnd(_ed, s_ / _ed.L, s_ / _ed.L, 0.6)[0]) > z_ - 0.4)
                    wins = bigmod.windows(bigf, ed.L, floors, [storey_h(k) for k in range(levels)], bwi, min(z for _, z in prof),
                                          pops, hidden, (i, round(float(ed.a[0]), 1), round(float(ed.a[1]), 1)))
                    geo += [(q_[0] / ed.L, q_[1] / ed.L, q_[2], q_[3]) for q_ in wins]
            cwi = cw.get(i) if pc.get("kind") != "recess" else None
            if cwi is not None:                                        # the curtain wall from zcw up to the eaves
                zones = sorted([(za, min(zb, zcw[i]), m) for za, zb, m in zones if za < zcw[i]] +
                               [(max(za, z1_cw), zb, m) for za, zb, m in zones if zb > z1_cw] +
                               [(zcw[i], z1_cw, cw_m)], key=lambda q: q[0])
                nf0 = len(B.bm.faces)
            build_wall_zoned(B, ed, zg, prof, geo, zones)
            if cwi is not None:
                B.bm.faces.ensure_lookup_table()
                glassmod.fix_uv(B, [B.bm.faces[k] for k in range(nf0, len(B.bm.faces))], cw_m, cwi, ped, zcw[i], fh)
                rep["glass_walls"] += 1
            if bwi is not None and bwi < 0:
                B.bm.faces.ensure_lookup_table()
                bigmod.fix_uv(B, [B.bm.faces[k] for k in range(nf0, len(B.bm.faces))], pan_m[0], ped, bst_, bspans,
                              bigmod.module_width(ped.L, bst_))
            elif bwi is not None:
                B.bm.faces.ensure_lookup_table()
                mw_ = bigmod.module_width(ped.L, bigf)
                bigmod.fix_uv(B, [B.bm.faces[k] for k in range(nf0, len(B.bm.faces))], bm_, ped, bigf, bspans, mw_)
                rep["big_walls"] += 1
                rep["facade_windows"] = rep.get("facade_windows", 0) + \
                    (0 if bst_["style"] == "panels" else int(round(ped.L / mw_)) * len(bspans))
                if wins:
                    bigmod.set_in(B, ed, bigf, wins, bmats, Z, rep, pw_m, hidden)
                if shut_:
                    pass
                elif bigf["style"] == "raster" and bspans:
                    rep["fins"] = rep.get("fins", 0) + bigmod.fins(B, ed, bigf, floors[bwi], min(z for _, z in prof) -
                                                                   bigf["coping"], pops, pw_m, Z)
                elif bigf["style"] == "deck" and bspans:
                    rep["ledges"] = rep.get("ledges", 0) + bigmod.ledges(B, ed, [s_[0] for s_ in bspans], conc_m, Z, pops)
            if wz is not None:
                zgw = zg if gnd is None else min(max(float(np.median(gnd(ed, 0.0, 1.0, 0.6))), zg), floors[0])
                wz.wall(ed, zgw, prof, pops, flat_top=not pitched)             # (the dirt splash at its ground)
            if gable_m is not None and len(zones) > 1 and zones[-1][2] == gable_m:   # a trim board under the gable
                ta_ = [t for t, z in [(t, g.zprof(prof, t)) for t in np.linspace(0, 1, 41)] if z > z_gable + 0.1]
                if ta_:
                    t0_, t1_ = min(ta_), max(ta_)
                    pa_, pb_ = ed.P(t0_, z_gable), ed.P(t1_, z_gable)
                    B.box((pa_ + pb_) / 2 + ed.nout * 0.025, (pb_ - pa_) / 2, ed.nout * 0.025, Z * 0.06, fascia, skip=((1, -1),))
            if church and not shared[i] and pc.get("kind") != "recess":
                put_arches(B, ed, i, prof, pops, over[i])
            for o in pops:
                kind = o[4]
                if kind == "K":                                        # a basement window: the plinth gets a hole
                    zk_ = zg if gnd is None else min(max(float(np.median(gnd(ed, o[0], o[1], 0.6))), zg), o[2] - 0.03)
                    hp.basement_window(B, ed, o, zk_, bsm, plinth_m, mats)
                    plinth_holes.setdefault(pc["ci"], []).append(tuple(o[:4]))
                    rep["basement_windows"] = rep.get("basement_windows", 0) + 1
                    continue
                if kind in ("RC", "PS"):                               # under an overhang / arcade; a passage
                    d_, rk_ = rc_info.get(o, (1.5, "overhang"))
                    top_m = B.mat("plaster_smooth", shade(sty["wall"], 0.92), 0.85)
                    recess_reveal(B, ed, o, d_, pw_m, top_m)
                    if kind == "PS":                                   # the far end of the passage: dark
                        dv = -ed.nout * d_
                        B.face([ed.P(o[0], o[2]) + dv, ed.P(o[1], o[2]) + dv, ed.P(o[1], o[3]) + dv, ed.P(o[0], o[3]) + dv],
                               B.mat("plaster_smooth", (0.10, 0.10, 0.11), 0.9, textured=False), want=ed.nout)
                    elif rk_ == "arcade":                              # columns on the wall line
                        span_ = (o[1] - o[0]) * ed.L
                        nc = max(0, int(round(span_ / 3.6)) - 1)
                        for c_ in range(1, nc + 1):
                            tc_ = o[0] + (o[1] - o[0]) * c_ / (nc + 1)
                            cc = ed.P(tc_, (o[2] + o[3]) / 2, -0.22)
                            B.box(cc, ed.u * 0.2, ed.nout * 0.2, Z * (o[3] - o[2]) / 2, pw_m, skip=((2, -1), (2, 1)))
                    continue
                if kind in ("SF", "SD"):                               # shop window / shop door
                    us_, fk_ = shop_meta[o]
                    hp.shop_glazed(B, ed, o, 0.16, zg, pw_m, fk_, us_["frame"], us_["cat"],
                                   (f["osm"], main, round(float(ed.a[0]), 2), round(float(ed.a[1]), 2), round(o[0], 4),
                                    round(o[2], 2)))
                    rep["shop_windows" if kind == "SF" else "shop_doors"] = \
                        rep.get("shop_windows" if kind == "SF" else "shop_doors", 0) + 1
                    continue
                if kind == "DOOR":
                    W_, H_ = round((o[1] - o[0]) * ed.L, 2), round(o[3] - o[2], 2)
                    first = abs(W_ - dw) < 0.06 and abs(H_ - dh) < 0.06
                    ds_ = dstyle if first else ("gate" if abs(W_ - GATE[0]) < 0.06 else "double")
                    dcol_ = sty["door_c"] if first or ds_ != "gate" else (0.72, 0.73, 0.74)
                    door_m = B.mat(hp.door_kind(ds_, W_, H_), dcol_, 0.5)
                    g.build_opening(B, ed, o[:4], 0.32 if ds_ in ("slide", "portal") else 0.20, zg, pw_m, door_m)
                    zd_ = zg if gnd is None else min(max(float(np.median(gnd(ed, o[0], o[1], 1.0))), o[2] - 1.36), o[2])
                    if ds_ == "gate":                                  # (level with the yard, no steps, no canopy)
                        rep["gates"] = rep.get("gates", 0) + 1
                    else:
                        hp.entrance(B, ed, o, zd_, sty if first else dict(sty, canopy="flat", door="double"), rnd, mats)
                    if ds_ in DOOR_BIG:
                        rep["big_doors"] = rep.get("big_doors", 0) + 1
                    rep["doors"] += 1
                    continue
                w, h, sill, ncas, shut, tkind = WIN[kind]
                if kind == "SHOP":
                    rep["shop_windows"] = rep.get("shop_windows", 0) + 1
                dep = 0.14
                low_wall = base_m if base_m is not None and o[2] < z_base else pw_m
                if kind == "SHOP":
                    g.build_opening(B, ed, o[:4], dep, zg, low_wall, B.mat(tkind, sty["frame"], 0.18), None)
                else:                                                  # frame cut out + a view inside, picked
                    hp.glazed(B, ed, o, dep, zg, low_wall, tkind, sty["frame"],                  # per window
                              sill_m if kind not in ("T2", "TG") else None,
                              (f["osm"], main, round(float(ed.a[0]), 2), round(float(ed.a[1]), 2), round(o[0], 4),
                               round(o[2], 2)))
                rep["windows"] += 1
                if kind in ("T2", "TG") and o[2] < floors[0] + 0.3:           # a glass door to the garden
                    rep["garden_doors"] = rep.get("garden_doors", 0) + 1
                    if st_wall[i]:
                        rep["garden_doors_street"] = rep.get("garden_doors_street", 0) + 1
                    if i != i_back:
                        rep["garden_doors_not_back"] = rep.get("garden_doors_not_back", 0) + 1
                if kind == "T2" and o[2] > floors[0] + 0.5:                 # a balcony in front of an upper door
                    balcony_doors.append((i, o, ed))
                elif kind == "T1" and o[2] > floors[0] + 0.5:               # French window: a railing across it
                    jm = B.mat("railing", sty["railing_c"], material_=hp.cutout_material("bars", sty["railing_c"]))
                    L_ = (o[1] - o[0]) * ed.L
                    q4 = [ed.P(o[0], o[2] + 0.05, 0.06), ed.P(o[1], o[2] + 0.05, 0.06), ed.P(o[1], o[2] + 0.95, 0.06),
                          ed.P(o[0], o[2] + 0.95, 0.06)]
                    B.face(q4, jm, want=ed.nout, uv=[(0, 0), (L_, 0), (L_, 1), (0, 1)])
                    rep["juliet"] = rep.get("juliet", 0) + 1
                elif kind in ("T2", "TG") and i == i_back and terrace_door is None and main and o[2] < floors[0] + 0.3 \
                        and house_like:
                    terrace_door = (i, o, ed)
                if sty["surround"] is not None and kind in ("W2", "W1", "TG", "T2") and \
                        (base_m is None or o[2] > z_base):                 # window surround (Faschen)
                    sm = B.mat(sty["wall_kind"], sty["surround"], 0.85)
                    wd = 0.12 / ed.L
                    for (a0, a1, b0, b1) in ((o[0] - wd, o[0], o[2], o[3] + 0.12), (o[1], o[1] + wd, o[2], o[3] + 0.12),
                                             (o[0], o[1], o[3], o[3] + 0.12)):
                        B.face([ed.P(a0, b0, 0.015), ed.P(a1, b0, 0.015), ed.P(a1, b1, 0.015), ed.P(a0, b1, 0.015)],
                               sm, want=ed.nout)
                st_kind = sty["shutters"]
                if shut and st_kind in ("roller", "box"):                  # roller shutter, some partly down
                    r = rnd.random()
                    frac = 0.0 if r < 0.45 else (rnd.uniform(0.12, 0.4) if r < 0.9 else rnd.uniform(0.6, 1.0))
                    if kind in ("T2", "TG", "T1"):                         # a door fully shuttered reads as a garage
                        frac = min(frac, 0.35)
                    if frac > 0:
                        zz = o[3] - frac * (o[3] - o[2])
                        d = -ed.nout * (dep - 0.04)
                        B.face([ed.P(o[0], zz) + d, ed.P(o[1], zz) + d, ed.P(o[1], o[3]) + d, ed.P(o[0], o[3]) + d],
                               shutter_m, want=ed.nout)
                    if st_kind == "box":                                   # the shutter box on the wall (modern)
                        c = (ed.P(o[0], o[3]) + ed.P(o[1], o[3])) / 2 + ed.nout * 0.09 + Z * 0.11
                        B.box(c, ed.u * ((o[1] - o[0]) * ed.L / 2 + 0.03), ed.nout * 0.09, Z * 0.11,
                              B.mat("alu", sty["frame"], 0.45, 0.4, textured=False), skip=((1, -1),))
                elif shut and st_kind == "klapp" and kind in ("W2", "W1"):  # folding shutters beside the window
                    lw = (o[1] - o[0]) / 2
                    if o[0] - lw > 0.01 and o[1] + lw < 0.99 and all(
                            q is o or q[1] < o[0] - lw - 0.01 or q[0] > o[1] + lw + 0.01 or q[2] > o[3] or q[3] < o[2]
                            for q in ops):
                        km = B.mat("klapp", sty["klapp"], 0.6)
                        for a0, a1 in ((o[0] - lw, o[0] - 0.004), (o[1] + 0.004, o[1] + lw)):
                            B.face([ed.P(a0, o[2], 0.03), ed.P(a1, o[2], 0.03), ed.P(a1, o[3], 0.03), ed.P(a0, o[3], 0.03)],
                                   km, want=ed.nout, uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
    seat_left = 6 if use.get("seating") and main else 0               # cafe tables: on the main street wall only
    i_seat = max(sf_walls, key=lambda i: (st_wall[i], score[i])) if sf_walls else None
    for i_, ta_, tb_, zs_, zb_, us_, zgl_, td_ in shop_units:          # signs, awnings, cafe tables
        ed_ = i_ if isinstance(i_, g.Edge) else edges[i_]             # (a shop under an overhang: its back wall)
        n_seat = seat_left if (i_ == i_seat or isinstance(i_, g.Edge)) and us_["cat"] == "food" else 0
        hp.shop_dress(B, ed_, ta_, tb_, zs_, zb_, us_, zg, mats,
                      np.random.default_rng(g.stable(f["osm"], seed, "shopdress", round(float(ed_.a[0]), 2),
                                                     round(ta_, 3), main) % (2 ** 32)),
                      rep, seating=n_seat, z_awn=zgl_, t_door=td_)
        seat_left -= min(n_seat, max(1, int((tb_ - ta_) * ed_.L / 1.9))) if n_seat else 0
    edges_c = [pc["edge"] for pc in flat_pcs]
    shared_c = [pc["shared"] for pc in flat_pcs]
    ground_open = {k: [] for k in range(len(flat_pcs))}
    for k, sp in shop_spans:
        ground_open[k].append(sp)
    for i in sf_walls:                                                 # a shop front: no plinth along the wall
        for pc in per_edge[i]:
            ground_open[pc["ci"]].append((0.0, 1.0))
    if upper is None and not lod2.get("on_roof"):                      # (nothing on a roof / over a passage has one)
        tops_c = {pc["ci"]: low_z[i] + 0.55 for i in low_z for pc in per_edge[i] if pc.get("ci") is not None}
        g.build_plinth(B, Qc, edges_c, shared_c, ground_open, zg, plinth_m, h=floors[0] - zg, out=0.025,
                       holes=plinth_holes, tops=tops_c)

    # ---- garden side: terrace (awning / glass roof / pergola / privacy screen), balconies
    mats.update({
        sty["terrace"]: B.mat(sty["terrace"], sty["paving"], 0.8),
        "awning": B.mat(f"awning_{sty['awning_style']}", sty["awning"], 0.8),
        "awning_box": B.mat("alu", sty["awning_box"], 0.45, 0.4, textured=False),
        "screen": B.mat("siding", sty["screen_c"], 0.7) if sty["screen"] else None,
        "railing": B.mat("railing", sty["railing_c"], material_=hp.cutout_material(sty["railing"], sty["railing_c"]))
        if sty["railing"] in ("bars", "boards") else (mats["glass"] if sty["railing"] == "glass" else
                                                       B.mat("plaster_smooth", sty["railing_c"], 0.6)),
        "rail": B.mat("alu", sty["railing_c"] if sty["railing"] != "glass" else hp.ALU, 0.4, 0.6, textured=False),
    })
    posts_balc = None
    if balcony_doors and not flats and sty["posts"] and terrace_door is not None and \
            balcony_doors[0][0] == terrace_door[0]:
        posts_balc = balcony_doors[0]
    if terrace_door is not None:
        i, o, ed = terrace_door
        ends = (shared[(i - 1) % n], shared[(i + 1) % n])
        st2 = dict(sty)
        if posts_balc is not None:
            st2["terrace_cover"] = "none"
            st2["terrace_depth"] = max(sty["terrace_depth"], 2.6)
        if flats:
            st2["terrace_depth"], st2["screen"] = 2.2, False
        zt_ = zg if gnd is None else min(max(float(np.median(gnd(ed, o[0], o[1], 1.5))), zg), floors[0])
        hp.terrace(B, ed, o, zt_, floors[0], st2, rnd, mats, ends, rep, max_w=4.0 if flats else 5.5)
    for i, o, ed in balcony_doors:
        if posts_balc is not None and (i, o) == posts_balc[:2]:
            hp.balcony(B, ed, o, sty, mats, rnd, rep, posts_to=zg + 0.12, depth=min(max(sty["terrace_depth"], 2.6) - 0.1, 2.6))
        else:
            bw, bc = balc_w.get(o, (None, None))
            hp.balcony(B, ed, o, sty, mats, rnd, rep, width=bw if bw else (3.2 if flats else None), centre=bc)

    if lod2.get("bridge"):                                             # the passage's ceiling
        g.fill(B, [np.array([q[0], q[1], zg]) for q in Q], B.mat("plaster_smooth", shade(sty["wall"], 0.9), 0.9), want=-Z)
    # ---- roof
    own_roof = bool(sty.get("roof_seen"))                              # (2026-12-22) a flat roof in its own colours
    flat_at, flat_size = None, 4.0
    if own_roof and sty.get("roof_patches") is not None and not pitched:
        a_roof = 0.5 * abs(float(np.dot(Q[:, 0], np.roll(Q[:, 1], -1)) - np.dot(Q[:, 1], np.roll(Q[:, 0], -1))))
        if a_roof >= 120.0:
            flat_size = 4.0 if a_roof < 2500 else 5.0

            def flat_at(x, y):
                return roof_look(sty["roof_patches"](x + E0, y + N0))
    if wz is not None:
        for P_, nn_, _ in roof.p:
            wz.roof(P_, nn_)
    if pitched:
        tiles = roof_mat_
        eaves = g.build_slab_roof(B, roof, Q, shared, 0.45, 0.30, 0.24, lambda s: tiles if s >= 8 else
                                  B.mat("bitumen", g.BITUMEN, 0.8), fascia, fascia,
                                  ridge_mat=B.mat("ridge", tuple(np.asarray(sty["roof"]) * 0.85), 0.7, textured=False),
                                  gutter_mat=zinc)
        for ea, eb, nh in eaves:                                       # downpipes: one per end on long eaves
            ends = [(ea, eb), (eb, ea)] if np.linalg.norm(eb - ea) >= 9 else [(ea, eb)]
            for end, other in ends:
                dist = [float(np.hypot(*(Q[k] - end[:2]))) for k in range(n)]
                k = int(np.argmin(dist))
                if dist[k] > 1.0:
                    continue
                u_in = g.unit(np.array([*(other[:2] - end[:2]), 0.0]))
                W = np.array([Q[k][0], Q[k][1], 0.0]) + u_in * 0.3
                zgut = (ea[2] + eb[2]) / 2 - 0.14
                g.build_downpipe(B, W + nh * (0.45 + 0.065), W + nh * 0.08, zgut, zg, zinc, side=u_in)
        rep["gutters"] = len(eaves)
        # (2026-12-22) dormers where the NRW 3D model shows them (guide_parts.py; None: not known there -> at random)
        real_d = lod2.get("dormers")
        on_face = [[] for _ in roof.p]
        for q in real_d or []:
            for k, (P, nn, d) in enumerate(roof.p):
                if nn[2] < math.cos(math.radians(22)) and g.inside(q["x"] - E0, q["y"] - N0, P):
                    x_, y_ = q["x"] - E0, q["y"] - N0
                    on_face[k].append(dict(q, x=x_, y=y_, z=q["z0"] - H0,
                                           s=float(np.array([x_, y_]) @ g.unit(np.cross(Z, nn))[:2])))
                    break
        pv_face = None
        if main and rnd.random() < sty["pv_p"] and not church:                        # solar modules on the face facing south most
            cand = [(k, P, nn, d) for k, (P, nn, d) in enumerate(roof.p)
                    if not on_face[k] and math.cos(math.radians(55)) < nn[2] < math.cos(math.radians(12))]
            cand.sort(key=lambda c: -(-c[2][1] + 0.35 * abs(c[2][0])))
            pvm = B.mat("pv", (0.72, 0.73, 0.75), 0.25, 0.3)
            for k, P, nn, d in cand[:1]:                               # (built below, round the face's roof windows)
                if -nn[1] + 0.35 * abs(nn[0]) > 0.05:
                    pv_face = k
        pv_holes = []
        if attic:                                                      # roof storey: dormers or roof windows
            frame_m = B.mat("rooflight_side", ANTHRACITE, 0.5, textured=False)
            glass_m = B.mat("rooflight", ANTHRACITE, 0.2)
            want_dormer = main and rnd.random() < sty["dormer_p"] and real_d is None
            rw_size = wpick(RW_SIZES, rnd)                             # the house's roof window size and height
            rw_z = float(rnd.uniform(1.25, 1.65))
            dclad = B.mat(sty["dormer_clad"][0], sty["dormer_clad"][1], 0.8)
            droof = roof_mat_ if sty["dormer_kind"] == "gable" or sty["dormer_zinc"] is False else zinc
            for k, (P, nn, d) in enumerate(roof.p):
                if nn[2] > math.cos(math.radians(22)):
                    continue
                if k == pv_face:                                       # half of them: roof windows, the modules round them
                    if rnd.random() < PV_WINDOWS:
                        rep["roof_windows"] += roof_windows_face(B, P, nn, d, attic[0], rw_size, rw_z, rnd, frame_m, glass_m,
                                                                 len(attic) > 1, pv_holes)
                    continue
                if on_face[k] and real_dormers(B, P, nn, d, on_face[k], attic, sty, WIN, mats, rep, droof, dclad, fascia):
                    continue
                if want_dormer and nn[2] < math.cos(math.radians(30)):
                    zb_, zt_, _ = hp.dormer_heights(P, attic[0], WIN["W2"][1])
                    S, T, tl, ivs = roof_line(P, nn, d, zb_)
                    S2, T2, tl2, ivs2 = roof_line(P, nn, d, zt_ + 0.15)
                    if ivs and ivs2:
                        s0, s1 = max(ivs, key=lambda iv: iv[1] - iv[0])
                        u0, u1 = max(ivs2, key=lambda iv: iv[1] - iv[0])
                        a_, b_ = max(s0, u0) + 0.7, min(s1, u1) - 0.7
                        width = min(sty["dormer_w"] if sty["dormer_kind"] == "shed" else 2.0, b_ - a_)
                        if width >= 1.6 and hp.dormer_fits(P, nn, attic[0], width, sty["dormer_kind"], WIN["W2"][1]):
                            nd = 2 if b_ - a_ >= 2 * width + 2.5 and sty["dormer_kind"] == "gable" else 1
                            wk = WIN["W2"][5] if WIN["W2"][0] <= width - 0.5 else WIN["W1"][5]
                            for j in range(nd):
                                sc_ = (a_ + b_) / 2 if nd == 1 else a_ + width / 2 + (b_ - a_ - width) * j / (nd - 1)
                                hp.dormer(B, P, nn, d, sc_, width, attic[0], sty["dormer_kind"], mats, wk, sty["frame"],
                                          rep, droof, dclad, fascia)
                            continue
                rep["roof_windows"] += roof_windows_face(B, P, nn, d, attic[0], rw_size, rw_z, rnd, frame_m, glass_m,
                                                         len(attic) > 1)
        ch_ = main and rnd.random() < chimney_p and not church
        if pv_face is not None:
            P, nn, d = roof.p[pv_face]
            c_ = chimney_at(roof, front) if ch_ else None
            if c_ is not None:
                S_, T_, _ = hp.roof_frame(P, nn)
                pc = np.array([c_[0], c_[1], (d - nn[0] * c_[0] - nn[1] * c_[1]) / nn[2]])
                pv_holes.append((float(pc @ S_) - 0.45, float(pc @ S_) + 0.45, float(pc @ T_) - 0.55, float(pc @ T_) + 0.5))
            if hp.pv_array(B, P, nn, d, {"pv": pvm, "alu_dark": mats["alu_dark"]}, rnd, rep, pv_holes) and rep["roof_windows"] and \
                    any(q_[1] - q_[0] != 0.9 for q_ in pv_holes):
                rep["pv_round_windows"] = 1
        if ch_:
            chimney(B, roof, front, B.mat("brick", CLINKER, 0.85),
                    B.mat("cap", (0.40, 0.41, 0.42), 0.6, 0.2, textured=False),
                    B.mat("flue", (0.15, 0.15, 0.16), 0.5, textured=False))
            rep["chimney"] = 1
    elif top is None and bigf is not None:                             # big: a higher parapet, the roof's kit
        fr_ = sty["roof"] if own_roof else (bigmod.GREEN_ROOF if bigf["green"] else g.GRAVEL)
        g.build_flat_roof(B, Qc, zt_c, shared_c, B.mat(flat_kind(fr_), fr_, 0.95),
                          cop_m, parapet=bigmod.PARAPET_BIG, inner_mat=wall_m, colour_at=flat_at, size=flat_size)
        if bigf["green"]:
            rep["green_roof"] = 1

        def z_at(x, y):
            z = roof.z(x, y)
            return None if z is None else z - bigmod.PARAPET_BIG
        bigmod.roof_kit(B, Qc, z_at, cover, bigf, levels,
                        {"alu": B.mat("alu", (0.62, 0.63, 0.64), 0.45, 0.5, textured=False), "alu_dark": mats["alu_dark"],
                         "pv": B.mat("pv", (0.72, 0.73, 0.75), 0.25, 0.3), "white": B.mat("alu", (0.86, 0.86, 0.85), 0.5, 0.0,
                                                                                         textured=False),
                         "sky": B.mat("skylight", (0.74, 0.79, 0.81), 0.12, 0.0, textured=False)}, Z, rep,
                        B.mat("plaster_smooth", shade(sty["wall"], 0.78 if min(sty["wall"]) > 0.5 else 1.1), 0.8))
    elif top is None and lod2.get("terrace") and bigf is None:         # (mesh guide) the roof round a set-back storey
        cap_m = B.mat("cap", (0.55, 0.57, 0.58), 0.4, 0.6, textured=False)
        z_cap = float(max(zt_c))
        terrace_roof(B, Qc, z_cap, z_cap - g.PARAPET, shared_c, mats[sty["terrace"]], cap_m)
        if wz is not None:
            wz.roof([(q[0], q[1], z_cap - g.PARAPET) for q in Qc], (0.0, 0.0, 1.0), flat=True)
        Us = [np.asarray(r_, float)[:-1, :2] - (E0, N0) for r_ in lod2["terrace"]]
        if len(Us) == 1:
            terrace_railing(B, Qc, shared_c, Us[0], z_cap, sty, mats)
        rep["roof_terrace"] = 1
    elif top is None:
        fr_ = sty["roof"] if own_roof else g.GRAVEL
        g.build_flat_roof(B, Qc, zt_c, shared_c, B.mat(flat_kind(fr_), fr_, 0.95),
                          B.mat("cap", (0.55, 0.57, 0.58), 0.4, 0.6, textured=False), colour_at=flat_at, size=flat_size)
    else:                                                              # roof terrace and the set-back top storey
        cap_m = B.mat("cap", (0.55, 0.57, 0.58), 0.4, 0.6, textured=False)
        terrace_roof(B, Qc, z_cap, z_pav, shared_c, mats[sty["terrace"]], cap_m)
        if wz is not None:
            wz.roof([(q[0], q[1], z_pav) for q in Qc], (0.0, 0.0, 1.0), flat=True)
        U = top["ring"]
        terrace_railing(B, Qc, shared_c, U, z_cap, sty, mats)
        if cover is not None and any(shared):                          # the neighbour's wall over the terrace
            party_over_terrace(B, Q, edges, shared, U, z_cap, cover, wall_m)
        zt_u = [(roof.z(*q) or zg + eaves_z) for q in U]
        lod2u = {"ground": [[(float(x + E0), float(y + N0)) for x, y in U] + [(float(U[0][0] + E0), float(U[0][1] + N0))]],
                 "roofs": [[(float(x + E0), float(y + N0), float(z + H0)) for (x, y), z in zip(U, zt_u)]],
                 "zg": float(z_pav + H0)}
        sty_u = dict(sty, base=None, band=None, gable=None, surround=None)
        clad = dec["top_clad"]
        if clad == "white":
            sty_u.update(wall_kind="plaster_smooth", wall=(0.93, 0.93, 0.91))
        elif clad == "wood":
            sty_u.update(wall_kind="siding", wall=sty["wood"])
        elif clad == "dark":
            sty_u.update(wall_kind="plaster_smooth", wall=(0.27, 0.28, 0.30))
        elif sty["wall_kind"] in ("brick", "stone"):
            sty_u.update(wall_kind="plaster_smooth", wall=(0.90, 0.89, 0.86))
        _, rep_u = build_house(f, lod2u, nbr_rings, origin, sty_u, seed, front=front, B=B, main=False, cover=cover,
                               chimney_p=0.0, ring=lod2u["ground"][0], upper={"lower": Qc},
                               glass=glass if glass is not None and glass["mode"] == "all" else None)
        for k_, v_ in rep_u.items():
            if isinstance(v_, int) and k_ not in ("levels", "roof_levels", "shared_walls"):
                rep[k_] = rep.get(k_, 0) + v_
        rep["top_storey"] = 1
    if spans:
        rep["relief"] = sum(len(v) for v in spans.values())
    if corners:
        rep["round_corners"] = len(corners)
    return B, rep


def real_dormers(B, P, n, d, found, attic, sty, WIN, mats, rep, roof_m, clad_m, fascia):
    """the dormers the NRW 3D model shows on this roof face, each in its place and width (its storey: the roof storey
    nearest to its foot; shed or gable as the model shows it, else as it fits) -> how many were built"""
    done, last = 0, -1e9
    for q in sorted(found, key=lambda q: q["s"]):
        sc = q["s"]
        floors_ = sorted(attic, key=lambda z: abs(max(z + 0.45, float(P[:, 2].min()) + 0.5) - q["z"]))
        kinds = ["gable", "shed"] if q["gable"] and q["w"] <= 4.5 else ["shed", "gable"]
        built = False
        for zf in floors_:
            for kind in kinds:
                for win in ("W2", "W1"):
                    zb, zt, _ = hp.dormer_heights(P, zf, WIN[win][1])
                    _, _, _, iv0 = roof_line(P, n, d, zb)
                    _, _, _, iv1 = roof_line(P, n, d, zt + 0.15)
                    iv0 = [v for v in iv0 if v[0] <= sc <= v[1]]
                    iv1 = [v for v in iv1 if v[0] - 0.5 <= sc <= v[1] + 0.5]
                    if not iv0 or not iv1:
                        continue
                    lo = max(iv0[0][0], iv1[0][0], last) + 0.35
                    hi = min(iv0[0][1], iv1[0][1]) - 0.35
                    a, b = max(sc - q["w"] / 2, lo), min(sc + q["w"] / 2, hi)
                    w = b - a
                    if w < WIN[win][0] + 0.4 or w < 1.3:
                        continue
                    if kind == "gable":                                # a wide gable would stand over the ridge
                        w = min(w, max(1.3, 2 * (float(P[:, 2].max()) - 0.35 - zt) / math.tan(math.radians(40))))
                        if w < min(q["w"], b - a) * 0.6 or w < WIN[win][0] + 0.4:
                            continue
                    if not hp.dormer_fits(P, n, zf, w, kind, WIN[win][1]):
                        continue
                    hp.dormer(B, P, n, d, (a + b) / 2, w, zf, kind, mats, WIN[win][5], sty["frame"], rep, roof_m, clad_m,
                              fascia)
                    last, built = (a + b) / 2 + w / 2, True
                    break
                if built:
                    break
            if built:
                break
        done += int(built)
        rep["dormers_real" if built else "dormers_no_room"] = rep.get("dormers_real" if built else "dormers_no_room", 0) + 1
    return done


def terrace_roof(B, Q, z_cap, z_floor, shared, floor_mat, cap_mat):
    """a flat roof used as a terrace: parapet with a metal cap, paving inside (garages.build_flat_roof with a floor)"""
    n = len(Q)
    O = g.offset_ring(Q, [0.0 if shared[i] else g.CAP_OUT for i in range(n)])
    I = g.offset_ring(Q, [-g.CAP_IN] * n)
    at = lambda p, z: np.array([p[0], p[1], z])                       # noqa: E731
    for i in range(n):
        j = (i + 1) % n
        ed = g.Edge(Q[i], Q[j])
        B.face([at(O[i], z_cap), at(O[j], z_cap), at(I[j], z_cap), at(I[i], z_cap)], cap_mat, want=Z)
        if not shared[i]:
            B.face([at(O[i], z_cap), at(O[j], z_cap), at(O[j], z_cap - g.CAP_SKIRT), at(O[i], z_cap - g.CAP_SKIRT)],
                   cap_mat, want=ed.nout)
        B.face([at(I[i], z_cap), at(I[j], z_cap), at(I[j], z_floor), at(I[i], z_floor)], floor_mat, want=-ed.nout)
    g.fill(B, [at(Q[i], z_floor) for i in range(n)], floor_mat)      # on the wall ring, edge under the parapet


def party_over_terrace(B, Q, edges, shared, U, z_cap, cover, mat, step=0.25):
    """a row house with a set-back top storey: where its terrace meets a party wall, the neighbour's wall stands
    above it (left out on the neighbour's side: it counts our LoD2 roof as covering it) - built here, up to the
    neighbour's roof"""
    Ua = np.asarray(U, float)
    for i, ed in enumerate(edges):
        if not shared[i]:
            continue
        m = max(2, int(ed.L / step) + 1)
        ts = np.linspace(0.0, 1.0, m)
        runs, cur = [], []
        for t in ts:
            p_in = ed.P(t, 0.0, -0.3)[:2]                               # just inside: under the top storey?
            zc = cover(*ed.P(t, 0.0, 0.25)[:2])
            if not g.inside(p_in[0], p_in[1], Ua) and zc is not None and zc > z_cap + 0.3:
                cur.append((t, zc))
            else:
                if len(cur) >= 2:
                    runs.append(cur)
                cur = []
        if len(cur) >= 2:
            runs.append(cur)
        for run in runs:
            t0, t1 = run[0][0], run[-1][0]
            zt = min(z for _, z in run) - 0.05
            # facing our terrace (inside of this ring = -nout)
            B.face([ed.P(t0, z_cap - 0.2), ed.P(t1, z_cap - 0.2), ed.P(t1, zt), ed.P(t0, zt)], mat, want=-ed.nout)


def terrace_railing(B, Q, shared, U, z_cap, sty, mats, step=0.25):
    """the railing on the parapet where the terrace is (the top storey's ring U at least 0.6 m away)"""
    n = len(Q)
    Ua = np.asarray(U, float)
    cU = Ua.mean(0)

    def far(p):
        if g.inside(p[0], p[1], Ua):
            return False
        return min(g.seg_dist(p, Ua[k], Ua[(k + 1) % len(Ua)]) for k in range(len(Ua))) >= 0.6
    I = g.offset_ring(Q, [-0.06] * n)
    for i in range(n):
        if shared[i]:
            continue
        a, b = I[i], I[(i + 1) % n]
        L = float(np.hypot(*(b - a)))
        m = max(2, int(L / step) + 1)
        pts = [a + (b - a) * k / (m - 1) for k in range(m)]
        run = []
        for p in pts + [None]:
            if p is not None and far(p):
                run.append(p)
                continue
            if len(run) >= 2 and float(np.hypot(*(run[-1] - run[0]))) >= 0.5:
                P3 = [np.array([q[0], q[1], z_cap]) for q in (run[0], run[-1])]
                glass = sty["railing"] in ("panel", "boards")           # a roof terrace: glass, not a closed box
                hp.railing(B, P3, z_cap, 0.9, mats["glass"] if glass else mats["railing"], mats["rail"],
                           "glass" if glass else sty["railing"],
                           lambda a_, b_: np.array([*((a_ + b_) / 2)[:2] - cU, 0.0]))
            run = []


# roof windows: sizes (w, h along the slope; weights) and layouts per roof face (weights)
RW_SIZES = [((0.78, 1.40), 40), ((0.66, 1.18), 18), ((0.94, 1.40), 15), ((0.78, 1.18), 12), ((1.14, 1.40), 8),
            ((0.55, 0.98), 7)]
RW_LAYOUTS = [("centre", 18), ("off", 18), ("pair", 15), ("two", 17), ("three", 9), ("two_one", 13), ("one_one", 10)]


def rw_span(P, nn, d, T, t, h, margin, top_keep=0.35):
    """the s-range for the centre of a roof window of height h centred at t (along the slope) that keeps margin
    from the face's sides and top_keep (m, height) under the ridge, or None"""
    z_lo, z_hi = T[2] * (t - h / 2) + nn[2] * d, T[2] * (t + h / 2) + nn[2] * d
    if z_hi + top_keep > float(P[:, 2].max()) or z_lo < float(P[:, 2].min()) + 0.3:
        return None
    lo, hi = -1e9, 1e9
    for z in (z_lo, z_hi):
        ivs = roof_line(P, nn, d, z)[3]
        if not ivs:
            return None
        a, b = max(ivs, key=lambda v: v[1] - v[0])
        lo, hi = max(lo, a + margin), min(hi, b - margin)
    return (lo, hi) if hi >= lo else None


PV_WINDOWS = 0.55            # of the roofs with solar modules and a used roof storey: roof windows among the modules


def roof_windows_face(B, P, nn, d, z_floor, size, z_off, rnd, frame_m, glass_m, two_storeys=False, taken=None):
    """the roof windows of one roof face, laid out like people put them in: one in the middle or off to a side,
    a coupled pair, two apart, three in a row, two with one above (a second roof storey / the gallery), one above
    the other; the lower row z_off over the roof storey's floor -> number placed"""
    S = g.unit(np.cross(Z, nn))
    T = np.cross(nn, S)
    zmin = float(P[:, 2].min())
    low = None
    for w, h in (size, (0.66, 1.18), (0.55, 0.98)):                   # a smaller one where the house's size fails
        zc = max(z_floor + z_off, zmin + 0.35 + T[2] * h / 2)          # (not over the gutter: up the slope)
        t0 = (zc - nn[2] * d) / T[2]
        low = rw_span(P, nn, d, T, t0, h, 0.45 + w / 2)
        if low is not None:
            break
    if low is None:
        return 0
    a, b = low
    span, mid = b - a, (a + b) / 2
    wu, hu = min(w, 0.78), min(h, 1.18)                               # the upper row: smaller windows
    tu = t0 + h / 2 + rnd.uniform(0.45, 0.9) + hu / 2
    up = rw_span(P, nn, d, T, tu, hu, 0.45 + wu / 2, top_keep=0.6)
    ok = {"centre": True, "off": span >= 1.0, "pair": span >= w + 0.15, "two": span >= 2 * w + 1.0,
          "three": span >= 3 * w + 1.4, "two_one": up is not None and span >= w + 0.15,
          "one_one": up is not None}
    opts = [(k, wt * (3 if two_storeys and k in ("two_one", "one_one") else 1)) for k, wt in RW_LAYOUTS if ok[k]]
    layout = wpick(opts, rnd)
    lower, upper = [], []
    if layout == "centre":
        lower = [mid]
    elif layout == "off":
        f = rnd.uniform(0.0, 0.3)
        lower = [a + span * f if rnd.random() < 0.5 else b - span * f]
    elif layout in ("pair", "two_one"):
        if layout == "two_one" and span >= 2 * w + 1.0 and rnd.random() < 0.5:
            half = rnd.uniform(w / 2 + 0.5, span / 2)                  # the two lower ones apart
        else:
            half = (w + min(rnd.uniform(0.12, 0.45), span - w)) / 2    # a coupled pair
        c = mid if rnd.random() < 0.6 or b - half <= a + half else rnd.uniform(a + half, b - half)
        lower = [c - half, c + half]
        if layout == "two_one":
            upper = [min(max(c, up[0]), up[1])]
    elif layout == "two":
        lower = [a + span * rnd.uniform(0.0, 0.25), b - span * rnd.uniform(0.0, 0.25)]
    elif layout == "three":
        if rnd.random() < 0.5:                                         # evenly along the face
            lower = [a + span * k / 2 for k in range(3)]
        else:                                                          # a tight row of three
            gp = rnd.uniform(0.15, 0.4)
            c = mid if rnd.random() < 0.6 else rnd.uniform(a + w + gp, b - w - gp)
            c = min(max(c, a + w + gp), b - w - gp)
            lower = [c - w - gp, c, c + w + gp]
    else:                                                              # one above the other
        c = mid if rnd.random() < 0.5 else rnd.uniform(a, b)
        lower = [c]
        cu = c if rnd.random() < 0.6 else c + rnd.choice([-1, 1]) * rnd.uniform(0.3, 1.0)
        upper = [min(max(cu, up[0]), up[1])]
    n = 0
    for row, (tt, ww, hh) in ((lower, (t0, w, h)), (upper, (tu, wu, hu))):
        for sc in row:
            roof_window(B, S * sc + T * tt + nn * d, S, T, nn, frame_m, glass_m, ww, hh)
            if taken is not None:                                      # (its place along / up the slope: solar modules)
                taken.append((sc - ww / 2 - 0.08, sc + ww / 2 + 0.08, tt - hh / 2 - 0.08, tt + hh / 2 + 0.08))
            n += 1
    return n


def roof_window(B, c, S, T, n, frame_m, glass_m, w=0.78, h=1.40):
    """a roof window: a low box on the roof plane, glass on top"""
    a, b = S * w / 2, T * h / 2
    top = c + n * 0.10
    bot = c - n * 0.03
    q = [(-a - b), (a - b), (a + b), (-a + b)]
    B.face([top + v for v in q], glass_m, want=n, uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
    for i in range(4):
        j = (i + 1) % 4
        mid = (q[i] + q[j]) / 2
        B.face([bot + q[i], bot + q[j], top + q[j], top + q[i]], frame_m, want=mid)


def chimney_at(roof, front):
    """where the chimney stands: beside the ridge, on the slope away from the street -> (x, y, top of the ridge, u, side)"""
    best = None
    for P, n, _ in roof.p:
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            if abs(a[2] - b[2]) < 0.1 and np.linalg.norm(b - a) > 2 and (best is None or a[2] > best[0]):
                best = (float(a[2]), a, b)
    if best is None:
        return None
    ztop, a, b = best
    u = g.unit(np.array([*(b - a)[:2], 0.0]))
    side = np.array([-u[1], u[0], 0.0])
    if front is not None and side[:2] @ front > 0:
        side = -side
    p = a + (b - a) * 0.3 + side * 0.75
    return p[0], p[1], ztop, u, side


def chimney(B, roof, front, brick_m, cap_m, flue_m):
    """a chimney beside the ridge, on the slope away from the street"""
    q = chimney_at(roof, front)
    if q is None:
        return
    x, y, ztop, u, side = q
    p = np.array([x, y])
    zr = roof.z(p[0], p[1])
    if zr is None:
        return
    s = 0.30
    c = np.array([p[0], p[1], (zr - 0.4 + ztop + 0.6) / 2])
    hz = (ztop + 0.6 - (zr - 0.4)) / 2
    B.box(c, u * s, side * s, Z * hz, brick_m, skip=((2, -1), (2, 1)))
    B.box(np.array([p[0], p[1], ztop + 0.63]), u * (s + 0.05), side * (s + 0.05), Z * 0.03, cap_m, skip=((2, -1),))
    B.tube(np.array([p[0], p[1], ztop + 0.66]), np.array([p[0], p[1], ztop + 0.9]), g.round_section(0.08), flue_m, caps=True)


# ----------------------------------------------------------------------------- the whole area (place_area.py --procedural)

# colours by the era of the buildings around (Zensus 100 m cell -> describe.ERA_STYLE): (sRGB 0-1, weight)
WALLS = {
    "late": [((0.92, 0.91, 0.88), 30), ((0.91, 0.88, 0.80), 14), ((0.84, 0.84, 0.82), 8), ((0.93, 0.87, 0.69), 8),
             ((0.92, 0.80, 0.67), 5), ((0.88, 0.82, 0.74), 6), ((0.52, 0.27, 0.20), 11), ((0.40, 0.26, 0.21), 9),
             ((0.60, 0.35, 0.24), 5)],
    "modern": [((0.93, 0.93, 0.91), 40), ((0.84, 0.84, 0.83), 20), ((0.45, 0.45, 0.46), 8), ((0.88, 0.85, 0.79), 10),
               ((0.52, 0.27, 0.20), 10), ((0.40, 0.36, 0.33), 6)],
    "postwar": [((0.89, 0.85, 0.75), 20), ((0.92, 0.88, 0.72), 15), ((0.85, 0.84, 0.80), 15), ((0.86, 0.78, 0.68), 12),
                ((0.88, 0.86, 0.82), 10), ((0.52, 0.27, 0.20), 14), ((0.40, 0.26, 0.21), 10)],
    "rebuilt": [((0.88, 0.82, 0.70), 20), ((0.85, 0.76, 0.64), 15), ((0.90, 0.86, 0.74), 15), ((0.80, 0.70, 0.60), 10),
                ((0.84, 0.84, 0.80), 10), ((0.52, 0.27, 0.20), 10)],
    "oldtown": [((0.90, 0.87, 0.80), 20), ((0.85, 0.78, 0.66), 15), ((0.92, 0.88, 0.75), 15), ((0.78, 0.72, 0.62), 15),
                ((0.70, 0.64, 0.55), 10)],
    "de": [((0.90, 0.88, 0.82), 25), ((0.88, 0.84, 0.72), 15), ((0.84, 0.84, 0.81), 15), ((0.52, 0.27, 0.20), 20),
           ((0.40, 0.26, 0.21), 15)],
}
ROOFS = {
    "late": [((0.22, 0.22, 0.24), 30), ((0.55, 0.24, 0.17), 18), ((0.33, 0.23, 0.19), 20), ((0.36, 0.25, 0.26), 14),
             ((0.43, 0.19, 0.14), 18)],
    "modern": [((0.20, 0.20, 0.22), 65), ((0.32, 0.32, 0.34), 20), ((0.50, 0.22, 0.16), 15)],
    "postwar": [((0.50, 0.24, 0.18), 30), ((0.36, 0.24, 0.19), 25), ((0.24, 0.24, 0.26), 25), ((0.43, 0.19, 0.14), 20)],
    "oldtown": [((0.55, 0.26, 0.18), 45), ((0.21, 0.22, 0.25), 35), ((0.45, 0.22, 0.16), 20)],
}
ROOFS["rebuilt"] = ROOFS["de"] = ROOFS["postwar"]
DOORS = [((0.23, 0.25, 0.27), 40), ((0.92, 0.92, 0.90), 22), ((0.40, 0.27, 0.17), 15), ((0.45, 0.16, 0.14), 10),
         ((0.30, 0.36, 0.42), 8), ((0.25, 0.33, 0.26), 5)]
FRAME_DARK = (0.25, 0.26, 0.28)
NOT_SHOP = {"charging_station", "bicycle_parking", "parking", "parking_entrance", "vending_machine", "post_box",
            "recycling", "waste_basket", "bench", "telephone", "drinking_water"}


def pick(options, rng):
    w = np.array([o[1] for o in options], float)
    return tuple(options[int(rng.choice(len(options), p=w / w.sum()))][0])


def inside_np(px, py, P):
    """points (arrays) inside the closed ring P (even-odd)"""
    P = np.asarray(P, float)
    if not np.allclose(P[0], P[-1], rtol=0, atol=1e-6):
        P = np.vstack([P, P[:1]])
    res = np.zeros(len(px), bool)
    for (ax, ay), (bx, by) in zip(P[:-1, :2], P[1:, :2]):
        c = (ay > py) != (by > py)
        xi = (bx - ax) * (py - ay) / np.where(by - ay == 0, 1e-12, by - ay) + ax
        res ^= c & (px < xi)
    return res


def ring_area(R):
    R = np.asarray(R, float)
    R = R - R[0]                                                       # near 0: no float trouble
    return abs(0.5 * float(R[:-1, 0] @ R[1:, 1] - R[1:, 0] @ R[:-1, 1]))


def split_parts(b):
    """one LoD2 building -> its parts: {"id", "ring", "roofs", "zg"} (a roof face goes to the part its corners
    lie in; a part without roof faces is left out)"""
    rings = [[tuple(q) for q in r] for r in b["ground"]]
    if len(rings) == 1:
        return [{"id": b["id"], "ring": rings[0], "roofs": b["roofs"], "zg": b["zg"]}]
    parts = [{"id": f"{b['id']}#{k}", "ring": r, "roofs": [], "zg": b["zg"]} for k, r in enumerate(rings)]
    for poly in b["roofs"]:
        P = np.asarray(poly, float)[:, :2]
        pts = np.vstack([P, P.mean(0)[None]])
        o = P[0]
        score = [int(inside_np(pts[:, 0] - o[0], pts[:, 1] - o[1], np.asarray(r, float) - o).sum()) for r in rings]
        k = int(np.argmax(score))
        if score[k] == 0:
            c = P.mean(0)
            k = int(np.argmin([g.edge_dist(*(c - o), np.asarray(r, float) - o) for r in rings]))
        parts[k]["roofs"].append(poly)
    return [p for p in parts if p["roofs"]]


def assign_parts(buildings, lod2s, min_share=0.4, step=0.5):
    """every LoD2 part -> the census building whose OSM outline covers most of it (>= 40 % of the part)
    -> ({osm: [part]}, [parts nobody has])"""
    bb = []
    for f in buildings:
        O = np.asarray(f["outer"][0], float)
        bb.append((O.min(0), O.max(0)))
    lo_all = np.min([b[0] for b in bb], 0) - 30
    hi_all = np.max([b[1] for b in bb], 0) + 30
    out, rest = {}, []
    for b in lod2s:
        for part in split_parts(b):
            R = np.asarray(part["ring"], float)
            lo, hi = R.min(0), R.max(0)
            if (hi < lo_all).any() or (lo > hi_all).any():
                continue
            gx, gy = np.meshgrid(np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step))
            gx, gy = gx.ravel() - lo[0], gy.ravel() - lo[1]
            m = inside_np(gx, gy, R - lo)
            gx, gy = gx[m], gy[m]
            if not len(gx):
                continue
            best = None
            for f, (blo, bhi) in zip(buildings, bb):
                if bhi[0] < lo[0] or blo[0] > hi[0] or bhi[1] < lo[1] or blo[1] > hi[1]:
                    continue
                k = int(inside_np(gx, gy, np.asarray(f["outer"][0], float) - lo).sum())
                if k and (best is None or k > best[0]):
                    best = (k, f["osm"])
            if best and best[0] >= min_share * len(gx):
                out.setdefault(best[1], []).append(part)
            else:
                rest.append(part)
    return out, rest


def absorbed_by(buildings, parts_of, share=0.6, step=0.5):
    """census buildings that got no LoD2 part of their own but stand inside another building's part: one LoD2
    building over several OSM houses goes whole to the house covering most of it (assign_parts), which builds the
    whole block -> {osm: that house}. Built as well, they put a windowless box on the block's facade (40 in the
    inner ring, 2026-12-08); they are left out now, and their outline no longer counts as a neighbour"""
    owned = []
    for k, lst in parts_of.items():
        for p in lst:
            R = np.asarray(p["ring"], float)[:, :2]
            owned.append((k, R, R.min(0), R.max(0)))
    out = {}
    for f in buildings:
        if f.get("type") == "G" or parts_of.get(f["osm"]):
            continue
        O = np.asarray(f["outer"][0], float)[:, :2]
        lo, hi = O.min(0), O.max(0)
        gx, gy = np.meshgrid(np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step))
        gx, gy = gx.ravel() - lo[0], gy.ravel() - lo[1]
        m = inside_np(gx, gy, O - lo)
        gx, gy = gx[m], gy[m]
        if not len(gx):
            continue
        best = None
        for k, R, rlo, rhi in owned:
            if k == f["osm"] or (rhi < lo).any() or (rlo > hi).any():
                continue
            c = float(inside_np(gx, gy, R - lo).mean())
            if best is None or c > best[0]:
                best = (c, k)
        if best and best[0] >= share:
            out[f["osm"]] = best[1]
    return out


def basement_fit(f, part, bsm, style=None):
    """the row's basement windows (style_plan) for one building, or None: 2-3 storeys only (counted as build_house
    does, from the main part); a raised ground floor only as high as lets the storeys keep RAISED_FH - lower than
    RAISED_MIN: a light well at the usual height instead"""
    roof = g.Roof([[tuple(float(v) for v in q) for q in p] for p in part["roofs"]])
    if not roof:
        return None
    pitched = roof.pitched()
    eaves = min(float(P[:, 2].min()) for P, _, _ in roof.p) - part["zg"]
    top = roof.top() - part["zg"]
    tags = f.get("tags", {})
    try:
        levels = max(1, int(float(tags.get("building:levels"))))
    except (TypeError, ValueError):
        levels = count_storeys(storey_model(f), eaves, Z0, pitched, style)
    if levels not in BASEMENT_LEVELS:
        return None
    try:
        roof_levels = int(float(tags.get("roof:levels")))
    except (TypeError, ValueError):
        roof_levels = 1 if pitched and top - eaves > 2.6 else 0
    out = dict(bsm)
    if out["type"] == "raised" and STEPS < 3:                         # (2026-12-21) a raised ground floor needs
        out.update(type="well", z0=Z0, h=WELL_H)                       # 4-6 steps: light wells instead
    if out["type"] == "raised":
        z0 = min(out["z0"], eaves - (1.0 if roof_levels else 0.35) - RAISED_FH * levels)
        if z0 < RAISED_MIN:
            out.update(type="well", z0=Z0, h=WELL_H)
        else:
            out["z0"] = round(float(z0), 2)
    return out


def synth_part(f, zg):
    """no LoD2: the OSM outline with a roof made from OSM (storeys, roof shape) - gabled along the long side"""
    tags = f.get("tags", {})
    try:
        levels = max(1, int(float(tags.get("building:levels"))))
    except (TypeError, ValueError):
        levels = 2
    ring = [tuple(q) for q in f["outer"][0]]
    P = np.asarray(ring[:-1], float)
    c = P.mean(0)
    u = np.array([math.sin(math.radians(f.get("axis_deg") or 0)), math.cos(math.radians(f.get("axis_deg") or 0))])
    v = np.array([-u[1], u[0]])
    pu, pv = (P - c) @ u, (P - c) @ v
    u0, u1, v0, v1 = pu.min() - 0.01, pu.max() + 0.01, pv.min() - 0.01, pv.max() + 0.01
    eaves = zg + (f.get("h_eaves") or Z0 + levels * 2.75 + 0.35)
    W = lambda a, b, z: (float(c[0] + u[0] * a + v[0] * b), float(c[1] + u[1] * a + v[1] * b), float(z))
    shape = tags.get("roof:shape") or ("flat" if tags.get("building") in ("apartments", "industrial", "office")
                                       else "gabled")
    if shape == "flat" or v1 - v0 < 4:
        top = zg + (f.get("h_top") or eaves - zg)
        roofs = [[W(u0, v0, top), W(u1, v0, top), W(u1, v1, top), W(u0, v1, top)]]
    else:
        vm = (v0 + v1) / 2
        ridge = zg + f["h_top"] if f.get("h_top") and zg + f["h_top"] > eaves + 1 else \
            eaves + (v1 - v0) / 2 * math.tan(math.radians(40))
        roofs = [[W(u0, v0, eaves), W(u1, v0, eaves), W(u1, vm, ridge), W(u0, vm, ridge)],
                 [W(u0, v1, eaves), W(u0, vm, ridge), W(u1, vm, ridge), W(u1, v1, eaves)]]
    return {"id": None, "ring": ring, "roofs": roofs, "zg": zg}


class Cover:
    """roofs of everything around, as a height field (scene frame): what stands in front of a wall"""
    def __init__(self, cell=8.0):
        self.items, self.grid, self.cell = [], {}, cell

    def add(self, key, polys):
        for P, n, d in g.Roof(polys).p:
            lo, hi = P[:, :2].min(0), P[:, :2].max(0)
            k = len(self.items)
            self.items.append((key, P, n, d, lo, hi))
            for i in range(int(lo[0] // self.cell), int(hi[0] // self.cell) + 1):
                for j in range(int(lo[1] // self.cell), int(hi[1] // self.cell) + 1):
                    self.grid.setdefault((i, j), []).append(k)

    def z(self, x, y, skip=()):
        best = None
        for k in self.grid.get((int(x // self.cell), int(y // self.cell)), ()):
            key, P, n, d, lo, hi = self.items[k]
            if key in skip or x < lo[0] or y < lo[1] or x > hi[0] or y > hi[1]:
                continue
            if g.inside(x, y, P):
                zz = (d - n[0] * x - n[1] * y) / n[2]
                best = zz if best is None else max(best, zz)
        return best


def entrances_of(cen):
    """osm id -> [(E, N)] of the entrance nodes on the building outline (areas/<area>/osm.json)"""
    path = HERE / "areas" / str(cen.get("area")) / "osm.json"
    if not path.exists():
        return {}
    osm = json.loads(path.read_text(encoding="utf-8"))
    nodes = {e["id"]: e for e in osm.get("elements", []) if e["type"] == "node"}
    U = np.asarray(cen["utm"][:4], float)                              # lat/lon -> UTM: affine from the box corners
    s, w, n_, e = cen["box"]
    LL = np.array([(s, w), (s, e), (n_, e), (n_, w)], float)
    M, *_ = np.linalg.lstsq(np.hstack([LL - LL[0], np.ones((4, 1))]), U, rcond=None)
    out = {}
    for el in osm.get("elements", []):
        if el["type"] != "way" or "building" not in (el.get("tags") or {}):
            continue
        pts = []
        for nid in el.get("nodes", []):
            nd = nodes.get(nid)
            if nd and "entrance" in (nd.get("tags") or {}):
                pts.append(tuple(np.array([nd["lat"] - LL[0][0], nd["lon"] - LL[0][1], 1.0]) @ M))
        if pts:
            out[f"way/{el['id']}"] = pts
    return out


# ----------------------------------------------------------------------------- heights LoD2 does not have (2026-12-18)
# LoD2 says how it got a roof height (describe.lod2_sources): measured (laser, photogrammetry) or not (by hand, a
# standard value, from the storeys). Not measured can be far off: the C&A / Arosa hotel at Westernmauer 38 is ONE
# 17 m box in LoD2 (height by hand) - the 46 m hotel tower on it is missing; the Libori Galerie (a 3-4 storey mall)
# has 6 m. Two fixes, both on the building's parts before it is built:
#   OSM building:part   a part OSM gives a height / storeys for, clearly over LoD2 there -> a part of its own on top
#   NRW mesh            (mesh_heights.py: the top of the photogrammetric mesh, 1 m grid) a roof height not measured
#                       moves to the mesh's (the level most of the roof is at: the mode of mesh - LoD2); a clearly
#                       higher block on it becomes a part on the roof. Measured heights the mesh contradicts are
#                       only reported (lod2_check.json).
#   OSM building:levels (2026-12-21) the outline's storeys count the BASE of a building with taller parts: C&A /
#                       Arosa is building:levels=3 (the shop floors) + the hotel tower as a building:part + a car park
#                       block (~27 m) OSM does not draw. The base keeps LoD2's height when the storeys fit it, the
#                       mesh's level would not fit them, and the mesh shows the LoD2 level too; the higher level
#                       becomes a block on the roof (below) instead of lifting the whole roof.
OSM_PART_MIN_M2 = 30.0              # smaller OSM parts (spires, turrets) are left to LoD2 / the landmark models
OSM_PART_OVER = 3.0                 # m: an OSM part this much over LoD2 is built
STOREY_OSM = 3.1                    # m a storey when OSM gives storeys but no height
MESH_SHIFT = 2.5                    # m: a roof height not measured moves when the mesh disagrees this much
MESH_TOWER_OVER = 4.0               # m: a block of the mesh this much over the roof ...
MESH_TOWER_MIN_CELLS = 60           # ... over at least this many m2, ...
MESH_TOWER_MIN_SIDE = 4.0           # ... at least this wide, ...
MESH_TOWER_FILL = 0.6               # ... filling its rectangle this well -> a part on the roof
CHECK_OVER, CHECK_SHARE = 4.0, 0.25  # measured heights: reported when > 4 m off on > 25 % of the roof
LEVELS_KEEP_SHARE = 0.15            # the LoD2 level must hold this share of the roof (mesh within 2.5 m) to be kept
STOREY_FIT_MIN = 2.4                # m a storey (wall / OSM storeys) ...
STOREY_FIT_MAX = {"department_store": 6.0, "retail": 6.0}   # ... up to this by use (else 4.6): shop floors are tall


def levels_fit(f, wall):
    """does the outline's OSM building:levels fit this wall height (m from the ground to the eaves)?
    -> (levels, m a storey, fits) or None (no levels)"""
    try:
        lv = max(1, int(float((f.get("tags") or {}).get("building:levels"))))
    except (TypeError, ValueError):
        return None
    per = (wall - 0.5) / lv                                            # (0.5: floor slab / parapet / knee)
    hi = STOREY_FIT_MAX.get((f.get("use") or {}).get("kind"), 4.6)
    return lv, per, STOREY_FIT_MIN <= per <= hi


def ll_to_utm_fn(cen):
    """an affine map (lat, lon) -> UTM from the area box corners"""
    U = np.asarray(cen["utm"][:4], float)
    s, w, n, e = cen["box"]
    L = np.array([(s, w), (s, e), (n, e), (n, w)], float)
    M, *_ = np.linalg.lstsq(np.hstack([L - L[0], np.ones((4, 1))]), U, rcond=None)
    return lambda lat, lon: tuple(np.array([lat - L[0][0], lon - L[0][1], 1.0]) @ M)


def osm_building_parts(cen):
    """OSM building:part ways with a height or storeys -> [{"id", "ring" (UTM), "height", "levels", "min_height",
    "name"}] (areas/<area>/osm.json)"""
    path = HERE / "areas" / str(cen.get("area")) / "osm.json"
    if not path.exists():
        return []
    osm = json.loads(path.read_text(encoding="utf-8"))
    nodes = {e["id"]: e for e in osm.get("elements", []) if e["type"] == "node"}
    try:
        import mapgen_area                                             # the exact projection
        to_utm = mapgen_area.to_utm32
    except Exception:                                                  # noqa: BLE001
        to_utm = ll_to_utm_fn(cen)

    def num(v):
        try:
            return float(str(v).lower().replace("m", "").replace(",", ".").strip())
        except (TypeError, ValueError):
            return None
    out = []
    for el in osm.get("elements", []):
        t = el.get("tags") or {}
        if el["type"] != "way" or not t.get("building:part") or t.get("building:part") in ("no", "roof"):
            continue
        h, lv = num(t.get("height")), num(t.get("building:levels"))
        if h is None and lv is None:
            continue
        pts = [nodes[i] for i in el.get("nodes", []) if i in nodes]
        if len(pts) < 4:
            continue
        R = [to_utm(p["lat"], p["lon"]) for p in pts]
        out.append({"id": f"way/{el['id']}", "ring": R, "height": h, "levels": lv,
                    "min_height": num(t.get("min_height")), "name": t.get("name"), "tags": t})
    return out


def _ring_dist(X, Y, R):
    """distance of points to a ring's edges"""
    R = np.asarray(R, float)[:, :2]
    d = np.full(np.shape(X), np.inf)
    for k in range(len(R)):
        a, b = R[k], R[(k + 1) % len(R)]
        e = b - a
        L2 = float(e @ e) or 1e-12
        t = np.clip(((X - a[0]) * e[0] + (Y - a[1]) * e[1]) / L2, 0, 1)
        d = np.minimum(d, np.hypot(X - a[0] - t * e[0], Y - a[1] - t * e[1]))
    return d


def roof_z_at(roofs, X, Y):
    """the highest roof face over each point (NaN where there is none) - planes through the LoD2 roof polygons"""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    Z = np.full(X.shape, np.nan)
    for poly in roofs:
        P = np.asarray(poly, float)
        if len(P) < 3:
            continue
        lo, hi = P[:, :2].min(0), P[:, :2].max(0)
        box = (X >= lo[0]) & (X <= hi[0]) & (Y >= lo[1]) & (Y <= hi[1])
        if not box.any():
            continue
        m = np.zeros(X.shape, bool)
        m[box] = inside_np(X[box], Y[box], P[:, :2])
        if not m.any():
            continue
        n = np.sum(np.cross(P, np.roll(P, -1, 0)), 0)
        if abs(n[2]) < 1e-9:
            z = np.full(X.shape, P[:, 2].max())
        else:
            z = np.clip(P[0, 2] - (n[0] * (X - P[0, 0]) + n[1] * (Y - P[0, 1])) / n[2], P[:, 2].min(), P[:, 2].max())
        Z[m] = np.fmax(Z[m], z[m])
    return Z


def _hull(P):
    P = sorted(map(tuple, P))
    if len(P) < 3:
        return np.asarray(P, float)

    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, up = half(P), half(P[::-1])
    return np.asarray(lo[:-1] + up[:-1], float)


def min_rect(P, pad=0.5):
    """the smallest rectangle round points (rotating calipers over the hull), grown by pad -> 4 corners, area"""
    H = _hull(P)
    best = None
    for k in range(len(H)):
        e = H[(k + 1) % len(H)] - H[k]
        if not e.any():
            continue
        u = e / np.hypot(*e)
        v = np.array([-u[1], u[0]])
        a, b = H @ u, H @ v
        area = (a.max() - a.min() + 2 * pad) * (b.max() - b.min() + 2 * pad)
        if best is None or area < best[0]:
            best = (area, u, v, a.min() - pad, a.max() + pad, b.min() - pad, b.max() + pad)
    if best is None:
        return None, 0.0
    area, u, v, a0, a1, b0, b1 = best
    return [tuple(u * a + v * b) for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))], area


def _components(ix, iy):
    """4-connected groups of grid cells -> [indices]"""
    at = {(int(x), int(y)): k for k, (x, y) in enumerate(zip(ix, iy))}
    seen, out = set(), []
    for start in at:
        if start in seen:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            c = stack.pop()
            comp.append(at[c])
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = (c[0] + d[0], c[1] + d[1])
                if q in at and q not in seen:
                    seen.add(q)
                    stack.append(q)
        out.append(comp)
    return out


def _fill_holes(E, N, z, have, want, reach=6.0):
    """z on the 1 m cells: the cells in want without a value take the nearest value of a cell in have (within reach m)
    - the mesh is the highest VERTEX per cell, so a big flat roof is only known along its edges"""
    out = z.copy()
    H = np.nonzero(want & ~have & ~np.isfinite(z))[0]
    Pe, Pn, Pz = E[have], N[have], z[have]
    if not len(H) or not len(Pz):
        return out
    for s in range(0, len(H), 400):
        i = H[s:s + 400]
        d = np.hypot(E[i, None] - Pe[None], N[i, None] - Pn[None])
        j = d.argmin(1)
        near = d[np.arange(len(i)), j] <= reach
        out[i[near]] = Pz[j[near]]
    return out


def _mesh_blocks(roofs, E, N, Z, dz):
    """blocks of the mesh standing out of the roof (cells E, N with mesh top Z, dz = Z - roof) -> [(rect, base, top,
    cells)]: >= MESH_TOWER_OVER over it, >= MESH_TOWER_MIN_CELLS m2, >= MESH_TOWER_MIN_SIDE wide, filling its
    rectangle >= MESH_TOWER_FILL"""
    hi_ = dz > MESH_TOWER_OVER
    if hi_.sum() < MESH_TOWER_MIN_CELLS:
        return []
    Eh, Nh, Zh = E[hi_], N[hi_], Z[hi_]
    out = []
    for comp in _components(np.floor(Eh), np.floor(Nh)):
        if len(comp) < MESH_TOWER_MIN_CELLS:
            continue
        rect, area = min_rect(np.c_[Eh[comp], Nh[comp]])
        if rect is None or area <= 0 or len(comp) / area < MESH_TOWER_FILL:
            continue
        rr = np.asarray(rect)
        if min(np.hypot(*(rr[1] - rr[0])), np.hypot(*(rr[2] - rr[1]))) < MESH_TOWER_MIN_SIDE:
            continue
        base = float(np.nanmax(roof_z_at(roofs, rr[:, 0].mean(keepdims=True), rr[:, 1].mean(keepdims=True))))
        top = float(np.median(Zh[comp]))
        if not np.isfinite(base) or top < base + MESH_TOWER_OVER:
            continue
        out.append((rect, base, top, len(comp)))
    return out


def part_roof(p):
    """a LoD2 part's roof as build_house sees it, in a frame at its first corner -> (garages.Roof, x0, y0)"""
    x0, y0 = p["ring"][0][:2]
    return g.Roof([[(x - x0, y - y0, z) for x, y, z in q] for q in p["roofs"]]), x0, y0


def bridge_part(f, p, clear=3.8, share=0.6):
    """a part standing over a passage (ALKIS / OSM passages, overhangs on >= 60 % of it): it starts over the passage,
    closed below, instead of walls with openings on all sides one looks into the house through (2026-12-22)"""
    use = f.get("use") or {}
    if p.get("on_roof") or not use:
        return p
    R = np.asarray(p["ring"], float)[:, :2]
    lo, hi = R.min(0), R.max(0)
    X, Y = np.meshgrid(np.arange(lo[0] + 0.25, hi[0], 0.5), np.arange(lo[1] + 0.25, hi[1], 0.5))
    X, Y = X.ravel(), Y.ravel()
    ins = inside_np(X, Y, R)
    if ins.sum() < 8:
        return p
    m = np.zeros(int(ins.sum()), bool)
    for q in use.get("parts", []) or []:
        if q.get("kind") in ("passage", "overhang"):
            m |= inside_np(X[ins], Y[ins], np.asarray(q["ring"], float)[:, :2])
    for line in use.get("passages", []) or []:                         # OSM passages: 3 m wide
        L_ = np.asarray(line, float)[:, :2]
        for a, b in zip(L_[:-1], L_[1:]):
            e = b - a
            t = np.clip(((X[ins] - a[0]) * e[0] + (Y[ins] - a[1]) * e[1]) / max(float(e @ e), 1e-9), 0, 1)
            m |= np.hypot(X[ins] - a[0] - t * e[0], Y[ins] - a[1] - t * e[1]) <= 1.5
    low = min(z for q in p["roofs"] for _, _, z in q)
    if m.mean() < share or low < p["zg"] + clear + 2.4:
        return p
    return dict(p, zg=float(p["zg"] + clear), bridge=True, on_roof=True)


def upper_of(p, parts, origin):
    """build_house's `upper` for a set-back top storey from the mesh guide: the ring of the part it stands on"""
    c = np.asarray(p["ring"], float)[:-1, :2].mean(0)
    for q in parts:
        if q.get("terrace") and inside_np(np.array([c[0]]), np.array([c[1]]), np.asarray(q["ring"], float)[:, :2])[0]:
            return {"lower": np.asarray(q["ring"], float)[:-1, :2] - np.asarray(origin[:2], float)}
    return None


def flat_part(pid, ring, z_base, z_top, how):
    """a part with a flat roof (an OSM building:part, a block the mesh shows) standing at z_base"""
    R = [tuple(map(float, q[:2])) for q in ring]
    if np.allclose(R[0], R[-1], rtol=0, atol=1e-6):
        R = R[:-1]
    return {"id": pid, "ring": R + [R[0]], "roofs": [[(x, y, float(z_top)) for x, y in R]], "zg": float(z_base),
            "on_roof": True, "how": how}


def refine_parts(f, parts, mesh, src_of, osm_parts, cfg):
    """f's LoD2 parts with the heights LoD2 does not have (see above) -> (parts, note or None, check entry or None)"""
    cfg = cfg or {}
    osm = f["osm"]
    notes, check = [], None
    zg_b = min(p["zg"] for p in parts) if parts else (f.get("z_ground") or 0.0)
    out = [dict(p) for p in parts]
    srcs = set()
    for p in out:
        srcs |= set(src_of.get(str(p.get("id") or "").split("#")[0].split("~")[0], []))
    measured = bool(srcs & describe.LOD2_MEASURED) and all(p.get("id") for p in out)   # (a fill: as the rest)
    # ---- OSM building:part clearly over LoD2 (and the mesh agrees; without the mesh: only over heights not measured)
    towers = []
    if osm not in set(cfg.get("no_osm_parts", [])):
        O = np.asarray(f["outer"][0], float)[:, :2]
        roofs_all = [q for p in out for q in p["roofs"]]
        for op in osm_parts:
            R = np.asarray(op["ring"], float)[:, :2]
            c = R.mean(0)
            if not inside_np(np.array([c[0]]), np.array([c[1]]), O)[0] or ring_area(np.vstack([R, R[:1]])) < OSM_PART_MIN_M2:
                continue
            top = zg_b + (op["height"] if op["height"] is not None else op["levels"] * STOREY_OSM + 0.5)
            lo, hi = R.min(0), R.max(0)
            X, Y = np.meshgrid(np.arange(lo[0] + 0.5, hi[0], 1.0), np.arange(lo[1] + 0.5, hi[1], 1.0))
            X, Y = X.ravel(), Y.ravel()
            ins = inside_np(X, Y, R)
            if ins.sum() < 4:
                continue
            Z = roof_z_at(roofs_all, X[ins], Y[ins])
            lt = float(np.nanmax(Z)) if np.isfinite(Z).any() else zg_b
            if top < lt + OSM_PART_OVER:
                continue
            if mesh is not None:
                _, _, zm = mesh.cells(R)
                if not np.isfinite(zm).sum() >= 10 or float(np.nanmedian(zm)) < lt + OSM_PART_OVER:
                    continue                                           # the mesh does not show it
            elif measured:
                continue
            towers.append((op, R, top, float(np.isfinite(Z).mean())))
    added = []
    # ---- the mesh: heights not measured move to it; a higher block on the roof becomes a part
    landmark = (f.get("use") or {}).get("kind") == "landmark" or \
        (f.get("tags") or {}).get("building") in ("church", "cathedral", "chapel", "monastery", "tower")
    if mesh is not None and out and osm not in set(cfg.get("no_mesh_height", [])):
        force = osm in set(cfg.get("mesh_height", []))
        measured = measured or (landmark and not force)                # (churches, towers: steep roofs, spires -
        #                                                                the mesh's level would flatten them; reported)
        for k, p in enumerate(out):
            if p.get("cut") and not (landmark and not force):          # pieces of several LoD2 blocks (outline_parts):
                s_ = set(src_of.get(str(p.get("id") or "").split("#")[0].split("~")[0], []))   # each its own source
                measured = bool(s_ & describe.LOD2_MEASURED)
            E, N, zm = mesh.cells(p["ring"])
            zl = roof_z_at(p["roofs"], E, N)
            excl = np.zeros(len(E), bool)
            for _, R, _, _ in towers:                                  # (what an OSM part explains, 2 m round it)
                excl |= inside_np(E, N, R) | (_ring_dist(E, N, R) < 2.0)
            ok = np.isfinite(zm) & np.isfinite(zl) & ~excl
            if ok.sum() < 30:
                continue
            dz = zm[ok] - zl[ok]
            b_ = np.round(dz).astype(np.int64)                         # the level most of the roof is at (a mode:
            mode = int(np.argmax(np.bincount(b_ - b_.min()))) + int(b_.min())   # a higher block on part of it
            near = np.abs(dz - mode) <= 2.0                            # becomes a part of its own, below)
            shift = float(np.median(dz[near])) if near.mean() >= 0.3 else 0.0   # (no clear level: left as it is)
            over, under = float((dz > CHECK_OVER).mean()), float((dz < -CHECK_OVER).mean())
            blocks = None
            low0 = min(z for q in p["roofs"] for _, _, z in q) - p["zg"]   # (2026-12-21) OSM storeys = the base:
            near0 = float((np.abs(dz) <= 2.5).mean())                  # the LoD2 level stays when the storeys fit
            fit0, fit1 = levels_fit(f, low0), levels_fit(f, low0 + shift)   # it and not the mesh's level, the mesh
            if shift > MESH_TOWER_OVER and fit0 and fit0[2] and not fit1[2] and near0 >= LEVELS_KEEP_SHARE \
                    and not force and not measured:                    # shows the LoD2 level too, and the higher
                zf = _fill_holes(E, N, zm, ok, np.isfinite(zl) & ~excl)    # level makes a block (its big flat roof
                okf = np.isfinite(zf) & np.isfinite(zl) & ~excl            # has few mesh points: holes filled)
                blocks = _mesh_blocks(p["roofs"], E[okf], N[okf], zf[okf], zf[okf] - zl[okf]) or None
                if blocks:
                    notes.append(f"base {p.get('id') or 'OSM roof'} kept at {low0:.0f} m: OSM building:levels "
                                 f"{fit0[0]} fits it ({fit0[1]:.1f} m a storey; the mesh's {low0 + shift:.0f} m level "
                                 f"would be {fit1[1]:.1f}), {near0 * 100:.0f} % of the roof there")
                    shift = 0.0
            if measured and not force:
                if (over > CHECK_SHARE or under > CHECK_SHARE) and check is None:
                    check = {"osm": osm, "lod2": p.get("id"), "source": sorted(srcs),
                             "lod2_top": round(float(np.nanmax(zl)) - zg_b, 1),
                             "mesh_median_minus_lod2": round(shift, 1), "share_higher": round(over, 2),
                             "share_lower": round(under, 2)}
                continue
            low = min(z for q in p["roofs"] for _, _, z in q)
            if abs(shift) > MESH_SHIFT and low + shift >= p["zg"] + 2.5:   # (the mesh shows a building there)
                p["roofs"] = [[(x, y, z + shift) for x, y, z in q] for q in p["roofs"]]
                notes.append(f"mesh: {p.get('id') or 'OSM roof'} {shift:+.1f} m "
                             f"(LoD2 {'by hand' if '6000' in srcs else 'not measured'})")
                dz = dz - shift
            if blocks is None:
                blocks = _mesh_blocks(p["roofs"], E[ok], N[ok], zm[ok], dz)
            for rect, base, top, n_ in blocks:
                added.append(flat_part(f"mesh:{osm}#{len(added)}", rect, base, top, "NRW mesh"))
                notes.append(f"mesh: a block of {n_} m2, {top - zg_b:.0f} m high, on the roof")
    # ---- the OSM parts on the (corrected) roof
    roofs_all = [q for p in out for q in p["roofs"]]
    for op, R, top, cov in towers:
        lo, hi = R.min(0), R.max(0)
        X, Y = np.meshgrid(np.arange(lo[0] + 0.5, hi[0], 1.0), np.arange(lo[1] + 0.5, hi[1], 1.0))
        X, Y = X.ravel(), Y.ravel()
        ins = inside_np(X, Y, R)
        Z = roof_z_at(roofs_all, X[ins], Y[ins])
        mh = zg_b + (op["min_height"] or 0.0)
        base = max(float(np.nanmax(Z)), mh) if cov >= 0.5 and np.isfinite(Z).any() else mh
        if top < base + 2.5:
            continue
        added.append(flat_part(f"osm:{op['id']}", R, base, top, "OSM building:part"))
        added[-1]["tags"] = op.get("tags") or {}
        notes.append(f"OSM part {op['id']}{' ' + op['name'] if op.get('name') else ''} {top - zg_b:.0f} m "
                     f"(LoD2 there {base - zg_b:.0f} m)")
    return out + added, ("; ".join(notes) or None), check


def utm_to_latlon_fn(cen):
    """an affine map UTM -> (lat, lon) from the area box corners (plenty for a few km)"""
    U = np.asarray(cen["utm"][:4], float)
    s, w, n, e = cen["box"]
    L = np.array([(s, w), (s, e), (n, e), (n, w)], float)
    A = np.hstack([U - U[0], np.ones((4, 1))])
    M, *_ = np.linalg.lstsq(A, L, rcond=None)
    return lambda x, y: tuple(np.array([x - U[0][0], y - U[0][1], 1.0]) @ M)


def area_styles(buildings, cen, cache):
    """osm -> style (describe.ERA_STYLE) of the 100 m Zensus cell around it; a row / group takes its majority"""
    to_ll = utm_to_latlon_fn(cen)
    cells, own = {}, {}
    for f in buildings:
        lat, lon = to_ll(f["cx"], f["cy"])
        E, N = describe.to_laea(lat, lon)
        key = (int(E // 100), int(N // 100))
        if key not in cells:
            try:
                er = describe.era(lat, lon, cache)
            except Exception as ex:                                      # noqa: BLE001  (no Zensus: default)
                print(f"  era {f['osm']}: {ex}")
                er = None
            cells[key] = describe.ERA_STYLE[er[0]] if er else "de"
        own[f["osm"]] = cells[key]
    grp = {}
    for f in buildings:
        grp.setdefault(f.get("group") or f["osm"], []).append(own[f["osm"]])
    out = {}
    for f in buildings:
        vals = grp[f.get("group") or f["osm"]]
        out[f["osm"]] = max(sorted(set(vals)), key=vals.count)      # sorted: the same pick every run
    return out


# facade types by era (weights): what the walls are made of
FACADES = {
    "late": [("render", 24), ("render_rough", 12), ("clinker", 22), ("clinker_base", 12), ("slate_gable", 9),
             ("wood_gable", 6), ("bands", 5), ("smooth", 4), ("brick_gable", 6)],
    "modern": [("smooth", 40), ("render", 12), ("clinker", 12), ("wood_gable", 13), ("clinker_base", 10), ("bands", 6),
               ("render_rough", 7)],
    "postwar": [("render", 32), ("render_rough", 20), ("clinker", 15), ("bands", 15), ("clinker_base", 10),
                ("slate_gable", 8)],
    "rebuilt": [("render", 30), ("render_rough", 15), ("bands", 20), ("slate_gable", 15), ("clinker", 10),
                ("clinker_base", 10)],
    "oldtown": [("render", 30), ("render_rough", 15), ("bands", 20), ("slate_gable", 20), ("clinker", 15)],
}
FACADES["de"] = FACADES["late"]
# natural stone (cc0 kind "stone"): (whole wall, ground floor / base) chances by era - drawn on top of FACADES with
# their own generator; which stone set (ashlar, slab cladding, rubble, sandstone, limestone) by era; a stone plinth
STONE_P = {"oldtown": (0.20, 0.12), "rebuilt": (0.12, 0.10), "postwar": (0.03, 0.06), "late": (0.015, 0.04),
           "modern": (0.03, 0.04), "de": (0.02, 0.05)}     # most houses stay rendered: stone is the exception
STONE_SETS = {
    "oldtown": [("Bricks083", 30), ("Bricks084", 20), ("Bricks108A", 15), ("Bricks110A", 15), ("Bricks008", 20)],
    "postwar": [("Bricks083", 20), ("Bricks108A", 20), ("Bricks110A", 15), ("Bricks008", 15), ("Bricks089", 10),
                ("Bricks063", 10), ("Bricks084", 10)],
    "late": [("Bricks063", 20), ("Bricks065", 15), ("Bricks108A", 15), ("Bricks110A", 15), ("Bricks083", 15),
             ("Bricks008", 10), ("Bricks084", 10)],
    "modern": [("Bricks063", 35), ("Bricks065", 35), ("Bricks008", 15), ("Bricks108A", 15)]}
STONE_SETS["rebuilt"], STONE_SETS["de"] = STONE_SETS["oldtown"], STONE_SETS["late"]
P_STONE_PLINTH = {"oldtown": 0.25, "rebuilt": 0.15, "postwar": 0.10, "late": 0.06, "modern": 0.06, "de": 0.06}
BRICK_SHADE = (0.93, 1.0, 1.07)                 # a row's clinker a little darker / lighter (3 steps: few textures)
# basement windows (Kellerfenster) in the plinth of some 2-3 storey houses, under the ground floor's windows - a
# row's choice, by era: 'raised' (Hochparterre: the ground floor 0.60-0.95 m up, 4-6 steps, the windows wholly over
# the ground) mostly up to the 1960s, 'well' (Lichtschacht: the usual 0.45 m, the window down to the ground behind
# a light well with a grating) later; small (0.6-1.0 x 0.4-0.5 m), one sash / two / wired glass / glass blocks
BASEMENT_LEVELS = (2, 3)
P_BASEMENT = {"oldtown": 0.45, "rebuilt": 0.45, "postwar": 0.50, "late": 0.35, "modern": 0.20, "de": 0.35}
P_RAISED = {"oldtown": 0.85, "rebuilt": 0.80, "postwar": 0.75, "late": 0.40, "modern": 0.20, "de": 0.50}
RAISED_Z0 = (0.65, 0.95)                         # the raised ground floor (clamped: storeys keep 2.55 m, else a
RAISED_MIN, RAISED_FH = 0.60, 2.55               # light well); a raised house's storeys may be 2.55 m (not 2.6)
BASEMENT_SIZE = [((0.80, 0.40), 30), ((0.80, 0.50), 20), ((1.00, 0.50), 20), ((1.00, 0.40), 15), ((0.60, 0.40), 15)]
BASEMENT_GLASS = {"oldtown": [("hopper", 45), ("two", 15), ("wire", 25), ("blocks", 15)],
                  "postwar": [("hopper", 45), ("two", 15), ("wire", 20), ("blocks", 20)],
                  "late": [("hopper", 60), ("two", 20), ("wire", 10), ("blocks", 10)],
                  "modern": [("hopper", 75), ("two", 25)]}
BASEMENT_GLASS["rebuilt"], BASEMENT_GLASS["de"] = BASEMENT_GLASS["oldtown"], BASEMENT_GLASS["late"]
P_BASEMENT_BARS = {"oldtown": 0.40, "rebuilt": 0.35, "postwar": 0.30, "late": 0.15, "modern": 0.05, "de": 0.2}
BASEMENT_ALL = 0.6                               # under every ground floor window (else every second), each 12 % left out
WELL_H = 0.32                                    # a light well window: 3 cm under the grating's rim to 35 cm
# handrails at the entrance steps (house_parts.stair_rail): colour by era (a row's choice), round or square posts;
# each house: one side or both (4+ steps: both), under the rail nothing / a second tube / bars (4+ steps: never bare)
HANDRAIL_STAINLESS = (0.72, 0.72, 0.71)
HANDRAIL_C = {"modern": [(HANDRAIL_STAINLESS, 50), (ANTHRACITE, 40), ((0.62, 0.63, 0.62), 10)],
              "late": [(ANTHRACITE, 35), ((0.62, 0.63, 0.62), 25), ((0.92, 0.92, 0.90), 15), (HANDRAIL_STAINLESS, 15),
                       ((0.33, 0.24, 0.18), 10)],
              "postwar": [(ANTHRACITE, 40), ((0.62, 0.63, 0.62), 25), ((0.92, 0.92, 0.90), 15), ((0.25, 0.30, 0.27), 10),
                          ((0.33, 0.24, 0.18), 10)]}
HANDRAIL_C["oldtown"] = HANDRAIL_C["rebuilt"] = HANDRAIL_C["postwar"]
HANDRAIL_C["de"] = HANDRAIL_C["late"]
P_RAIL_BOTH, P_RAIL_MID = 0.30, 0.30             # low steps: both sides / a second tube under the rail
P_RAIL_BARS = 0.65                               # 4+ steps: bars (else a second tube)
P_RAIL = 0.5                                     # low (3-step) entrances with a handrail at all; 4+ steps: always


def handrail(f, seed, colour, post):
    """the house's entrance handrail (house_parts.stair_rail), from its own generator"""
    r = np.random.default_rng(g.stable(f["osm"], seed, "handrail") % (2 ** 32))
    both, side, mid, bars = r.random() < P_RAIL_BOTH, int(r.choice((-1, 1))), r.random() < P_RAIL_MID, r.random() < P_RAIL_BARS
    on = r.random() < P_RAIL                                           # drawn last: the rest stays as it was
    return {"on": on, "c": colour, "post": post, "both": both, "side": side,
            "infill": "bars" if bars and mid else ("mid" if mid else "none"), "infill_high": "bars" if bars else "mid"}
BRICKS = {
    "late": [((0.52, 0.27, 0.20), 28), ((0.40, 0.26, 0.21), 24), ((0.60, 0.35, 0.24), 18), ((0.33, 0.30, 0.29), 10),
             ((0.66, 0.57, 0.43), 12), ((0.47, 0.33, 0.27), 8), ((0.70, 0.58, 0.38), 8), ((0.42, 0.36, 0.38), 6),
             ((0.78, 0.76, 0.72), 4)],
    "modern": [((0.30, 0.29, 0.29), 35), ((0.70, 0.64, 0.52), 25), ((0.52, 0.30, 0.22), 20), ((0.62, 0.60, 0.57), 20),
               ((0.85, 0.84, 0.80), 10), ((0.75, 0.65, 0.50), 10)],
}
for _e in ("postwar", "rebuilt", "oldtown", "de"):
    BRICKS[_e] = BRICKS["late"]
FRAMES = {
    "late": [(FRAME, 58), ((0.30, 0.20, 0.13), 20), (FRAME_DARK, 12), ((0.20, 0.15, 0.11), 10)],
    "modern": [(FRAME_DARK, 55), (FRAME, 38), ((0.45, 0.46, 0.47), 7)],
    "postwar": [(FRAME, 70), ((0.30, 0.20, 0.13), 20), (FRAME_DARK, 10)],
}
FRAMES["rebuilt"] = FRAMES["oldtown"] = FRAMES["de"] = FRAMES["postwar"]
DOOR_STYLES = {
    "late": [("wood", 30), ("modern", 22), ("wood_side", 14), ("glass", 10), ("modern_side", 12), ("glass_top", 6),
             ("wood_top", 6)],
    "modern": [("modern", 55), ("modern_side", 30), ("glass", 10), ("modern_top", 5)],
    "postwar": [("wood", 35), ("glass", 30), ("glass_top", 15), ("wood_top", 10), ("modern", 10)],
}
DOOR_STYLES["rebuilt"] = DOOR_STYLES["oldtown"] = DOOR_STYLES["postwar"]
DOOR_STYLES["de"] = DOOR_STYLES["late"]
CANOPIES = {"late": [("roof", 25), ("flat", 22), ("glass", 20), ("slab", 15), ("none", 18)],
            "modern": [("glass", 40), ("flat", 35), ("slab", 10), ("none", 15)],
            "postwar": [("slab", 35), ("flat", 25), ("roof", 15), ("none", 25)]}
CANOPIES["rebuilt"] = CANOPIES["oldtown"] = CANOPIES["postwar"]
CANOPIES["de"] = CANOPIES["late"]
AWNINGS = [((0.20, 0.33, 0.55), 14), ((0.55, 0.14, 0.12), 14), ((0.18, 0.38, 0.25), 12), ((0.82, 0.76, 0.62), 22),
           ((0.42, 0.42, 0.44), 18), ((0.85, 0.55, 0.20), 10), ((0.45, 0.30, 0.22), 10)]
KLAPP = [((0.20, 0.32, 0.22), 30), ((0.90, 0.90, 0.88), 25), ((0.35, 0.24, 0.15), 20), ((0.35, 0.42, 0.48), 15),
         ((0.25, 0.26, 0.28), 10)]
WOODS = [((0.42, 0.29, 0.18), 40), ((0.55, 0.53, 0.50), 25), ((0.30, 0.22, 0.15), 20), ((0.25, 0.26, 0.27), 15)]
PAVING = {"paving_slab": [((0.55, 0.56, 0.57), 50), ((0.62, 0.58, 0.52), 30), ((0.42, 0.43, 0.45), 20)],
          "paving_lock": [((0.50, 0.51, 0.50), 60), ((0.55, 0.42, 0.35), 40)],
          "paving_brick": [((0.36, 0.24, 0.20), 60), ((0.28, 0.26, 0.26), 40)],
          "decking": [((0.42, 0.28, 0.18), 50), ((0.50, 0.46, 0.42), 30), ((0.30, 0.22, 0.16), 20)]}
GREYS = [((0.30, 0.31, 0.33), 40), ((0.45, 0.45, 0.43), 30), ((0.38, 0.34, 0.30), 15), ((0.22, 0.23, 0.25), 15)]


def wpick(options, rng):
    """weighted pick of a (value, weight) list -> value"""
    w = np.array([o[1] for o in options], float)
    return options[int(rng.choice(len(options), p=w / w.sum()))][0]


def shade(c, k):
    return tuple(float(min(max(v * k, 0.0), 1.0)) for v in c)


# ----------------------------------------------------------------------------- measured colours (mesh_colours.py)

# what a measured colour may become (the photo textures are tinted with these)
SNAP_RENDER = [(0.93, 0.93, 0.91), (0.92, 0.91, 0.88), (0.91, 0.88, 0.80), (0.84, 0.84, 0.82), (0.88, 0.82, 0.74),
               (0.93, 0.87, 0.69), (0.92, 0.80, 0.67), (0.92, 0.79, 0.73), (0.90, 0.76, 0.74), (0.86, 0.86, 0.78),
               (0.72, 0.72, 0.70), (0.45, 0.45, 0.46)]
SNAP_BRICK = [(0.38, 0.25, 0.21), (0.47, 0.27, 0.21), (0.55, 0.32, 0.24), (0.47, 0.33, 0.27), (0.33, 0.30, 0.29),
              (0.66, 0.57, 0.43), (0.70, 0.50, 0.42)]
ROOF_GREY = [(0.20, 0.20, 0.22), (0.27, 0.27, 0.29), (0.36, 0.36, 0.38)]
ROOF_RED = [(0.38, 0.19, 0.15), (0.45, 0.22, 0.17), (0.52, 0.26, 0.20), (0.61, 0.33, 0.25)]   # red-brown (rotbraun) .. brick red
ROOF_BROWN = [(0.30, 0.22, 0.19), (0.36, 0.26, 0.22)]


def to_lab(c):
    """sRGB 0-1 -> CIE Lab (D65)"""
    c = np.asarray(c, float)
    lin = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]) @ lin
    xyz /= (0.95047, 1.0, 1.08883)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def snap(c, options, chroma=1.6, w_l=0.5):
    """the option closest to a measured colour (haze makes photos paler: its colourfulness is raised first)"""
    L, a, b = to_lab(c)
    a, b = a * chroma, b * chroma
    return min(options, key=lambda o: w_l * (to_lab(o)[0] - L) ** 2 + (to_lab(o)[1] - a) ** 2 + (to_lab(o)[2] - b) ** 2)


SHADE_LIT = 0.58                 # a render wall darker than this (sRGB lightness) was seen only in shade
SHADE_NEAR, SHADE_R, SHADE_NEED, SHADE_SHARE = 40, 150.0, 5, 0.70


def _lin(c):
    c = np.asarray(c, float)
    return np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)


def _srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, c * 12.92)


def _lab2srgb(lab):
    L_, a, b = lab
    fy = (L_ + 16) / 116
    f = np.array([fy + a / 500, fy, fy - b / 200])
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * (0.95047, 1.0, 1.08883)
    M = np.linalg.inv(np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]))
    return np.clip(_srgb(M @ xyz), 0, 1)


def shade_fix(H, by, gain):
    """(2026-12-21) walls the mesh saw only in shade: osm -> the shade's divisor (linear RGB), learned from the
    neighbours (40 nearest within 150 m) that show the same facade direction both in sun and in shade. Only where
    >= 70 % of them have that direction in shade (self-shadow at flight time: mostly north / west street fronts of
    closed blocks; a wall in a neighbour's cast shadow or a really dark render is left alone).
    Checked (shaded sides of houses with a sunlit side, other area's settings): the pick is off by dE median 8
    against 13-17 for the palette guess; brick / render right 95-97 %."""
    lum = lambda c: float(np.asarray(c) @ (0.2126, 0.7152, 0.0722))    # noqa: E731
    pos = lambda o: np.asarray(by[o]["outer"][0], float)[:, :2].mean(0)  # noqa: E731
    lit, ref = [], {}
    for o, r in H.items():
        if o not in by or "wall" not in r or lum(r["wall"]) * gain < SHADE_LIT:
            continue
        lit.append(o)
        W = _lin(r["wall"])
        for k, c in (r.get("wall_sides") or {}).items():
            if int(k) != r.get("wall_dir_deg"):
                ref.setdefault(o, {})[int(k)] = (lum(c) / max(lum(r["wall"]), 1e-4) < 0.75,
                                                 lum(c) * gain < SHADE_LIT, _lin(c) / np.maximum(W, 1e-4))
    if not lit:
        return {}
    P = np.array([pos(o) for o in lit])
    fix = {}
    for o, r in H.items():
        if o not in by or "wall" not in r or lum(r["wall"]) * gain >= SHADE_LIT:
            continue
        d = r.get("wall_dir_deg")
        dist = np.linalg.norm(P - pos(o), axis=1)
        near = [lit[i] for i in np.argsort(dist)[:SHADE_NEAR] if dist[i] < SHADE_R and d in ref.get(lit[i], {})]
        if len(near) < SHADE_NEED or np.mean([ref[n][d][0] for n in near]) < SHADE_SHARE:
            continue
        rs = [ref[n][d][2] for n in near if ref[n][d][0] and ref[n][d][1]] or [ref[n][d][2] for n in near if ref[n][d][0]]
        fix[o] = np.clip(np.median(rs, 0), 0.15, 1.2)
    return fix


def measured_plan(measured, buildings):
    """osm -> {"wall", "brick", "base", "roof"} from mesh_colours.json (None where nothing was measured).
    Walls: brick when OSM says building:material=brick, render when plaster, else by the colour (warm and not light);
    the closest colour of SNAP_BRICK / SNAP_RENDER. A clinker ground floor under lighter upper floors: base.
    Roofs: grey / red / brown by hue, then dark - light by rank among the area's roofs of that family (the photos'
    lightness is not reliable, their order is). A row whose houses measure alike gets one colour."""
    gain = float(measured.get("gain", 1.0))
    H = measured.get("houses", {})
    by = {f["osm"]: f for f in buildings}
    col = lambda v: np.clip(np.asarray(v, float) * gain, 0, 1)        # noqa: E731
    lum = lambda c: float(np.asarray(c) @ (0.2126, 0.7152, 0.0722))    # noqa: E731
    # a row (group) that measures alike: the row's median for each house close to it
    rows = {}
    for o, r in H.items():
        if o in by:
            rows.setdefault(by[o].get("group") or o, []).append(o)
    smooth = {}
    for key in ("wall", "roof", "low", "up"):
        for mem in rows.values():
            vals = [col(H[o][key]) for o in mem if key in H[o]]
            if len(vals) < 2:
                continue
            med = np.median(vals, 0)
            for o in mem:
                if key in H[o] and np.linalg.norm(to_lab(col(H[o][key])) - to_lab(med)) < 9:
                    smooth[(o, key)] = med
    get = lambda o, k: smooth.get((o, k), col(H[o][k])) if k in H[o] else None   # noqa: E731
    # roof families and ranks
    roofs = {o: get(o, "roof") for o in H if "roof" in H[o]}
    fam = {}
    for o, c in roofs.items():
        warm = c[0] - c[2]
        fam[o] = "grey" if warm < 0.08 else ("brown" if warm / max(c[0], 1e-3) < 0.25 else "red")
    rank = {}
    for fname in ("grey", "red", "brown"):
        mem = sorted((o for o in fam if fam[o] == fname), key=lambda o: lum(roofs[o]))
        for i, o in enumerate(mem):
            rank[o] = (i + 0.5) / len(mem)
    fix = shade_fix(H, by, gain)

    def wall_of(o):
        """the upper floors' colour (the ground floor band has hedges, cars, fences in it) where measured; a wall
        seen only in shade without the shade (shade_fix)"""
        k = "up" if H[o].get("up_n", 0) >= 15 else "wall"
        if o in fix and k in H[o]:
            return col(_srgb(_lin(H[o][k]) / fix[o]))
        return get(o, k)

    def is_brick(o, w):
        tags = by[o].get("tags", {}) if isinstance(by[o].get("tags"), dict) else {}
        mat = tags.get("building:material")
        if mat in ("brick", "plaster"):
            return mat == "brick"
        warm = w[0] - w[2]
        return (warm >= 0.12 and lum(w) < 0.70) or (warm >= 0.18 and lum(w) < 0.78)

    walls = {o: wall_of(o) for o in H if o in by and wall_of(o) is not None}
    brick = {o: is_brick(o, w) for o, w in walls.items()}
    # a render seen only in shade: its hue, the lightness of the area's sunlit renders (shade depth varies too much
    # to trust the lightness; checked 2026-12-21)
    lit_L = [to_lab(w)[0] for o, w in walls.items() if not brick[o] and o not in fix and lum(w) >= SHADE_LIT]
    typ_L = float(np.median(lit_L)) if lit_L else 90.0
    bricks = sorted((o for o in walls if brick[o]), key=lambda o: lum(walls[o]))
    brank = {o: (i + 0.5) / len(bricks) for i, o in enumerate(bricks)}

    def brick_colour(c, q, lit=True):
        """clinker by hue first (yellow, grey), else dark brown / red-brown / red by rank (the photos are pale)"""
        if c[1] / max(c[0], 1e-3) > 0.93 and c[0] - c[2] > 0.06:
            return SNAP_BRICK[5]                                       # light yellow
        if c[0] - c[2] < 0.05:                                         # grey: anthracite only where it is seen dark in
            if lum(c) < 0.45 and lit:                                  # the sun; a wall in shade, or what else was
                return SNAP_BRICK[4]                                   # measured on a brick house (concrete bands,
            return SNAP_BRICK[1]                                       # parapets): red-brown, the usual clinker here
        return SNAP_BRICK[0] if q < 0.33 else (SNAP_BRICK[1] if q < 0.75 else SNAP_BRICK[2])

    out = {}
    for o, r in H.items():
        if o not in by:
            continue
        rec = {"wall": None, "brick": None, "base": None, "roof": None}
        w = walls.get(o)
        if w is not None:
            if brick[o]:
                rec["brick"], rec["wall"] = True, brick_colour(w, brank[o], o not in fix and
                                                               60 <= (H[o].get("wall_dir_deg") or 0) <= 250)
                rec["shade"] = o in fix
            elif o in fix:                                             # seen only in shade (shade_fix)
                lab = to_lab(w)
                lab[0] = max(lab[0], typ_L)
                rec["brick"], rec["wall"], rec["shade"] = False, snap(_lab2srgb(lab), SNAP_RENDER), True
            elif lum(w) >= SHADE_LIT:                                  # darker: no sunlit side seen - not used
                rec["brick"], rec["wall"] = False, snap(w, SNAP_RENDER)
                lo, up = get(o, "low"), get(o, "up")
                if lo is not None and up is not None and lo[0] - lo[2] >= 0.10 and lum(up) - lum(lo) > 0.15 and \
                        H[o].get("low_n", 0) >= 15:
                    rec["base"] = brick_colour(lo, 0.5)
        if o in roofs:
            q = rank[o]
            pal = {"grey": ROOF_GREY, "red": ROOF_RED, "brown": ROOF_BROWN}[fam[o]]
            if fam[o] == "grey":                                       # mostly anthracite, a few lighter
                rec["roof"] = pal[0] if q < 0.6 else (pal[1] if q < 0.9 else pal[2])
            else:
                rec["roof"] = pal[min(int(q * len(pal)), len(pal) - 1)]
        out[o] = rec
    return out


# ----------------------------------------------------------------------------- OSM colours first (2026-12-21)
# Order: OSM building:colour / roof:colour -> the NRW mesh (measured) -> the palette (guess). A hex value is used as it
# is; a colour name only says the family ("red" roof = red-brown tiles, not #ff0000): inside it the measured colour
# picks the shade when it is of that family, else a stable pick of the family's shades. Walls of brick keep brick
# shades (red, brown, yellow, grey clinker); a family no clinker has (white, blue ...) makes the wall render.
WALL_FAMILY = {
    "white": [(0.93, 0.93, 0.91), (0.92, 0.91, 0.88), (0.90, 0.89, 0.85)],
    "grey": [(0.84, 0.84, 0.82), (0.72, 0.72, 0.70), (0.60, 0.60, 0.59)],
    "dark": [(0.45, 0.45, 0.46), (0.33, 0.33, 0.34)],
    "yellow": [(0.93, 0.87, 0.69), (0.91, 0.88, 0.80), (0.88, 0.82, 0.62)],
    "beige": [(0.88, 0.82, 0.74), (0.86, 0.86, 0.78), (0.91, 0.88, 0.80)],
    "orange": [(0.92, 0.80, 0.67), (0.90, 0.72, 0.55)],
    "pink": [(0.92, 0.79, 0.73), (0.90, 0.76, 0.74)],
    "red": [(0.70, 0.50, 0.42), (0.62, 0.38, 0.32)],
    "brown": [(0.55, 0.42, 0.33), (0.47, 0.36, 0.29)],
    "blue": [(0.70, 0.76, 0.82), (0.62, 0.70, 0.78)],
    "green": [(0.74, 0.80, 0.70), (0.66, 0.74, 0.64)],
}
BRICK_FAMILY = {"red": SNAP_BRICK[:3], "brown": [SNAP_BRICK[3], SNAP_BRICK[0]], "yellow": [SNAP_BRICK[5], SNAP_BRICK[6]],
                "beige": [SNAP_BRICK[5]], "grey": [SNAP_BRICK[4]], "dark": [SNAP_BRICK[4]]}
ROOF_FAMILY = {"red": ROOF_RED, "brown": ROOF_BROWN, "grey": ROOF_GREY, "dark": ROOF_GREY[:2],
               "green": [(0.42, 0.56, 0.49), (0.49, 0.62, 0.55)]}         # (copper patina)
COLOUR_NAMES = {                                                         # OSM / CSS colour name -> family
    "white": "white", "snow": "white", "ivory": "white", "whitesmoke": "white", "linen": "white",
    "lightgrey": "grey", "lightgray": "grey", "silver": "grey", "gainsboro": "grey", "grey": "grey", "gray": "grey",
    "darkgrey": "dark", "darkgray": "dark", "dimgrey": "dark", "dimgray": "dark", "anthracite": "dark",
    "black": "dark", "slategrey": "dark", "slategray": "dark",
    "yellow": "yellow", "lightyellow": "yellow", "gold": "yellow", "khaki": "yellow", "ochre": "yellow",
    "beige": "beige", "cream": "beige", "wheat": "beige", "tan": "beige", "sand": "beige", "bisque": "beige",
    "orange": "orange", "peachpuff": "orange", "salmon": "pink", "pink": "pink", "lightpink": "pink",
    "red": "red", "darkred": "red", "maroon": "red", "firebrick": "red", "brick": "red", "indianred": "red",
    "brown": "brown", "sienna": "brown", "saddlebrown": "brown", "chocolate": "brown", "rosybrown": "brown",
    "blue": "blue", "lightblue": "blue", "skyblue": "blue", "steelblue": "blue", "navy": "blue",
    "green": "green", "lightgreen": "green", "darkgreen": "green", "olive": "green", "teal": "green",
}


def osm_colour(v):
    """an OSM colour value -> ("hex", rgb 0-1) | ("family", name) | None (not given / not understood)"""
    if not v:
        return None
    v = str(v).split(";")[0].strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    if v.startswith("#") and len(v) in (4, 7):
        h = v[1:] if len(v) == 7 else "".join(ch * 2 for ch in v[1:])
        try:
            return "hex", tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
        except ValueError:
            return None
    fam = COLOUR_NAMES.get(v)
    return ("family", fam) if fam else None


def family_of(c, fams):
    """the family (of fams: name -> shades) whose shades come closest to colour c"""
    L = to_lab(c)
    return min(fams, key=lambda k: min(float(np.linalg.norm(to_lab(o) - L)) for o in fams[k]))


def osm_shade(oc, measured_c, fams, key):
    """the colour of an OSM value: a hex as it is; a family - the measured colour when it is of that family, else
    the family's shade closest to it (no measurement: a stable pick by key) -> (colour, how)"""
    kind, v = oc
    if kind == "hex":
        return tuple(float(x) for x in v), "osm"
    shades = fams.get(v)
    if not shades:
        return None, None
    if measured_c is not None:
        if family_of(measured_c, fams) == v:
            return tuple(float(x) for x in measured_c), "osm family, mesh shade"
        return tuple(min(shades, key=lambda o: float(np.linalg.norm(to_lab(o) - to_lab(measured_c))))), "osm"
    return tuple(shades[g.stable(key, "osm_colour") % len(shades)]), "osm"


COARSE = {"red": "warm", "brown": "warm", "orange": "warm", "pink": "warm", "yellow": "warm", "beige": "warm",
          "grey": "grey", "dark": "grey", "white": "grey", "blue": "grey", "green": "green"}
ROOF_WARM = ROOF_RED + ROOF_BROWN


def coarse_of(c):
    """a colour (sRGB 0-1) -> grey | warm | green, as dop_roofs.py sorts the photo's pixels"""
    L, a, b = to_lab(c)
    C, h = float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)) % 360)
    if C < 8 or 200 <= h < 330:
        return "grey"
    return "green" if 100 <= h < 200 else "warm"


def photo_ranks(PH):
    """osm -> rank (0..1) of its photo lightness among the area's clear roofs of the same tone: the hazy photo's
    lightness is not reliable, its order is (as for the mesh: measured_plan)"""
    by = {}
    for o, r in PH.items():
        if r.get("clear"):
            by.setdefault(r.get("tone", r["fam"]), []).append(o)
    rank = {}
    for mem in by.values():
        mem.sort(key=lambda o: PH[o].get("L", 50))
        for i, o in enumerate(mem):
            rank[o] = (i + 0.5) / len(mem)
    return rank


def photo_shade(ph, q=0.5):
    """the roof shade of a clear photo measurement (dop_roofs.py) of rank q: grey mostly anthracite (as the mesh's),
    red / brown tiles dark to light by rank, green copper"""
    tone = ph.get("tone", ph["fam"])
    if tone == "grey":
        return ROOF_GREY[0] if q < 0.6 else (ROOF_GREY[1] if q < 0.9 else ROOF_GREY[2])
    pal = {"red": ROOF_RED, "brown": ROOF_BROWN, "green": ROOF_FAMILY["green"], "warm": ROOF_RED}[tone]
    return pal[min(int(q * len(pal)), len(pal) - 1)]


LIGHT_FAMILY = ("yellow", "beige", "orange", "pink", "blue", "green")       # OSM colours a wall over-bright in the sun may have


def seen_wall(f, wp, tags, fac, wall_kind, wall_c, band, rng):
    """(2026-12-22) the walls as the 3D mesh shows them (wp: mesh_walls.plan) -> (wall_kind, colour, base, band, gable,
    source, sides). Brick only where brick is seen (OSM building:material=brick is often the masonry under white render);
    OSM building:colour refines a light wall's hue (the sun bleaches it in the photos) and decides where the mesh saw the
    wall in the shade only; walls nobody saw: OSM, else the colour of a measured house near by."""
    mat = str(tags.get("building:material") or "")
    ow = osm_colour(tags.get("building:colour"))
    kind, c, how = wp["kind"], wp["wall"], wp["how"]
    src = {"brick": "3D model: brick", "light": "3D model", "grey": "3D model: grey", "shade": "3D model (shade)",
           "not seen": "like a measured house near by (not seen on the 3D model)"}[how]
    if kind is None:
        c = wp.get("guess") or wall_c
        if mat == "brick" and ow is None:
            kind, c, src = "brick", mesh_walls.BRICK_USUAL, "osm material"
    if kind != "brick" and ow is not None:
        L_o = to_lab(ow[1])[0] if ow[0] == "hex" else None
        chroma = math.hypot(*to_lab(ow[1])[1:]) if ow[0] == "hex" else 99.0
        seen_light = how == "light" and wp["sure"] > 0.9
        if ow[0] == "hex":
            if not seen_light:
                c, src = tuple(float(v) for v in ow[1]), "osm"
            elif L_o >= 58 and chroma >= 8:                            # OSM's hue, as light as it is seen
                lb, lm = to_lab(ow[1]), to_lab(c)                      # (OSM's values are often too strong)
                lb = np.array([max(lb[0], lm[0] - 9), (lb[1] + lm[1]) / 2, (lb[2] + lm[2]) / 2])
                q = min(1.0, (math.hypot(*lm[1:]) + 9.0) / max(math.hypot(*lb[1:]), 1e-6))
                lb[1:] *= q                                            # (never much stronger than it is seen)
                c, src = tuple(float(v) for v in _lab2srgb(lb)), "osm hue, lightness of the 3D model"
        elif ow[1] in LIGHT_FAMILY or not seen_light:
            c_, _ = osm_shade(ow, c, WALL_FAMILY, f["osm"])
            if c_ is not None:
                c, src = c_, "osm"
        elif ow[1] == "grey":                                          # a light grey is over-bright in the sun
            c, src = WALL_FAMILY["grey"][0], "osm (light grey)"
    if kind == "brick":
        return "brick", c, None, None, None, src, wp["sides"]
    if mat in ("stone", "sandstone", "limestone"):                     # natural stone, in the colour it is seen
        return "stone", c, None, None, None, src + ", osm stone", wp["sides"]
    k = wall_kind if wall_kind.startswith("plaster") else ("plaster_smooth" if fac == "smooth" else "plaster")
    base = None
    if wp["base"]:
        base = wp["base"]
    elif fac in ("clinker_base", "stone_base"):                        # a ground floor set off in the wall's own colour
        base = ("plaster_smooth", shade(c, 0.88))
    if band is not None and band != (0.94, 0.94, 0.92):
        band = shade(c, 0.86)
    return k, c, base, band, wp.get("gable"), src, wp["sides"]


def roof_osm(f):
    """OSM's roof:colour as a colour (a family: its first shade), or mid grey"""
    oc = osm_colour((f.get("tags") or {}).get("roof:colour"))
    if oc is None:
        return (0.3, 0.3, 0.3)
    return oc[1] if oc[0] == "hex" else ROOF_FAMILY.get(oc[1], ROOF_GREY)[0]


# from the photo to the model (2026-12-22, second version): a little darker and stronger than it is seen - set so that the
# rendered roofs come out like the 3D model's in the same view (the haze, the sky's light and the tile texture pale them)
LOOK_L, LOOK_C, LOOK_WARM = -2.5, 1.42, 4.0


def real_roof(rgb, ph=None, flat=False):
    """a roof's own colour as it is built: what the NRW 3D mesh shows (sRGB in white light, mesh_walls.Roofs), with the
    clear aerial photo's colour of the same roof (ph: dop_roofs) mixed in where the two agree"""
    lb = to_lab(rgb)
    if ph is not None and ph.get("colour"):
        q = to_lab(ph["colour"])
        if float(np.linalg.norm(q - lb)) < 18.0:
            lb = 0.65 * lb + 0.35 * q
    return roof_look(lb)


def roof_look(lb):
    L, a, b = (float(v) for v in lb)
    C, h = math.hypot(a, b), math.degrees(math.atan2(b, a)) % 360
    k = 1.0 + (LOOK_C - 1.0) * min(max((C - 5.0) / 6.0, 0.0), 1.0)     # greys stay grey
    if L > 74 and C < 12 and not 200 <= h < 300:                       # white membranes, light gravel: no tint
        k = 0.5
    if 85 <= h < 215:                                                  # sedum, moss, copper: never brighter green than seen
        k = min(1.0, 24.0 / max(C, 1e-6))
    warm = LOOK_WARM * min(max((a - 6.0) / 6.0, 0.0), 1.0)
    a, b = a * k, b * k + warm
    if a > 1.0 and C < 13.0 and b < 0.75 * a:                          # a grey or brown roof is not violet (the sky again);
        a *= 0.65                                                      # dark red glazed tiles (stronger) are
        b = max(b, 0.75 * a)
    elif a > 12.0:
        b = max(b, 0.40 * a)
    return tuple(float(v) for v in _lab2srgb((min(max(L + LOOK_L, 16.0), 90.0), a, b)))


def slope_kind(kind, c):
    """the covering of a pitched roof in its measured colour: a light grey / blue-grey one is metal (standing seams)"""
    L, a, b = (float(v) for v in to_lab(c))
    if kind in ("tiles", "tiles_pan", "slate") and L > 61 and math.hypot(a, b) < 13:
        return "sheet"
    return "tiles" if kind == "slate" and coarse_of(c) != "grey" else kind


def flat_kind(c):
    """gravel, or sheets (bitumen, membranes: very dark or light) by a flat roof's colour"""
    L = float(to_lab(c)[0])
    return "gravel" if 44 < L < 70 else "bitumen"


def seen_roof(rs):
    """the roof colour of a clear reading on the 3D mesh (mesh_walls.Roofs.of), dark to light by its lightness"""
    L = rs["L"]
    if rs["kind"] == "green":
        return ROOF_FAMILY["green"][0 if L < 79 else 1]
    if rs["kind"] == "warm":
        return ROOF_BROWN[1] if L < 60 else ROOF_RED[1 if L < 63 else (2 if L < 66 else 3)]
    return ROOF_GREY[0] if L < 58 else (ROOF_GREY[1] if L < 64 else (ROOF_GREY[2] if L < 74 else (0.50, 0.51, 0.53)))


def style_plan(buildings, styles, seed=0, measured=None, photo=None, walls=None, roofs=None):
    """osm -> the house's style. A row (OSM group) shares what was built together: facade (render, clinker,
    clinker ground floor, clad gable, bands), roof, windows (size, casements, top light, glazing bars, frame
    colour, shutters), canopy, mostly its wall colour (30 % of rows: each house its own pastel); each house
    its own door (half the rows), terrace, awning, balcony, dormers, solar panels. Choices weighted by the era
    of the street (Zensus: late = 1980s-2000s, modern, postwar, rebuilt, oldtown).
    Colours (2026-12-21): OSM building:colour / roof:colour first, then measured - roofs on the aerial photo (photo:
    dop_roofs.json, a clear photo also overrules an OSM roof colour of another family), else on the NRW mesh
    (measured: mesh_colours.json) - then the palette.
    walls / roofs (2026-12-22, data/mesh_walls.py: mesh_walls.json, mesh_roofs.npz): the colour that covers most of the
    facade on the NRW 3D mesh, looked at wall by wall, decides over all of the above; the era's random claddings (brick
    or stone ground floor, slate / wood / brick gable, stone walls) are left out where the 3D mesh does not show them -
    a white house stays white all over. Roofs: a clear reading (grey / red-brown / copper) of the 3D mesh decides."""
    WP = mesh_walls.plan(walls, buildings, lambda o, n: g.stable(o, "wall_guess") % n) if walls else {}
    PH = (photo or {}).get("roofs", {}) if (photo or {}).get("version", 1) >= 2 else {}   # (v1: not calibrated)
    PR = photo_ranks(PH)
    groups = {}
    for f in buildings:
        groups.setdefault(f.get("group") or f["osm"], []).append(f)
    meas = measured_plan(measured, buildings) if measured else {}
    mirror = {}                                                        # row houses: every second one mirrored
    for mem in groups.values():
        if len(mem) > 1:
            P = np.array([(f["cx"], f["cy"]) for f in mem])
            ax = np.linalg.svd(P - P.mean(0))[2][0]
            for k, f in enumerate(sorted(mem, key=lambda f: float(np.array([f["cx"], f["cy"]]) @ ax))):
                mirror[f["osm"]] = k % 2 == 1
    out = {}
    for gk, mem in groups.items():
        st = styles.get(mem[0]["osm"], "de")
        era = st if st in FACADES else "de"
        rng = np.random.default_rng(g.stable(gk, seed, "style") % (2 ** 32))
        row = len(mem) > 1
        fac = wpick(FACADES[era], rng)
        rm = np.random.default_rng(g.stable(gk, seed, "masonry") % (2 ** 32))   # brick / stone: own generator
        ps, pb = STONE_P.get(era, (0.04, 0.07))
        r_ = rm.random()
        if r_ < ps:
            fac = "stone"
        elif r_ < ps + pb and fac != "clinker":
            fac = "stone_base"
        stone_set = wpick(STONE_SETS.get(era, STONE_SETS["late"]), rm)
        stone_c = tuple(float(v) for v in np.clip(np.asarray(g.cc0.meta().get(stone_set, {}).get("mean", (0.6, 0.58, 0.52)))
                                                  * rm.uniform(0.9, 1.1), 0, 1)) if g.cc0.available() else (0.62, 0.60, 0.55)
        stone_plinth = rm.random() < P_STONE_PLINTH.get(era, 0.08)
        brick_shade = float(rm.choice(BRICK_SHADE))
        walls = WALLS.get(st, WALLS["de"])
        pastels = [w for w in walls if not g.is_brick(w[0])]
        brick_c = wpick(BRICKS.get(era, BRICKS["late"]), rng)
        roof = pick(ROOFS.get(st, ROOFS["de"]), rng)
        r = rng.random()
        roof_kind = "tiles_pan" if r < 0.18 and era in ("late", "postwar", "oldtown", "de") else \
            ("slate" if r > 0.94 and era in ("oldtown", "rebuilt") else "tiles")
        if roof_kind == "slate":
            roof = (0.20, 0.21, 0.22)
        base_c = pick(pastels, rng) if fac != "smooth" else wpick([((0.93, 0.93, 0.91), 60), ((0.84, 0.84, 0.83), 25),
                                                                   ((0.88, 0.85, 0.79), 15)], rng)
        frame = wpick(FRAMES.get(era, FRAMES["late"]), rng)
        modern = era == "modern"
        win = {"w2": float(wpick([(1.01, 15), (1.135, 15), (1.26, 35), (1.385, 20), (1.51, 15)] if not modern else
                                 [(1.26, 20), (1.51, 30), (1.76, 30), (2.01, 20)], rng)),
               "h": float(wpick([(1.26, 30), (1.385, 45), (1.51, 25)], rng)),
               "transom": rng.random() < (0.30 if not modern else 0.05),
               "bars": int(wpick([(0, 70), (1, 22), (2, 8)] if era in ("late", "de") else
                                 ([(0, 100)] if modern else [(0, 50), (1, 35), (2, 15)]), rng)),
               "slim": modern or rng.random() < 0.15,
               "bath": wpick([((0.76, 0.76), 35), ((0.635, 0.885), 25), ((0.885, 0.635), 20), ((0.51, 0.76), 20)], rng),
               "tall_ground": rng.random() < (0.55 if modern else 0.12)}
        shutters = wpick([("roller", 72), ("klapp", 10), ("none", 18)] if not modern else [("box", 60), ("roller", 25),
                                                                                         ("none", 15)], rng)
        if fac in ("clinker", "brick_gable") and shutters == "klapp":
            shutters = "roller"
        canopy = wpick(CANOPIES.get(era, CANOPIES["late"]), rng)
        fascia = wpick([((0.92, 0.92, 0.90), 50), ((0.42, 0.29, 0.18), 30), ((0.25, 0.26, 0.28), 20)], rng)
        fascia_kind = "siding" if fascia == (0.42, 0.29, 0.18) else "plaster_smooth"
        plinth_kind = wpick([("plinth", 65), ("brick", 20), ("concrete", 15)], rng)
        plinth = brick_c if plinth_kind == "brick" else (wpick(GREYS, rng) if plinth_kind == "plinth" else CONCRETE)
        if stone_plinth:
            plinth_kind, plinth = "stone", shade(stone_c, 0.85)
        # the row's clinker: one of the 4 sets closest to the colour of the walls (formats, mixed colours, joints
        # differ) - which of the 4 is the row's pick; the colour is the house's own (measured) one, below
        brick_k = int(rm.choice(4, p=np.array([4, 3, 2, 1], float) / 10.0))
        rb = np.random.default_rng(g.stable(gk, seed, "basement") % (2 ** 32))   # own generator: nothing else moves
        basement = None
        if rb.random() < P_BASEMENT.get(era, 0.3):
            raised = rb.random() < P_RAISED.get(era, 0.5)
            bw_, bh_ = wpick(BASEMENT_SIZE, rb)
            glass_ = wpick(BASEMENT_GLASS.get(era, BASEMENT_GLASS["late"]), rb)
            plastic = rb.random() < (0.6 if era in ("late", "modern", "de") else 0.25)
            basement = {"type": "raised" if raised else "well", "z0": round(float(rb.uniform(*RAISED_Z0)), 2) if raised else Z0,
                        "w": bw_, "h": bh_ if raised else WELL_H, "glass": glass_,
                        "frame": frame if plastic else wpick([((0.38, 0.40, 0.40), 40), ((0.30, 0.33, 0.28), 20),
                                                               ((0.36, 0.27, 0.20), 20), (FRAME, 20)], rb),
                        "bars": glass_ != "blocks" and rb.random() < P_BASEMENT_BARS.get(era, 0.2),
                        "bars_c": wpick([(ANTHRACITE, 50), ((0.55, 0.56, 0.55), 30), ((0.92, 0.92, 0.90), 20)], rb),
                        "all": rb.random() < BASEMENT_ALL,
                        "well_kind": "concrete" if rb.random() < 0.5 else "plastic",
                        "well_c": wpick([((0.42, 0.43, 0.43), 50), ((0.26, 0.27, 0.28), 30), ((0.60, 0.59, 0.56), 20)], rb),
                        "grate_c": wpick([((0.60, 0.61, 0.60), 70), ((0.42, 0.43, 0.43), 30)], rb)}
        surround = (wpick([((0.94, 0.94, 0.92), 60), ((0.80, 0.80, 0.78), 40)], rng)
                    if fac in ("render", "render_rough", "bands") and rng.random() < 0.22 else None)
        same_door = rng.random() < 0.5
        door0 = (wpick(DOOR_STYLES.get(era, DOOR_STYLES["late"]), rng), pick(DOORS, rng))
        steps_kind = wpick([("concrete", 55), ("brick", 25), ("plinth", 20)], rng)
        rr_ = np.random.default_rng(g.stable(gk, seed, "handrail") % (2 ** 32))   # entrance handrails: own generator
        rail_c = wpick(HANDRAIL_C.get(era, HANDRAIL_C["late"]), rr_)
        rail_post = "round" if rail_c == HANDRAIL_STAINLESS or rr_.random() < 0.35 else "square"
        dormer_kind = wpick([("shed", 65), ("gable", 35)], rng)
        dormer_clad = wpick([("slate", 40), ("wall", 40), ("siding", 20)], rng)
        mixed = row and len(mem) > 2 and fac not in ("clinker",) and rng.random() < 0.3
        RS = {f["osm"]: roofs.of(f["outer"][0]) for f in mem} if roofs is not None else {}
        for k_ in ("grey", "warm"):                                    # a row's roofs were laid together: one lightness
            Ls = [q["L"] for q in RS.values() if q is not None and q["kind"] == k_]
            if len(Ls) > 1:
                for q in RS.values():
                    if q is not None and q["kind"] == k_ and abs(q["L"] - np.median(Ls)) < 14:
                        q["L"] = float(np.median(Ls))
        own_ = [(o_, to_lab(q["rgb"])) for o_, q in RS.items() if q is not None and q.get("rgb") is not None]
        if row and len(own_) > 1:                                      # ... and one colour, where they look alike
            for o_, lb_ in own_:
                near_ = np.array([l2 for _, l2 in own_ if np.linalg.norm(l2 - lb_) < 7.0])
                RS[o_]["rgb"] = tuple(float(v) for v in _lab2srgb(np.median(near_, 0)))
        for f in mem:
            r2 = np.random.default_rng(g.stable(f["osm"], seed, "style") % (2 ** 32))
            wall_c = pick(pastels, r2) if mixed else base_c
            wall_kind = {"render_rough": "plaster_rough", "smooth": "plaster_smooth"}.get(fac, "plaster")
            gable = base = band = None
            if fac == "clinker":
                wall_kind, wall_c = "brick", brick_c
            elif fac == "stone":
                wall_kind, wall_c = "stone", stone_c
            elif fac == "stone_base":
                base = ("stone", stone_c)
            elif fac == "clinker_base":
                base = ("brick", brick_c)
            elif fac == "slate_gable":
                gable = ("slate", (0.22, 0.23, 0.25))
            elif fac == "wood_gable":
                gable = ("siding", wpick(WOODS, rng))
            elif fac == "brick_gable":
                gable = ("brick", brick_c)
            elif fac == "bands":
                band = shade(wall_c, 0.82) if r2.random() < 0.5 else (0.94, 0.94, 0.92)
            m = meas.get(f["osm"]) or {}                               # measured on the NRW mesh (mesh_colours.py)
            src = []
            stone_kept = False
            if m.get("wall") is not None and wall_kind == "stone" and not m["brick"]:   # (2026-12-22) the row's stone
                a_, b_ = to_lab(m["wall"]), to_lab(stone_c)             # only where the 3D model shows such a colour:
                if abs(a_[0] - b_[0]) > 14 or math.hypot(a_[1] - b_[1], a_[2] - b_[2]) > 9:   # a white house stays
                    wall_kind = "plaster"                               # white
            if m.get("wall") is not None:
                stone_kept = not m["brick"] and wall_kind == "stone"        # (2026-12-21: label it so - the
                if not stone_kept:                                         # measured colour is not used there)
                    src.append("wall")
                if m["brick"]:
                    wall_kind, wall_c, base, band = "brick", m["wall"], None, None
                    gable = gable if gable and gable[0] != "brick" else None
                elif wall_kind != "stone":                            # (stone keeps its own colour)
                    wall_kind = "plaster" if wall_kind == "brick" else wall_kind
                    wall_c = m["wall"]
                    if band is not None:
                        band = shade(wall_c, 0.82) if band != (0.94, 0.94, 0.92) else band
                    if m.get("base") is not None:
                        base = ("brick", m["base"])
                        src.append("clinker ground floor")
            if wall_kind == "brick":                                   # the row's shade of its clinker
                wall_c = shade(wall_c, brick_shade)
            tg_ = f.get("tags") if isinstance(f.get("tags"), dict) else {}
            src_w = ("mesh, shade-corrected" if m.get("shade") else "mesh") if "wall" in src else \
                ("stone of the row style (measured colour not used)" if stone_kept else "palette")   # (2026-12-21)
            ow = osm_colour(tg_.get("building:colour"))
            if ow is not None and "wall" in src and not m.get("shade"):  # (2026-12-22: the 3D mesh before OSM - where it
                ow = None                                              # saw the wall in the sun; in shade: OSM)
            if ow is not None and wall_kind != "stone":
                fams = BRICK_FAMILY if wall_kind == "brick" and (ow[0] == "hex" or ow[1] in BRICK_FAMILY) \
                    else WALL_FAMILY
                if fams is WALL_FAMILY and wall_kind == "brick":       # white / blue ... brick: OSM says render
                    wall_kind = "plaster"
                c_, how = osm_shade(ow, m.get("wall") if "wall" in src else None, fams, f["osm"])
                if c_ is not None:
                    wall_c, src_w = c_, how
                    if band is not None and band != (0.94, 0.94, 0.92):
                        band = shade(wall_c, 0.82)
            wp = WP.get(f["osm"])
            sides = {}
            if wp is not None:                                         # (2026-12-22) what the facades really show
                wall_kind, wall_c, base, band, gable, src_w, sides = seen_wall(
                    f, wp, tg_, fac, wall_kind, wall_c, band, r2)
                src = [q for q in src if q != "clinker ground floor"] + (["clinker ground floor"] if wp["base"] else [])
                if wall_kind == "stone" and "Bricks008" in g.cc0.meta():   # light ashlar, not brown rubble
                    stone_set = "Bricks008"
            brick_set = None
            if g.cc0.available():                                      # the clinker set: near this colour
                bc_ = wall_c if wall_kind == "brick" else (base[1] if base and base[0] == "brick" else brick_c)
                near = g.cc0.ranked("brick", bc_)[:4]
                brick_set = near[min(brick_k, len(near) - 1)]
            roof_h, roof_kind_h = roof, roof_kind
            if m.get("roof") is not None:
                src.append("roof")
                roof_h = m["roof"]
                if roof_kind == "slate" and roof_h[0] - roof_h[2] > 0.08:
                    roof_kind_h = "tiles"
            src_r = "mesh" if m.get("roof") is not None else "palette"
            ph = PH.get(f["osm"])
            ph = ph if ph and ph.get("clear") else None                # the aerial photo, where it is clear
            mesh_r = m.get("roof")
            orc = osm_colour(tg_.get("roof:colour"))
            o_fam = (COARSE.get(orc[1]) if orc[0] == "family" else coarse_of(orc[1])) if orc is not None else None
            if orc is not None and (ph is None or o_fam is None or o_fam == ph["fam"]):
                meas_c = mesh_r if mesh_r is not None and (ph is None or coarse_of(mesh_r) == ph["fam"]) else \
                    (photo_shade(ph, PR.get(f["osm"], 0.5)) if ph is not None else mesh_r)
                c_, how = osm_shade(orc, meas_c, ROOF_FAMILY, f["osm"] + "/roof")
                if c_ is not None:
                    roof_h, src_r = c_, how.replace("mesh shade", "photo shade" if meas_c is not mesh_r else "mesh shade")
            elif ph is not None:                                       # the photo: no OSM colour, or OSM contradicts it
                if mesh_r is not None and coarse_of(mesh_r) == ph["fam"]:
                    roof_h, src_r = tuple(mesh_r), "photo family, mesh shade"
                else:
                    roof_h, src_r = photo_shade(ph, PR.get(f["osm"], 0.5)), "photo"
                if orc is not None:
                    src_r += f" (OSM said {tg_.get('roof:colour')})"
            rs = RS.get(f["osm"])                                      # (2026-12-22) the whole roof on the 3D mesh
            if rs is not None and rs["kind"] is None:
                pass
            elif rs is not None and rs["share"] >= 0.75 and rs["kind"] != coarse_of(roof_h) and \
                    not (ph is not None and ph["fam"] == coarse_of(roof_h)):   # (photo and OSM / mesh agree: leave it)
                roof_h, src_r = seen_roof(rs), "3D model (" + rs["kind"] + ", was " + src_r.split(" (")[0] + ")"
            elif rs is not None and rs["share"] >= 0.6 and rs["kind"] == "grey" == coarse_of(roof_h):
                roof_h = seen_roof(rs)                                 # slate dark, concrete / metal light
            elif rs is not None and rs["share"] >= 0.6 and rs["kind"] == "warm" and rs["L"] >= 66 and tuple(roof_h) in ROOF_BROWN:
                roof_h = ROOF_RED[2]                                   # as bright as red tiles: not brown
            if rs is not None and rs.get("rgb") is not None and (rs["kind"] is None or rs["share"] >= 0.5):
                roof_h = real_roof(rs["rgb"], ph)                      # (second version) its own colour, not a palette's
                src_r = "3D model, own colour" + (" + aerial photo" if ph is not None else "")
            if src_r != "mesh" and src_r != "palette":
                if roof_kind == "slate" and roof_h[0] - roof_h[2] > 0.08:
                    roof_kind_h = "tiles"
                elif roof_kind_h == "tiles" and coarse_of(roof_h) == "grey" and tg_.get("roof:material") == "slate":
                    roof_kind_h = "slate"
                if "own colour" in src_r:
                    roof_kind_h = slope_kind(roof_kind_h, roof_h)
            terr = wpick([("paving_slab", 42), ("paving_lock", 18), ("decking", 22), ("paving_brick", 18)], r2)
            cover = wpick([("awning", 38), ("glassroof", 22 if modern else 14), ("pergola", 8), ("none", 40)], r2)
            t = f.get("type") or ""
            balc_p = 0.35 if t.startswith("D") else (0.15 if t.startswith("A") else 0.25)
            dstyle, dcol = door0 if same_door else (wpick(DOOR_STYLES.get(era, DOOR_STYLES["late"]), r2), pick(DOORS, r2))
            dclad = dormer_clad if dormer_clad != "wall" else (wall_kind, wall_c)
            if dclad == "slate":
                dclad = ("slate", (0.22, 0.23, 0.25))
            elif dclad == "siding":
                dclad = ("siding", wpick(WOODS, rng))
                if wp is not None and wall_kind != "brick":            # (no brown boxes on the roof of a light house)
                    dclad = ("siding", (0.88, 0.88, 0.86))
            pk_, pc_ = plinth_kind, plinth
            if wp is not None and wall_kind != "brick" and pk_ == "brick":   # (no brown strip under a light house)
                pk_, pc_ = "plinth", (0.45, 0.45, 0.43)
            elif wp is not None and wall_kind != "brick" and pk_ == "stone":
                pc_ = (0.60, 0.59, 0.56)                               # (grey stone, not tan: on a slope it is a high strip)
            if gable is not None and wp is not None and coarse_of(gable[1]) == coarse_of(roof_h):
                gable = None                                           # (a steep roof seen from the side, no clad gable)
            out[f["osm"]] = {
                "sides": sides, "seen": wp,
                "style": st, "facade": fac, "mirror": mirror.get(f["osm"], False),
                "wall": wall_c, "wall_kind": wall_kind, "gable": gable, "base": base, "band": band,
                "surround": surround if wall_kind not in ("brick", "stone") else None, "roof": roof_h, "roof_kind": roof_kind_h,
                "colour_source": f"wall: {src_w}; roof: {src_r}" + ("; clinker ground floor: mesh"
                                                                       if "clinker ground floor" in src else ""),
                "plinth": pc_, "plinth_kind": pk_, "frame": frame, "win": win,
                "sill": shade(wall_c if wall_kind == "brick" else brick_c, 0.9) if wall_kind == "brick" else (0.80, 0.81, 0.82),
                "sill_kind": "brick" if wall_kind == "brick" else "alu",
                "shutters": shutters, "shutter": (0.30, 0.31, 0.33) if frame == FRAME_DARK else
                (shade(frame, 1.15) if frame != FRAME else SHUTTER), "klapp": wpick(KLAPP, rng),
                "brick_set": brick_set, "stone_set": stone_set if g.cc0.available() else None,
                "basement": basement, "handrail": handrail(f, seed, rail_c, rail_post),
                "door": dstyle, "door_c": dcol, "canopy": canopy if not (r2.random() < 0.15) else wpick(
                    CANOPIES.get(era, CANOPIES["late"]), r2),
                "steps_kind": steps_kind, "steps": brick_c if steps_kind == "brick" else
                (CONCRETE if steps_kind == "concrete" else (0.50, 0.50, 0.49)),
                "fascia": fascia, "fascia_kind": fascia_kind, "wood": wpick(WOODS, rng),
                "slot_m": float(rng.uniform(2.6, 3.3)), "margin": float(rng.uniform(0.8, 1.1)),
                "terrace": terr, "paving": wpick(PAVING[terr], r2), "terrace_depth": float(r2.uniform(2.6, 3.6)),
                "terrace_cover": cover, "awning": wpick(AWNINGS, r2), "awning_style": "stripe" if r2.random() < 0.45 else "plain",
                "awning_out": r2.random() < 0.55, "awning_box": wpick([((0.90, 0.90, 0.88), 50), (hp.ALU, 30), (ANTHRACITE, 20)], r2),
                "screen": row and r2.random() < 0.7, "screen_c": wpick(WOODS, r2), "decking": wpick(PAVING["decking"], r2),
                "balcony_p": balc_p, "balcony_slab": wpick([("concrete", 45), ("steel", 30), ("wood", 25)], r2),
                "balcony_depth": float(r2.uniform(1.3, 1.6)),
                "railing": wpick([("glass", 28), ("bars", 34), ("panel", 20), ("boards", 18)], r2),
                "railing_c": wpick([(ANTHRACITE, 40), ((0.92, 0.92, 0.90), 30), ((0.42, 0.29, 0.18), 15), (hp.ALU, 15)], r2),
                "posts": wpick([("steel", 60), ("wood", 40)], r2) if r2.random() < 0.5 else None,
                "dormer_p": 0.40, "dormer_kind": dormer_kind, "dormer_clad": dclad, "dormer_w": float(r2.uniform(2.4, 3.8)),
                "dormer_zinc": r2.random() < 0.3,
                "pv_p": {"modern": 0.45, "late": 0.25, "de": 0.25, "postwar": 0.2}.get(era, 0.1),
                "balcony": (0.90, 0.90, 0.88), "door_colour": dcol,
            }
    return out


def has_shop(f):
    if "shop" in (f.get("unique_reason") or ""):
        return True
    for p in f.get("pois", []):
        if any(k in p for k in ("shop", "healthcare", "office", "craft")):
            return True
        if p.get("amenity") and p["amenity"] not in NOT_SHOP:
            return True
    return False


OSM_BASE = True         # (2026-12-22) the walls stand on the OSM outline, LoD2 / the 3D mesh give heights and roofs
OUTLINES = True         # (2026-12-22) LoD2 blocks cut to the OSM outlines (data/outline_parts.py)


def guide_parts_height(guide):
    """the 3D model's heights for outline_parts.plan (None without a mesh guide)"""
    if guide is None:
        return None
    import guide_parts
    return guide_parts.height_fn(guide)


def build_area(items, every, lod2s, origin, into, seed=0, cache=None, cen=None, log=print, colours=None, measured=None,
               weathering=True, atlas_dir=None, terrain=None, glass_cfg=None, mesh=None, lod2_src=None, area_cfg=None,
               photo=None, guide=None, walls=None, roofs=None, facades=None):
    """every census building in items as a procedural house, one object each, into the collection
    items: census buildings to build; every: all census buildings (neighbours, garages); lod2s: LoD2 buildings of
    the tiles; origin: scene (E0, N0, H0); colours: {key: sRGB} given by hand (wins over the plan)
    guide: guide_parts.Guide (2026-12-22: the NRW mesh's shapes - set-back storeys, higher / lower parts, wrong heights)
    -> ({osm: {"object", "colours", "report"}}, area report)"""
    E0, N0, H0 = origin
    parts_of, rest = assign_parts(every, lod2s)
    absorbed = absorbed_by(every, parts_of)                            # inside another house's LoD2 block
    tiled = set()
    if OUTLINES:                                                       # (2026-12-22) every building inside its OSM outline
        import outline_parts
        try:
            parts_of, absorbed, st_, tiled = outline_parts.plan(
                every, parts_of, rest, absorbed, guide_parts_height(guide), log=log)
            log(f"  OSM outlines: LoD2 did not fit {st_['buildings']} buildings - {st_['cut']} blocks over other buildings cut, "
                f"{st_['filled']} buildings with missing parts filled, {st_['freed']} that were inside another building's "
                f"block have their own shape again")
            parts_of, nh_ = outline_parts.heal(parts_of, guide_parts_height(guide), every)
            log(f"  roofs: {nh_} LoD2 parts had open or foreign roof faces (a face over two parts belonged to one) - closed")
        except Exception as ex:                                         # noqa: BLE001  (LoD2 as it is)
            log(f"  OSM outlines: not done ({ex})")
    # heights LoD2 does not have (2026-12-18): OSM building:part towers, roof heights not measured -> the NRW mesh
    oparts = osm_building_parts(cen) if cen is not None else []
    oc = np.asarray([np.mean(np.asarray(o["ring"], float)[:, :2], 0) for o in oparts]).reshape(-1, 2)
    height_note, lod2_check, synth_of = {}, [], set()
    guide_note, base_note = {}, {}
    if guide is not None:
        guide.levels_fit = levels_fit
    for f in items:
        if f["osm"] in absorbed:
            continue
        ps = parts_of.get(f["osm"])
        if not ps:                                                     # no LoD2: the OSM outline, a roof from OSM
            ps = [synth_part(f, f.get("z_ground") if f.get("z_ground") is not None else H0)]
            synth_of.add(f["osm"])
        if f.get("type") != "G" and (len(oc) or mesh is not None):
            O = np.asarray(f["outer"][0], float)[:, :2]
            lo, hi = O.min(0), O.max(0)
            mine = [oparts[i] for i in np.nonzero((oc[:, 0] >= lo[0]) & (oc[:, 0] <= hi[0]) & (oc[:, 1] >= lo[1]) &
                                                  (oc[:, 1] <= hi[1]))[0]] if len(oc) else []
            try:
                ps, note, chk = refine_parts(f, ps, mesh, lod2_src or {}, mine, area_cfg)
            except Exception as ex:                                     # noqa: BLE001  (heights as LoD2 has them)
                note, chk = None, None
                log(f"  heights {f['osm']}: {ex}")
            if note:
                height_note[f["osm"]] = note
            if chk:
                chk["name"] = f.get("tags", {}).get("name") or " ".join(filter(None, (
                    f.get("tags", {}).get("addr:street"), f.get("tags", {}).get("addr:housenumber"))))
                lod2_check.append(chk)
        if guide is not None and f.get("type") != "G":                 # (2026-12-22) shapes OSM and LoD2 do not have
            try:
                ps, gnote = guide.apply(f, ps, roof_z_at, part_roof, area_cfg)
            except Exception as ex:                                     # noqa: BLE001  (the part as it was)
                gnote = None
                log(f"  mesh guide {f['osm']}: {ex}")
            if gnote:
                guide_note[f["osm"]] = gnote
        if OSM_BASE and OUTLINES and f.get("type") != "G" and (f.get("use") or {}).get("kind") != "landmark":
            try:                                                       # (2026-12-22) the walls on the OSM outline
                ps, onote = outline_parts.on_outline(f, ps)
            except Exception as ex:                                     # noqa: BLE001  (LoD2's outline)
                onote = None
                log(f"  OSM outline {f['osm']}: {ex}")
            if onote:
                base_note[f["osm"]] = onote
        parts_of[f["osm"]] = [bridge_part(f, p) for p in ps]
    log(f"  OSM outlines are the base of {len(base_note)} buildings (their walls; heights and roofs: 3D mesh, LoD2)")
    cov = Cover()
    for f in every:
        for k, p in enumerate(parts_of.get(f["osm"], [])):
            if p.get("bridge"):                                        # (open below: hides no wall)
                continue
            cov.add((f["osm"], k), [[(x - E0, y - N0, z - H0) for x, y, z in q] for q in p["roofs"]])
    # (LoD2 buildings OSM does not have - `rest` - are NOT in cov: they are not built, so they cover nothing; until
    # 2026-12-22 they were, and the walls "inside" them were left out: open houses at 155 places)
    by = {f["osm"]: f for f in every}
    for f in items:                                                    # massing: a row sets back its top storey
        f["_same_row"] = all(by[k]["group"] == f.get("group") for k in f.get("nbrs", [])    # together
                             if k in by and by[k]["type"] != "G")
    if cen is not None:                                                # OSM entrances (where the front doors are)
        for f, pts in entrances_of(cen).items():
            if f in by:
                by[f]["entrances"] = pts
    styles = area_styles(items, cen, cache) if cen is not None and cache is not None else {}
    cols_of = style_plan(items, styles, seed, measured, photo, walls, roofs)
    for c in cols_of.values():                                         # colours given by hand win
        for k, v in (colours or {}).items():
            c["door_c" if k == "door" else k] = v
    ring_bb = {}
    for f in every:
        if f["type"] == "G":
            continue
        for k, p in enumerate(parts_of.get(f["osm"], [])):
            R = np.asarray(p["ring"], float)
            ring_bb.setdefault(f["osm"], []).append((R.min(0), R.max(0), p["ring"]))
    atlas = weather.Atlas() if weathering else None                   # dirt, streaks, faded colour, moss
    streets_all = []                                                   # (shop fronts / balconies: facing a street?)
    for s_ in (cen or {}).get("streets", []):
        if s_.get("kind") in ("steps", "corridor", "elevator", "platform", "proposed", "construction", "raceway"):
            continue
        S = np.asarray(s_["line"], float)[:, :2]
        if len(S) >= 2:
            streets_all.append((S, (S.min(0), S.max(0))))
    res, tot = {}, {"buildings": 0, "parts": 0, "synth": 0, "failed_parts": 0, "failed": 0, "windows": 0,
                    "doors": 0, "roof_windows": 0, "balconies": 0, "hidden_walls": 0, "chimneys": 0,
                    "triangles": 0, "shops": 0}
    for f in items:
        osm = f["osm"]
        if osm in absorbed:                                            # built with the house that has its LoD2
            res[osm] = {"absorbed_by": absorbed[osm]}
            tot["absorbed"] = tot.get("absorbed", 0) + 1
            continue
        parts = parts_of.get(osm, [])
        if not parts:
            zg = f.get("z_ground") if f.get("z_ground") is not None else H0
            parts = [synth_part(f, zg)]
            synth_of.add(osm)
        if osm in synth_of:
            tot["synth"] += 1
        areas = [0.0 if p.get("on_roof") else ring_area(p["ring"]) for p in parts]   # (a part on the roof: not main)
        main_k = int(np.argmax(areas))
        bx, by_, bh = f["cx"], f["cy"], parts[main_k]["zg"]
        borigin = (bx, by_, bh)
        O = np.asarray(f["outer"][0], float)
        lo, hi = O.min(0) - 1.0, O.max(0) + 1.0
        nb = [r for n, lst in ring_bb.items() if n != osm for rlo, rhi, r in lst
              if not ((rhi < lo).any() or (rlo > hi).any())]
        nb += [by[n]["outer"][0] for n in f.get("nbrs", []) if n in by and by[n]["type"] != "G" and n not in absorbed]
        cols = cols_of[osm]
        use = f.get("use")
        shop = (use.get("gf") in SHOP_GF) if use else has_shop(f)     # use profile: its ground floor
        sl = []                                                        # streets near it, in its frame
        for S, (slo, shi) in streets_all:
            if not ((shi < lo - 30).any() or (slo > hi + 30).any()):
                sl.append(S - np.array([bx, by_]))
        t = f["type"]
        chim = 0.0 if t in ("U", "B2") else (0.35 if t[0] == "A" else (0.3 if t[0] == "B" else 0.6))
        bsm = basement_fit(f, parts[main_k], cols["basement"], cols.get("style")) \
            if cols.get("basement") and not shop and (not use or use.get("kind") in ("residential", "mixed")) else None
        B = g.Builder()
        if atlas is not None:
            wr = np.random.default_rng(g.stable(osm, seed, "weather") % (2 ** 32))
            heavy = np.random.default_rng(g.stable(osm, seed, "weather_heavy") % (2 ** 32)).random() < weather.P_HEAVY
            wp = weather.profile(massing.era_of(cols.get("style")), cols.get("wall_kind"), cols.get("sill_kind"), wr, heavy)
            B.weather = weather.House(atlas, (bx - E0, by_ - N0, bh - H0), wp, int(wr.integers(1 << 30)))
        rep_b = {"parts": 0}
        gdec = glassmod.decide(f, glass_cfg)                           # glass walls? (glass.py: area.json, OSM, curves)
        tops = [max(z for q in p_["roofs"] for _, _, z in q) for p_ in parts]
        bigc = bigmod.candidate(f, glass_cfg) is not None and \
            (f["osm"] in ((glass_cfg or {}).get("facade") or {}) or bigmod.is_big(f, parts))   # (bigfacade.py)
        for k, p in enumerate(parts):
            on_roof = bool(p.get("on_roof"))                           # (a tower on the roof: the parts under it
            others = [q["ring"] for j, q in enumerate(parts) if j != k and tops[j] > p["zg"] + 1.0     # are no walls;
                      and not (q.get("on_roof") and not on_roof and q["zg"] >= tops[k] - 0.8)           # nor is what
                      and not (tops[j] < tops[k] - 2.6 and not q.get("on_roof"))]   # (a lower part: windows over it)

            #                                                            stands on this part's own roof)
            def cover(x, y, _skip=frozenset({(osm, k)})):
                z = cov.z(x + bx - E0, y + by_ - N0, skip=_skip)
                return None if z is None else z + H0 - bh
            tz = None
            if terrain is not None and not on_roof and terrain.covers(bx, by_):   # the ground (NRW DGM) in its frame
                def tz(x, y, _bx=bx, _by=by_, _bh=bh):
                    return terrain.z(np.asarray(x, float) + _bx, np.asarray(y, float) + _by) - _bh
            use_terrace = bool(p.get("top_storey")) and any(q.get("terrace") for q in parts) and not bigc
            pcols = cols
            flat_p = roofs is not None and max(max(z for _, _, z in q) - min(z for _, _, z in q) for q in p["roofs"]) < 0.3
            if roofs is not None and (len(parts) > 1 or flat_p):       # (2026-12-22) each part's own roof colour (the
                rs = roofs.of(p["ring"], flat=flat_p)                               # Dom: copper tower, grey-brown nave)
                if rs is not None and rs["green"] >= 0.35 and \
                        (rs["green"] >= 0.6 or coarse_of(roof_osm(f)) == "green"):
                    rs = dict(rs, kind="green", share=1.0, L=75.0)       # (a steep copper spire: partly in shadow)
                if rs is not None and rs.get("rgb") is not None and rs["m2"] >= 15:
                    rc_ = real_roof(rs["rgb"])
                    if np.linalg.norm(to_lab(rc_) - to_lab(cols["roof"])) < 7.0:   # (the same roof: one colour)
                        rc_ = None
                    if rc_ is not None:
                        pcols = dict(cols, roof=rc_, roof_kind=slope_kind(cols["roof_kind"], rc_))
                        tot["part_roofs"] = tot.get("part_roofs", 0) + 1
                elif rs is not None and rs["share"] >= 0.7 and rs["m2"] >= 15 and rs["kind"] != coarse_of(cols["roof"]):
                    rc_ = seen_roof(rs)
                    pcols = dict(cols, roof=rc_, roof_kind="tiles" if cols["roof_kind"] == "slate" and rs["kind"] != "grey"
                                 else cols["roof_kind"])
                    tot["part_roofs"] = tot.get("part_roofs", 0) + 1
            if roofs is not None and "own colour" in str(cols.get("colour_source")):   # a flat roof: its colour, its patches
                pcols = dict(pcols, roof_seen=True, roof_patches=roofs.patches(p["ring"]) if flat_p else None)
            big_ = None
            if bigc and not use_terrace:
                big_ = bigmod.decide(f, p, glass_cfg, cols.get("style"), seed, cols.get("seen"), facades,
                                     areas[k] / max(sum(areas), 1.0))
                if big_ is not None and flat_p and roofs is not None:  # solar rows, skylights: where the 3D model shows them
                    tg_ = roofs.things(p["ring"])
                    if tg_ is not None:
                        big_["pv"] = tg_["pv"] >= 0.055
                        if "skylights" not in str((glass_cfg or {}).get("facade", {}).get(osm)):
                            big_["sky"] = 0.04 <= tg_["bright"] < 0.35
            try:
                _, rep = build_house(f, p, nb + others, borigin, pcols, seed, B=B, main=(k == main_k) and not p.get("bridge"),
                                     cover=cover,
                                     shop=shop and not on_roof and (k == main_k or bool(use)), chimney_p=chim,
                                     ring=p["ring"], basement=None if on_roof else bsm,
                                     streets=sl if cen is not None else None, terrain=tz, glass=gdec,
                                     upper=upper_of(p, parts, borigin) if use_terrace else None,
                                     low_rings=[q["ring"] for j, q in enumerate(parts) if j != k and not q.get("on_roof")
                                                and p["zg"] + 1.0 < tops[j] < tops[k] - 2.6],
                                     big=big_)
            except Exception as ex:                                      # noqa: BLE001  (one odd part: skip it)
                tot["failed_parts"] += 1
                log(f"  house {osm} part {k}: {ex}")
                continue
            rep_b["parts"] += 1
            for key, v in rep.items():
                if key not in ("levels", "roof_levels", "storey_m", "ground_storey_m", "shared_walls") and isinstance(v, int):
                    rep_b[key] = rep_b.get(key, 0) + v
            if k == main_k:
                rep_b.update(storey_base_m=rep.get("storey_base_m", 0.0))
            if rep.get("big_door"):
                rep_b["entrance"] = rep["big_door"]
            if rep.get("big_facade"):
                rep_b.setdefault("facade_why", []).append(f'{p["id"]}: {rep["big_facade"]} ({big_["why"]})')
                rep_b["facade"] = "+".join(sorted(set(filter(None, (rep_b.get("facade") or "").split("+"))) |
                                                  {rep["big_facade"]}))
                rep_b.update(levels=rep["levels"], storey_m=rep["storey_m"], ground_storey_m=rep["ground_storey_m"])
            if rep.get("glass"):
                rep_b["glass"] = rep["glass"]
                rep_b.update(levels=rep["levels"], roof_levels=rep["roof_levels"], storey_m=rep["storey_m"],
                             ground_storey_m=rep["ground_storey_m"], storey_model=rep["storey_model"])
        if not rep_b["parts"]:
            B.bm.free()
            tot["failed"] += 1
            continue
        if atlas is not None:
            weather.assign(B, B.weather)
        me = bpy.data.meshes.new(f"house {osm}")
        B.to_mesh(me)                                                  # shared materials + the tint attribute
        B.bm.free()
        ob = bpy.data.objects.new(f"{osm.replace('/', '_')} procedural", me)
        ob.location = (bx - E0, by_ - N0, bh - H0)
        ob["osm"], ob["type"], ob["kind"] = osm, t, "procedural"
        if cols.get("colour_source"):                                  # (2026-12-21) OSM / mesh / palette
            ob["colour_source"] = cols["colour_source"]
        if rep_b.get("facade"):                                        # big buildings (bigfacade.py): the style
            ob["facade"] = rep_b["facade"]
            tot.setdefault("big_list", []).append((osm, rep_b["facade"], rep_b.get("big_walls", 0)))
        if rep_b.get("glass"):                                         # select them: the object's "glass" property
            ob["glass"] = rep_b["glass"]
            tot.setdefault("glass_list", []).append((osm, rep_b["glass"], rep_b.get("glass_walls", 0)))
        into.objects.link(ob)
        rep_b["triangles"] = sum(len(pl.vertices) - 2 for pl in me.polygons)
        if atlas is not None:                                          # years since facade / roof were done
            rep_b["weather_years"] = [B.weather.p["years"], B.weather.p["roof_years"]]
            if B.weather.p["heavy"]:
                rep_b["weather_heavy"] = 1                             # a neglected house (strong streaks)
        rep_b["shop"] = shop
        if height_note.get(osm):                                       # heights LoD2 did not have (see refine_parts)
            rep_b["heights"] = height_note[osm]
            ob["heights"] = height_note[osm]
            tot.setdefault("height_fixes", []).append((osm, height_note[osm]))
        if base_note.get(osm):
            rep_b["outline"] = base_note[osm]
        if guide_note.get(osm):                                        # shapes from the NRW mesh (guide_parts.py)
            rep_b["mesh_guide"] = guide_note[osm]
            ob["mesh_guide"] = guide_note[osm]
            tot.setdefault("guide_list", []).append((osm, guide_note[osm]))
        if rep_b.get("dormers_real"):
            ob["dormers_from_3d_model"] = rep_b["dormers_real"]
        if bsm is not None and rep_b.get("basement_windows"):
            rep_b["basement"] = f'{bsm["type"]} {bsm["z0"]:.2f} m {bsm["glass"]}{" bars" if bsm["bars"] else ""}'
        res[osm] = {"object": ob, "colours": cols, "report": rep_b, "origin": [bx, by_, bh],
                    "lod2": [p["id"] for p in parts]}
        tot["buildings"] += 1
        tot["parts"] += rep_b["parts"]
        tot["shops"] += int(shop)
        tot["chimneys"] += rep_b.get("chimney", 0)
        for key, v in rep_b.items():
            if key not in ("parts", "levels", "roof_levels", "chimney", "shop") and isinstance(v, int):
                tot[key] = tot.get(key, 0) + v
    tot["lod2_without_osm"] = len(rest)
    tot["lod2_check"] = lod2_check
    built = [r for r in res.values() if "object" in r]                # (not the absorbed ones)
    hp.finish_frames(log)                                              # the window frame atlas
    if atlas is not None and built:                                    # the weathering atlas: pages (UDIM tiles)
        if atlas_dir is not None:
            folder = Path(atlas_dir)
        elif cen is not None and cen.get("area"):
            folder = HERE / "areas" / str(cen.get("area"))
        else:
            import tempfile
            folder = Path(tempfile.mkdtemp(prefix="weathering_"))
        img = weather.image(weather.save_pages(atlas, folder, log=log))
        weather.normalize([r["object"] for r in built], atlas)
        mats = {m.name: m for r in built for m in r["object"].data.materials if m is not None}
        tot["weathered_materials"] = weather.hook(mats.values(), weather.node_group(img))
    return res, tot


# ----------------------------------------------------------------------------- command line

def jsonable(v):
    """the style dict as JSON (tuples -> lists, numpy numbers -> float)"""
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def hexcol(s):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) / 255 for i in (0, 2, 4))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        sys.exit("blender -b -P house.py -- <area> <way/id> [--wall hex] [--roof hex] [--door hex] [--seed N] [--out dir] "
                 "[--massing] [--steps N]")
    area, osm = argv[0], argv[1]
    given = {}                                                         # colours by hand; the rest: the area plan
    seed, out_dir = 0, None
    i = 2
    while i < len(argv):
        k = argv[i]
        if k in ("--wall", "--roof", "--door", "--plinth", "--frame", "--shutter", "--balcony"):
            given[k[2:]] = hexcol(argv[i + 1]); i += 1
        elif k == "--seed":
            seed = int(argv[i + 1]); i += 1
        elif k == "--out":
            out_dir = Path(argv[i + 1]); i += 1
        elif k == "--massing":
            global MASSING
            MASSING = True
        elif k == "--steps":
            set_steps(int(argv[i + 1])); i += 1
        else:
            sys.exit(f"unknown option {k}")
        i += 1
    cen = json.loads((HERE / "areas" / area / "census.json").read_text(encoding="utf-8"))
    by = {b["osm"]: b for b in cen["buildings"]}
    f = by.get(osm)
    if f is None:
        sys.exit(f"{osm} is not in areas\\{area}\\census.json")
    x, y = f["cx"], f["cy"]
    every = [b for b in cen["buildings"] if abs(b["cx"] - x) < 150 and abs(b["cy"] - y) < 150]
    keys = {(int((x + dx) // 1000), int((y + dy) // 1000)) for dx in (-150, 150) for dy in (-150, 150)}
    lod2s = []
    for e, n in sorted(keys):
        lod2s += describe.lod2_compact(e, n, HERE / "areas" / "_lod2")
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    mc = HERE / "areas" / area / "mesh_colours.json"                   # real colours (mesh_colours.py), if measured
    import tempfile                                    # one house: its weathering pages go to a temporary folder
    res, tot = build_area([f], every, lod2s, (x, y, 0.0), bpy.context.scene.collection, seed,   # (not the area's)
                          cache=HERE / "areas" / "_zensus", cen=cen, colours=given,
                          atlas_dir=Path(tempfile.mkdtemp(prefix="weathering_")),
                          measured=json.loads(mc.read_text(encoding="utf-8")) if mc.exists() else None,
                          photo=json.loads((HERE / "areas" / area / "dop_roofs.json").read_text(encoding="utf-8"))
                          if (HERE / "areas" / area / "dop_roofs.json").exists() else None)
    if osm not in res:
        sys.exit(f"{osm}: could not be built (see above)")
    r = res[osm]
    if r.get("absorbed_by"):
        sys.exit(f"{osm}: stands inside the LoD2 block of {r['absorbed_by']} - built with that house")
    ob = r["object"]
    zg = r["origin"][2]
    ob.location = (0.0, 0.0, 0.0)                                      # the model's 0,0,0 = cx, cy at the ground
    if out_dir is None:
        hits = sorted((HERE / "buildings").glob(f"{osm.replace('/', '_')}_*"))
        out_dir = hits[0] if hits else HERE / "buildings" / osm.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    name = out_dir.name
    glb = out_dir / f"{name}_procedural.glb"
    bpy.ops.object.select_all(action='DESELECT')
    ob.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(glb), export_format='GLB', use_selection=True, export_yup=True)
    info = {"name": name, "osm": osm, "made_by": "house.py (procedural: NRW LoD2 + OSM + German building rules)",
            "place": {"origin_utm32": [x, y], "ground_height_dhhn2016": zg,
                      "axes": "glTF: +X east, +Y up, -Z north; Blender after import: +X east, +Y north, +Z up; metres",
                      "place_in_world": "put the model's (0, 0, 0) on origin_utm32 at ground_height_dhhn2016"},
            "lod2": r["lod2"], "style": jsonable(r["colours"]),
            "report": r["report"]}
    (out_dir / f"{name}_procedural.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{osm}: {glb}")
    print(f"  {r['report']}")


if __name__ == "__main__":
    main()
