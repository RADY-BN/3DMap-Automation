r"""
house.py - a house built from its measured shape and German building rules (no photo, no AI model): the NRW LoD2
building (footprint, walls, roof faces from airborne laser scanning) plus OSM (storeys, roof storeys, entrance)
and the street, dressed the way houses in Paderborn are built:

    walls      render (or brick) on a darker plinth (Sockel); ground floor raised 45 cm (3 steps at the door)
    windows    white tilt-and-turn windows set into the wall, aluminium sills, roller shutters (some half down),
               on every storey a wall reaches: a slot grid per wall; front door (with canopy and steps) on the
               street side, a terrace door at the back, windows in the gables for the roof storey(s), a small one
               in the gable peak; no windows on walls shared with a neighbour
    roof       LoD2 roof faces as a slab: eaves / verge overhang, white fascia and soffit, ridge tiles, gutters,
               downpipes, roof windows for a used roof storey, a chimney
Kit (walls with openings, roof slab, plinth, gutters, textures with normal maps): garages.py.

    blender -b -P house.py -- lieth way/336569829
    blender -b -P house.py -- lieth way/336569829 --wall e6e3dc --roof 5c4142 --door 3a3d42 --seed 2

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
    colours    by row (OSM group): roof, frames, mostly one wall colour (30 % of rows every house its own pastel),
               chosen by the era of the street (Zensus 100 m cell -> describe.ERA_STYLE: late = 1980s-2000s
               render / clinker, modern, postwar, rebuilt, oldtown); garages take their house's colours
    shops      a building with shops / offices / a pharmacy ... inside (OSM POIs): shop windows on the ground floor
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import garages as g                                                    # noqa: E402
import describe                                                        # noqa: E402

Z = g.Z
WALL, ROOF, PLINTH = (0.90, 0.89, 0.86), (0.36, 0.26, 0.26), (0.34, 0.34, 0.35)
FRAME, DOOR, SHUTTER = (0.93, 0.93, 0.91), (0.23, 0.25, 0.27), (0.58, 0.60, 0.61)
CLINKER, CONCRETE, ANTHRACITE = (0.33, 0.23, 0.21), (0.62, 0.61, 0.58), (0.23, 0.24, 0.26)
Z0 = 0.45                                       # ground floor above the ground (3 steps)
# window kinds: width, height, sill above the floor, casements, shutter
WINDOWS = {"W2": (1.26, 1.385, 0.90, 2, True), "W1": (0.76, 1.385, 0.90, 1, True), "WS": (0.76, 0.76, 1.50, 1, False),
           "T2": (1.76, 2.20, 0.00, 2, True), "P": (0.60, 0.60, 0.00, 1, False),
           "SHOP": (2.40, 2.45, -0.30, 3, False)}                     # shop window: 15 cm above the ground


# ----------------------------------------------------------------------------- textures (added to garages' kit)

def window_pattern(W, H, n_cas):
    """white frame, casements with handles, glass that reflects the sky over a dark room, sometimes a curtain"""
    def make(rng):
        V, U = g._grid()
        x, y = U * W, V * H
        F, C = 0.065, 0.07
        frame = (x < F) | (x > W - F) | (y < F) | (y > H - F)
        cw = (W - 2 * F) / n_cas
        k = np.clip(((x - F) // cw).astype(int), 0, n_cas - 1)
        lx = x - F - k * cw
        cas = ~frame & ((lx < C) | (lx > cw - C) | (y < F + C) | (y > H - F - C))
        glass = ~frame & ~cas
        groove = ~frame & ((np.abs(lx) < 0.006) | (np.abs(lx - cw) < 0.006))
        hx = np.where(k % 2 == 0, F + (k + 1) * cw - C / 2, F + k * cw + C / 2)
        handle = (np.abs(x - hx) < 0.012) & (y > H * 0.48) & (y < H * 0.48 + 0.13) & (n_cas > 1)
        fine = g._noise(g.TEX_N, rng, ((120, 1.0),))
        sky = 0.16 + 0.24 * (y / H) ** 1.5 + 0.03 * g._noise(g.TEX_N, rng, ((3, 1.0),))
        streak = 0.06 * np.exp(-((x * 0.7 - y * 0.5 - 0.2 * W) / (0.12 * W)) ** 2)
        gl = np.dstack([sky * 0.80 + streak, sky * 0.90 + streak, sky * 1.05 + streak])
        if rng.random() < 0.6:                                         # a net curtain behind the glass
            folds = 0.5 + 0.5 * np.cos(2 * np.pi * x / 0.07 + 0.6 * g._noise1(g.TEX_N, rng, 30)[None, :])
            a = 0.30 * (0.7 + 0.3 * folds) * (y < H - F - C - 0.02)
            gl = gl * (1 - a[..., None]) + np.array([0.80, 0.79, 0.75])[None, None, :] * a[..., None]
        h = 0.03 * frame + 0.02 * cas - 0.006 * groove + 0.0002 * fine

        def alb(c, gl=gl, glass=glass, handle=handle, groove=groove, fine=fine):
            out = np.asarray(c)[None, None, :] * (1 + 0.01 * fine)[..., None]
            out[glass] = gl[glass]
            out[groove] *= 0.75
            out[handle] = (0.80, 0.80, 0.78)
            return out
        return alb, h, (W, H)
    return make


def front_door_pattern(rng):
    """door 1.1 x 2.1 m: frame, flat leaf with a frosted glass strip and a steel bar handle"""
    W, H = 1.1, 2.1
    V, U = g._grid()
    x, y = U * W, V * H
    frame = (x < 0.07) | (x > W - 0.07) | (y > H - 0.07)
    glass = (x > 0.24) & (x < 0.40) & (y > 0.35) & (y < 1.85)
    bar = (np.abs(x - (W - 0.22)) < 0.014) & (y > 0.75) & (y < 1.55)
    fine = g._noise(g.TEX_N, rng, ((140, 1.0),))
    h = 0.02 * frame + 0.012 * bar - 0.004 * glass + 0.0002 * fine

    def alb(c, frame=frame, glass=glass, bar=bar, fine=fine):
        out = np.asarray(c)[None, None, :] * (1 + 0.015 * fine)[..., None]
        out[frame] *= 0.85
        out[glass] = (0.62, 0.65, 0.66)
        out[bar] = (0.72, 0.73, 0.74)
        return out
    return alb, h, (W, H)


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


for _k, (_w, _h, _s, _n, _r) in WINDOWS.items():
    g.EXTRA[f"win_{_k}"] = window_pattern(_w, _h, _n)
g.EXTRA["frontdoor"] = front_door_pattern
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


def build_house(f, lod2, nbr_rings, origin, cols, seed=0, front=None, B=None, main=True, cover=None, shop=False,
                chimney_p=1.0, ring=None):
    """f: census building; lod2: compact LoD2 building (or one part of it: {"ground", "roofs", "zg"});
    nbr_rings: neighbours' outlines (UTM; other parts of the same building too); origin (E, N, H)
    B: add to this Builder (one mesh for all parts of a building); main: the main part (front door, OSM storeys,
    chimney); cover(x, y) -> height of a neighbour's roof over a point (local frame) or None: a shared wall that
    is covered all along is left out (nobody sees it), an opening with something built in front of it is too;
    shop: shop windows on the ground floor (not at the back); ring: the ground ring to use (default: the longest)
    -> (bmesh Builder, report)"""
    E0, N0, H0 = origin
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
    edges = [g.Edge(Q[i], Q[(i + 1) % n]) for i in range(n)]
    shared = []
    for ed in edges:
        mid = (ed.a + ed.b) / 2
        shared.append(any(min(g.seg_dist(mid, np.array(r[k]) - (E0, N0), np.array(r[k + 1]) - (E0, N0))
                              for k in range(len(r) - 1)) < 0.4 for r in nbr_rings))
    eaves_z = min(float(P[:, 2].min()) for P, _, _ in roof.p) - zg
    top_z = roof.top() - zg
    tags = f.get("tags", {}) if main else {}
    try:
        levels = max(1, int(float(tags.get("building:levels"))))
    except (TypeError, ValueError):
        levels = max(1, int(round((eaves_z - Z0 - (1.0 if pitched else 0.35)) / 2.8)))
    try:
        roof_levels = int(float(tags.get("roof:levels")))
    except (TypeError, ValueError):
        roof_levels = 1 if pitched and top_z - eaves_z > 2.6 else 0
    flats = tags.get("building") in ("apartments", "dormitory") or levels >= 3   # balconies at the back
    knee = 1.0 if roof_levels else 0.35
    fh = float(np.clip((eaves_z - Z0 - knee) / levels, 2.6, 3.1))
    floors = [zg + Z0 + i * fh for i in range(levels)]
    attic = [zg + Z0 + levels * fh + i * 2.65 for i in range(roof_levels)]
    if front is None:
        front = np.array([math.sin(math.radians(f.get("front_deg") or 180)), math.cos(math.radians(f.get("front_deg") or 180))])
    score = [float(ed.nout[:2] @ front) for ed in edges]
    free = [i for i in range(n) if not shared[i] and edges[i].L > 1.5]
    i_front = max(free, key=lambda i: score[i]) if free else None
    i_back = min(free, key=lambda i: score[i]) if free else None
    if not main:                                                       # an annex: windows, no entrance
        i_front = None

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
    wall_brick = g.is_brick(cols["wall"])
    wall_m = B.mat("brick" if wall_brick else "plaster", cols["wall"], 0.9)
    plinth_m = B.mat("plinth", cols["plinth"], 0.85)
    sill_m = B.mat("sill", (0.80, 0.81, 0.82), 0.4, 0.5, textured=False)
    shutter_m = B.mat("shutter", cols["shutter"], 0.5)
    zinc = B.mat("zinc", g.ZINC, 0.45, 0.6, textured=False)
    rep = {"levels": levels, "roof_levels": roof_levels, "storey_m": round(fh, 2), "windows": 0, "doors": 0,
           "roof_windows": 0, "shared_walls": int(sum(shared))}
    if pitched:
        profs = [[(t, z - 0.05) for t, z in g.wall_top(e.a, e.b, roof, zg + eaves_z)] for e in edges]
    else:
        zt = [roof.z(*q) or zg + eaves_z for q in g.offset_ring(Q, [-0.05] * n)]
        profs = [[(0.0, zt[i]), (1.0, zt[(i + 1) % n])] for i in range(n)]

    def slots_of(ed):
        m = 0.9
        usable = ed.L - 2 * m
        ns = max(1, int(usable / 2.9) + 1) if usable > 0 else 1
        slots = [0.5] if ns == 1 else [(m + usable * k / (ns - 1)) / ed.L for k in range(ns)]
        return slots, min(range(ns), key=lambda k: abs(slots[k] - 0.5) + 0.01 * k)

    if i_front is not None:                                            # the entrance: the street wall, else the
        zf0 = zg + Z0                                                  # free wall next best facing the street
        for i in sorted(free, key=lambda i: -score[i]):                # where the door fits (height, a garage)
            if score[i] < -0.3:
                break
            ed = edges[i]
            slots, mid = slots_of(ed)
            o = (slots[mid] - 0.55 / ed.L, slots[mid] + 0.55 / ed.L, zf0, zf0 + 2.1)
            if o[0] > 0.02 and o[1] < 0.98 and g.prof_min(profs[i], o[0], o[1]) >= o[3] + 0.3 and not blocked(ed, o):
                i_front = i
                if i_back == i:
                    i_back = min((j for j in free if j != i), key=lambda j: score[j], default=None)
                break

    def win(kind, tc, ed, zf, _ops=None):
        w, h, sill, _, _ = WINDOWS[kind]
        t0, t1 = tc - w / 2 / ed.L, tc + w / 2 / ed.L
        z0 = zf + sill
        return (t0, t1, z0, z0 + h, kind) if t0 > 0.02 and t1 < 0.98 else None

    rep["hidden_walls"] = 0
    shop_spans = []
    for i, ed in enumerate(edges):
        prof = profs[i]
        ops = []
        if shared[i] and cover is not None:                            # a party wall inside the neighbour: skip
            ts = sorted({0.02, 0.5, 0.98} | {min(max(t, 0.02), 0.98) for t, _ in prof})
            zc = [cover(*ed.P(t, 0.0, 0.2)[:2]) for t in ts]
            if all(z is not None and z >= zprof_ok - 0.05 for z, zprof_ok in zip(zc, (g.zprof(prof, t) for t in ts))):
                rep["hidden_walls"] += 1
                continue
        if not shared[i] and ed.L >= 1.5:
            slots, mid = slots_of(ed)
            ns = len(slots)
            balc = ([k for k in range(ns) if k % 3 == 1] or [mid]) if flats else [mid]
            for fl, zf in enumerate(floors):
                for k, tc in enumerate(slots):
                    if fl == 0 and i == i_front and k == mid:
                        kind = "DOOR"
                    elif i == i_back and k in balc and ed.L > 4 and (fl == 0 or flats):
                        kind = "T2"
                    elif i == i_front and k == mid:
                        kind = "W1"                                    # over the door: the stairs
                    elif shop and fl == 0 and i != i_back and ed.L >= 3.4:
                        kind = "SHOP"
                    elif i not in (i_front, i_back) and rnd.random() < 0.3:
                        kind = "W1" if rnd.random() < 0.6 else "WS"
                    else:
                        kind = "W2"
                    if kind == "DOOR":
                        t0, t1 = tc - 0.55 / ed.L, tc + 0.55 / ed.L
                        o = (t0, t1, zf, zf + 2.1, "DOOR")
                    else:
                        o = win(kind, tc, ed, zf, ops)
                    if o and g.prof_min(prof, o[0], o[1]) >= o[3] + 0.3 and not blocked(ed, o) and \
                            all(o[0] > q[1] + 0.05 or o[1] < q[0] - 0.05 or o[2] > q[3] + 0.2 or o[3] < q[2] - 0.2
                                for q in ops):
                        ops.append(o)
            for zf in attic:                                           # roof storeys: windows in the gables
                w, h, sill, _, _ = WINDOWS["W2"]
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
                    if o and g.prof_min(prof, o[0], o[1]) >= o[3] + 0.3 and not blocked(ed, o):
                        ops.append(o)
            if pitched:                                                # a small window in the gable peak
                zp = (attic[-1] + 2.65) if attic else (floors[-1] + fh)
                tpk = max(prof, key=lambda p: p[1])[0]
                o = win("P", tpk, ed, zp + 0.2, ops)
                if o and g.prof_min(prof, o[0], o[1]) >= o[3] + 0.35 and not blocked(ed, o) and \
                        all(o[2] > q[3] + 0.5 or o[0] > q[1] or o[1] < q[0] for q in ops):
                    ops.append(o)
        geo = [(o[0], o[1], o[2], o[3]) for o in ops]
        shop_spans += [(i, (o[0], o[1])) for o in ops if o[4] == "SHOP"]
        g.build_wall(B, ed, zg, prof, geo, wall_m)
        for o in ops:
            kind = o[4]
            if kind == "DOOR":
                door_m = B.mat("frontdoor", cols["door"], 0.5)
                g.build_opening(B, ed, o[:4], 0.20, zg, wall_m, door_m)
                stairs_and_canopy(B, ed, o, zg, B.mat("plinth", CONCRETE, 0.8), zinc, B.mat("lamp", ANTHRACITE, 0.5, textured=False))
                rep["doors"] += 1
                continue
            w, h, sill, ncas, shut = WINDOWS[kind]
            pm = B.mat(f"win_{kind}", cols["frame"], 0.3)
            if kind == "SHOP":
                rep["shop_windows"] = rep.get("shop_windows", 0) + 1
            dep = 0.14
            g.build_opening(B, ed, o[:4], dep, zg, wall_m, pm, sill_m if kind != "T2" else None)
            rep["windows"] += 1
            if kind == "T2" and o[2] > zg + Z0 + 0.5:                   # a balcony in front of an upper door
                balcony(B, ed, o, B.mat("plinth", CONCRETE, 0.8), B.mat("plaster", cols["balcony"], 0.5))
                rep["balconies"] = rep.get("balconies", 0) + 1
            if shut:                                                   # roller shutter, some partly down
                r = rnd.random()
                frac = 0.0 if r < 0.45 else (rnd.uniform(0.12, 0.4) if r < 0.9 else rnd.uniform(0.6, 1.0))
                if frac > 0:
                    zz = o[3] - frac * (o[3] - o[2])
                    d = -ed.nout * (dep - 0.04)
                    B.face([ed.P(o[0], zz) + d, ed.P(o[1], zz) + d, ed.P(o[1], o[3]) + d, ed.P(o[0], o[3]) + d],
                           shutter_m, want=ed.nout)
    ground_open = {i: [] for i in range(n)}
    for i, sp in shop_spans:
        ground_open[i].append(sp)
    g.build_plinth(B, Q, edges, shared, ground_open, zg, plinth_m, h=Z0, out=0.025)

    # ---- roof
    if pitched:
        tiles = B.mat("tiles", cols["roof"], 0.7)
        fascia = B.mat("plaster", (0.92, 0.92, 0.90), 0.6)
        eaves = g.build_slab_roof(B, roof, Q, shared, 0.45, 0.30, 0.24, lambda s: tiles if s >= 8 else
                                  B.mat("bitumen", g.BITUMEN, 0.8), fascia, fascia,
                                  ridge_mat=B.mat("ridge", tuple(np.asarray(cols["roof"]) * 0.85), 0.7, textured=False),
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
        if attic:                                                      # roof windows for the roof storey
            frame_m = B.mat("rooflight_side", ANTHRACITE, 0.5, textured=False)
            glass_m = B.mat("rooflight", ANTHRACITE, 0.2)
            for P, nn, d in roof.p:
                if nn[2] > math.cos(math.radians(22)):
                    continue
                S, T, tl, ivs = roof_line(P, nn, d, attic[0] + 1.45)
                if not ivs:
                    continue
                s0, s1 = max(ivs, key=lambda iv: iv[1] - iv[0])
                L = s1 - s0
                if L < 3:
                    continue
                k_ = 1 if L < 8 else 2
                for j in range(k_):
                    sc = (s0 + s1) / 2 if k_ == 1 else s0 + L * (j + 1) / (k_ + 1)
                    c = S * sc + T * tl + nn * d
                    roof_window(B, c, S, T, nn, frame_m, glass_m)
                    rep["roof_windows"] += 1
        if main and rnd.random() < chimney_p:
            chimney(B, roof, front, B.mat("brick", CLINKER, 0.85),
                    B.mat("cap", (0.40, 0.41, 0.42), 0.6, 0.2, textured=False),
                    B.mat("flue", (0.15, 0.15, 0.16), 0.5, textured=False))
            rep["chimney"] = 1
    else:
        zt = [roof.z(*q) or zg + eaves_z for q in g.offset_ring(Q, [-0.05] * n)]
        g.build_flat_roof(B, Q, zt, shared, B.mat("gravel", g.GRAVEL, 0.95),
                          B.mat("cap", (0.55, 0.57, 0.58), 0.4, 0.6, textured=False))
    return B, rep


def stairs_and_canopy(B, ed, o, zg, step_m, canopy_m, lamp_m):
    """3 steps up to the door, a metal canopy over it, a lamp beside it"""
    t0, t1, z0, z1, _ = o
    c = ed.P((t0 + t1) / 2, 0.0)
    wid = (t1 - t0) * ed.L + 0.8
    rise = (z0 - zg) / 3
    for k in range(3):                                                 # stacked; the top step is the landing
        depth = 1.0 + 0.3 * (2 - k)
        lo, hi = (zg - 0.1 if k == 0 else zg + rise * k), zg + rise * (k + 1)
        B.box(c + ed.nout * depth / 2 + Z * (lo + hi) / 2, ed.u * wid / 2, ed.nout * depth / 2, Z * (hi - lo) / 2,
              step_m, skip=((1, -1), (2, -1)))
    B.box(c + ed.nout * 0.55 + Z * (z1 + 0.30), ed.u * (wid / 2 + 0.1), ed.nout * 0.55, Z * 0.04, canopy_m,
          skip=((1, -1),))
    lp = ed.P(t1, 0.0) + ed.u * 0.35 + ed.nout * 0.06 + Z * (z0 + 1.85)
    B.box(lp, ed.u * 0.07, ed.nout * 0.06, Z * 0.11, lamp_m, skip=((1, -1),))


def balcony(B, ed, o, slab_m, panel_m, width=3.2, depth=1.4):
    """a concrete balcony slab with closed parapet panels (front and sides)"""
    t0, t1, z0, _, _ = o
    c = ed.P((t0 + t1) / 2, 0.0)
    w2 = min(width, (t1 - t0) * ed.L + 1.4) / 2
    B.box(c + ed.nout * depth / 2 + Z * (z0 - 0.09), ed.u * w2, ed.nout * depth / 2, Z * 0.09, slab_m, skip=((1, -1),))
    th = 0.03
    B.box(c + ed.nout * (depth - th) + Z * (z0 + 0.5), ed.u * w2, ed.nout * th, Z * 0.5, panel_m)
    for sg in (-1, 1):
        B.box(c + ed.u * sg * (w2 - th) + ed.nout * (depth / 2) + Z * (z0 + 0.5), ed.u * th, ed.nout * (depth / 2 - th),
              Z * 0.5, panel_m, skip=((1, -1),))
    B.box(c + ed.nout * (depth - th) + Z * (z0 + 1.02), ed.u * (w2 + 0.01), ed.nout * 0.04, Z * 0.02, slab_m)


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


def chimney(B, roof, front, brick_m, cap_m, flue_m):
    """a chimney beside the ridge, on the slope away from the street"""
    best = None
    for P, n, _ in roof.p:
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            if abs(a[2] - b[2]) < 0.1 and np.linalg.norm(b - a) > 2 and (best is None or a[2] > best[0]):
                best = (float(a[2]), a, b, n)
    if best is None:
        return
    ztop, a, b, n = best
    u = g.unit(np.array([*(b - a)[:2], 0.0]))
    side = np.array([-u[1], u[0], 0.0])
    if front is not None and side[:2] @ front > 0:
        side = -side
    p = a + (b - a) * 0.3 + side * 0.75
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
    if not np.allclose(P[0], P[-1]):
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
        out[f["osm"]] = max(set(vals), key=vals.count)
    return out


def colour_plan(buildings, styles, seed=0):
    """osm -> colours. A row (group) shares roof, window frames and mostly its wall colour (30 % of rows:
    every house its own pastel); doors: same in half the rows"""
    groups = {}
    for f in buildings:
        groups.setdefault(f.get("group") or f["osm"], []).append(f)
    out = {}
    for gk, mem in groups.items():
        st = styles.get(mem[0]["osm"], "de")
        rng = np.random.default_rng(g.stable(gk, seed, "colours") % (2 ** 32))
        roof = pick(ROOFS.get(st, ROOFS["de"]), rng)
        walls = WALLS.get(st, WALLS["de"])
        base = pick(walls, rng)
        dark = rng.random() < (0.45 if st == "modern" else 0.12)
        frame = FRAME_DARK if dark else FRAME
        mixed = len(mem) > 2 and not g.is_brick(base) and rng.random() < 0.3
        same_door = rng.random() < 0.5
        door0 = pick(DOORS, rng)
        balc = ANTHRACITE if rng.random() < 0.6 else (0.90, 0.90, 0.88)
        pastels = [w for w in walls if not g.is_brick(w[0])]
        for f in mem:
            r2 = np.random.default_rng(g.stable(f["osm"], seed, "colours") % (2 ** 32))
            out[f["osm"]] = {"wall": pick(pastels, r2) if mixed else base, "roof": roof, "plinth": PLINTH,
                             "frame": frame, "door": door0 if same_door else pick(DOORS, r2),
                             "shutter": (0.30, 0.31, 0.33) if dark else SHUTTER, "balcony": balc, "style": st}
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


def build_area(items, every, lod2s, origin, into, seed=0, cache=None, cen=None, log=print, colours=None):
    """every census building in items as a procedural house, one object each, into the collection
    items: census buildings to build; every: all census buildings (neighbours, garages); lod2s: LoD2 buildings of
    the tiles; origin: scene (E0, N0, H0); colours: {key: sRGB} given by hand (wins over the plan)
    -> ({osm: {"object", "colours", "report"}}, area report)"""
    E0, N0, H0 = origin
    parts_of, rest = assign_parts(every, lod2s)
    cov = Cover()
    for f in every:
        for k, p in enumerate(parts_of.get(f["osm"], [])):
            cov.add((f["osm"], k), [[(x - E0, y - N0, z - H0) for x, y, z in q] for q in p["roofs"]])
    for k, p in enumerate(rest):                                       # LoD2 buildings OSM does not have
        cov.add(("lod2", k), [[(x - E0, y - N0, z - H0) for x, y, z in q] for q in p["roofs"]])
    by = {f["osm"]: f for f in every}
    styles = area_styles(items, cen, cache) if cen is not None and cache is not None else {}
    cols_of = colour_plan(items, styles, seed)
    for c in cols_of.values():
        c.update(colours or {})
    ring_bb = {}
    for f in every:
        if f["type"] == "G":
            continue
        for k, p in enumerate(parts_of.get(f["osm"], [])):
            R = np.asarray(p["ring"], float)
            ring_bb.setdefault(f["osm"], []).append((R.min(0), R.max(0), p["ring"]))
    res, tot = {}, {"buildings": 0, "parts": 0, "synth": 0, "failed_parts": 0, "failed": 0, "windows": 0,
                    "doors": 0, "roof_windows": 0, "balconies": 0, "hidden_walls": 0, "chimneys": 0,
                    "triangles": 0, "shops": 0}
    for f in items:
        osm = f["osm"]
        parts = parts_of.get(osm, [])
        if not parts:
            zg = f.get("z_ground") if f.get("z_ground") is not None else H0
            parts = [synth_part(f, zg)]
            tot["synth"] += 1
        areas = [ring_area(p["ring"]) for p in parts]
        main_k = int(np.argmax(areas))
        bx, by_, bh = f["cx"], f["cy"], parts[main_k]["zg"]
        borigin = (bx, by_, bh)
        O = np.asarray(f["outer"][0], float)
        lo, hi = O.min(0) - 1.0, O.max(0) + 1.0
        nb = [r for n, lst in ring_bb.items() if n != osm for rlo, rhi, r in lst
              if not ((rhi < lo).any() or (rlo > hi).any())]
        nb += [by[n]["outer"][0] for n in f.get("nbrs", []) if n in by and by[n]["type"] != "G"]
        cols = cols_of[osm]
        shop = has_shop(f)
        t = f["type"]
        chim = 0.0 if t in ("U", "B2") else (0.35 if t[0] == "A" else (0.3 if t[0] == "B" else 0.6))
        B = g.Builder()
        rep_b = {"parts": 0}
        for k, p in enumerate(parts):
            others = [q["ring"] for j, q in enumerate(parts) if j != k]

            def cover(x, y, _skip=frozenset({(osm, k)})):
                z = cov.z(x + bx - E0, y + by_ - N0, skip=_skip)
                return None if z is None else z + H0 - bh
            try:
                _, rep = build_house(f, p, nb + others, borigin, cols, seed, B=B, main=(k == main_k), cover=cover,
                                     shop=shop and k == main_k, chimney_p=chim, ring=p["ring"])
            except Exception as ex:                                      # noqa: BLE001  (one odd part: skip it)
                tot["failed_parts"] += 1
                log(f"  house {osm} part {k}: {ex}")
                continue
            rep_b["parts"] += 1
            for key in ("windows", "doors", "roof_windows", "balconies", "hidden_walls", "chimney", "shop_windows"):
                rep_b[key] = rep_b.get(key, 0) + rep.get(key, 0)
            if k == main_k:
                rep_b.update(levels=rep["levels"], roof_levels=rep["roof_levels"])
        if not rep_b["parts"]:
            B.bm.free()
            tot["failed"] += 1
            continue
        me = bpy.data.meshes.new(f"house {osm}")
        B.bm.to_mesh(me)
        B.bm.free()
        for m in B.mats:
            me.materials.append(m)
        ob = bpy.data.objects.new(f"{osm.replace('/', '_')} procedural", me)
        ob.location = (bx - E0, by_ - N0, bh - H0)
        ob["osm"], ob["type"], ob["kind"] = osm, t, "procedural"
        into.objects.link(ob)
        rep_b["triangles"] = sum(len(pl.vertices) - 2 for pl in me.polygons)
        rep_b["shop"] = shop
        res[osm] = {"object": ob, "colours": cols, "report": rep_b, "origin": [bx, by_, bh],
                    "lod2": [p["id"] for p in parts]}
        tot["buildings"] += 1
        tot["parts"] += rep_b["parts"]
        tot["shops"] += int(shop)
        tot["chimneys"] += rep_b.get("chimney", 0)
        for key in ("windows", "doors", "roof_windows", "balconies", "hidden_walls", "triangles"):
            tot[key] += rep_b.get(key, 0)
    tot["lod2_without_osm"] = len(rest)
    return res, tot


# ----------------------------------------------------------------------------- command line

def hexcol(s):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) / 255 for i in (0, 2, 4))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        sys.exit("blender -b -P house.py -- <area> <way/id> [--wall hex] [--roof hex] [--door hex] [--seed N] [--out dir]")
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
    res, tot = build_area([f], every, lod2s, (x, y, 0.0), bpy.context.scene.collection, seed,
                          cache=HERE / "areas" / "_zensus", cen=cen, colours=given)
    if osm not in res:
        sys.exit(f"{osm}: could not be built (see above)")
    r = res[osm]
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
            "lod2": r["lod2"], "colours": {k: (list(v) if not isinstance(v, str) else v) for k, v in r["colours"].items()},
            "report": r["report"]}
    (out_dir / f"{name}_procedural.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{osm}: {glb}")
    print(f"  {r['report']}")


if __name__ == "__main__":
    main()
