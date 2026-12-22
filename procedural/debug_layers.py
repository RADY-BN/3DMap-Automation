r"""
debug_layers.py - two extra layers in an area scene, to see at once where a wrong building comes from (2026-12-21).
place_area.py puts them next to the final buildings, all in the same place:

    1 final        what place_area builds (house.py procedural / library / TRELLIS models, garages)
    2 LoD2 only    the NRW LoD2 buildings exactly as LoD2 has them: walls from the ground ring up to the roof, the
                   roof faces. No NRW-mesh correction, no OSM building:part. Colour = how LoD2 got the roof height:
                       blue-grey  measured (laser scan, photogrammetry, survey: 1000 / 4000 / 5000 / 7000)
                       orange     entered by hand (6000)
                       yellow     a standard value (3000)
                       purple     from the storeys (2000)
                       grey       not known
    3 OSM only     every OSM building and building:part from its tags alone (no LoD2, no mesh):
                   height / min_height, else building:levels x 3 m (building:min_level), roof:shape, roof:height /
                   roof:levels, roof:direction / roof:orientation. Colour = what OSM gives:
                       green      a height
                       teal       storeys only (building:levels)
                       red        neither: 2 storeys guessed
                       cyan       a building:part (drawn as well as its outline, which is darker)
                   Roofs: flat, skillion, gabled, hipped / half-hipped, pyramidal (dome, onion, cone -> pyramidal;
                   gambrel, mansard, round, saltbox -> gabled) over the outline's smallest rectangle.

Layers 2 and 3 start hidden: switch them with the eye icons in the Outliner. Every object is named after its OSM
building (search "211119624" in the Outliner to see all three versions of it) and carries what it was made from as
custom properties (Object properties > Custom Properties): osm, tags, LoD2 id, height source, heights. The final
buildings carry the house.py notes ("heights": e.g. "base kept at 17 m ...").
Plain materials and the "tint" colour attribute: the colours show in Solid view (Attribute) and Material preview.
"""
import json
import math
from pathlib import Path

import bmesh
import bpy
import numpy as np

import garages as g

STOREY = 3.0                       # m a storey when OSM gives storeys but no height
GUESS_LEVELS = 2                   # storeys when OSM gives neither
LOD2_COLOURS = {"measured": (0.55, 0.62, 0.72), "hand": (0.95, 0.55, 0.15), "standard": (0.95, 0.85, 0.20),
                "storeys": (0.62, 0.40, 0.80), "unknown": (0.60, 0.60, 0.60)}
OSM_COLOURS = {"height": (0.30, 0.75, 0.30), "levels": (0.20, 0.65, 0.65), "guessed": (0.90, 0.25, 0.20),
               "part": (0.25, 0.85, 0.95)}
MEASURED = {"1000", "4000", "5000", "7000"}


def lod2_kind(codes):
    codes = set(codes or [])
    if codes & MEASURED:
        return "measured"
    if "6000" in codes:
        return "hand"
    if "3000" in codes:
        return "standard"
    if "2000" in codes:
        return "storeys"
    return "unknown"


def _shade(c, k):
    return tuple(min(1.0, max(0.0, v * k)) for v in c)


def _material(key, colour):
    name = f"debug_{key}"
    m = bpy.data.materials.get(name)
    if m is None:
        m = g.plain(name, colour)
    return m


class Mesh:
    """faces with a colour each -> one object (plain material per colour + the tint attribute for Solid view)"""
    def __init__(self):
        self.bm = bmesh.new()
        self.keys, self.cols, self.face_key = [], [], []

    def face(self, pts, key, colour):
        P = [tuple(map(float, p)) for p in pts]
        keep = [P[0]] + [P[i] for i in range(1, len(P)) if math.dist(P[i], P[i - 1]) > 1e-4]
        if len(keep) > 2 and math.dist(keep[0], keep[-1]) < 1e-4:
            keep.pop()
        if len(keep) < 3:
            return
        if key not in self.keys:
            self.keys.append(key)
            self.cols.append(colour)
        try:
            f = self.bm.faces.new([self.bm.verts.new(p) for p in keep])
        except ValueError:
            return
        f.material_index = self.keys.index(key)

    def finish(self, name, into, props):
        me = bpy.data.meshes.new(name)
        self.bm.normal_update()
        self.bm.to_mesh(me)
        self.bm.free()
        for k, c in zip(self.keys, self.cols):
            me.materials.append(_material(k, c))
        n = len(me.polygons)
        if n:
            mi = np.empty(n, np.int32)
            me.polygons.foreach_get("material_index", mi)
            lt = np.empty(n, np.int32)
            me.polygons.foreach_get("loop_total", lt)
            ls = np.empty(n, np.int32)
            me.polygons.foreach_get("loop_start", ls)
            cols = np.ones((len(self.cols), 4), np.float32)
            cols[:, :3] = np.asarray([g.lin(c) for c in self.cols], np.float32)
            order = np.argsort(ls)
            per_loop = np.repeat(cols[mi[order]], lt[order], axis=0)
            attr = me.color_attributes.new(g.TINT, 'BYTE_COLOR', 'CORNER')
            attr.data.foreach_set("color", per_loop.ravel())
            me.color_attributes.active_color = attr
            me.color_attributes.render_color_index = me.color_attributes.active_color_index
        ob = bpy.data.objects.new(name, me)
        for k, v in props.items():
            if v is None:
                continue
            ob[k] = v if isinstance(v, (int, float, str)) else json.dumps(v, ensure_ascii=False)
        into.objects.link(ob)
        return ob


def lod2_top(a, b, roof, flat_z, corners):
    """roof height along the wall a-b of a LoD2 building: LoD2's wall tops are its roof edges, so the profile only
    bends where a roof corner lies on the wall line -> [(t, z)] (much faster than sampling it)"""
    e = b - a
    L = float(np.hypot(*e))
    nin = np.array([-e[1], e[0]]) / L                                  # left of a->b = inside (ring is ccw)
    ts = {0.0, 1.0}
    if len(corners):
        d = corners - a
        t = (d @ e) / (L * L)
        off = np.abs(d @ nin)
        ts |= {float(x) for x in t[(off < 0.3) & (t > 0.02) & (t < 0.98)]}
    out = []
    for t in sorted(ts):
        zs = [roof.z(q[0], q[1]) for q in (a + e * t, a + e * t + nin * 0.05)]
        zs = [z for z in zs if z is not None]
        out.append((t, min(zs) if zs else flat_z))
    return out


def walls(M, ring, z0, roof, flat_z, key, colour, step=0.5, hole=False, corners=None):
    """the walls of a ground ring (scene frame) from z0 up to the roof (roof.z), flat_z where it has none;
    hole: a courtyard ring (its walls face into it); corners: the roof's corners (2D) -> LoD2 profile (lod2_top)"""
    Q = g.clean_ring([tuple(q[:2]) for q in ring])
    if len(Q) < 3:
        return
    Q = g.ring_ccw(Q)
    if hole:
        Q = Q[::-1]                                                    # (the building on the left of each edge)
    for i in range(len(Q)):
        a, b = np.asarray(Q[i], float), np.asarray(Q[(i + 1) % len(Q)], float)
        L = float(np.hypot(*(b - a)))
        if L < 0.05:
            continue
        prof = lod2_top(a, b, roof, flat_z, corners) if corners is not None else \
            g.wall_top(a, b, roof, flat_z, step=max(step, L / 60))
        pts = [(a[0], a[1], z0), (b[0], b[1], z0)]
        pts += [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, max(z, z0 + 0.05)) for t, z in reversed(prof)]
        M.face(pts, key, colour)


# ----------------------------------------------------------------------------- 2 LoD2 only

def lod2_layer(lod2s, lod2_src, every, box, origin, into, log=print):
    """every LoD2 building in the box (UTM lo, hi) as LoD2 has it -> number of objects"""
    E0, N0, H0 = origin
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    owner = {}
    for f in every:                                                    # (census: the LoD2 building of each OSM one)
        if f.get("lod2"):
            owner.setdefault(f["lod2"], []).append(f["osm"])
    n, kinds = 0, {}
    for b in lod2s:
        G = [np.asarray(r, float) for r in b["ground"]]
        if not G:
            continue
        blo = np.min([r.min(0) for r in G], 0)
        bhi = np.max([r.max(0) for r in G], 0)
        if (bhi < lo).any() or (blo > hi).any():
            continue
        codes = lod2_src.get(b["id"]) or []
        kind = lod2_kind(codes)
        kinds[kind] = kinds.get(kind, 0) + 1
        col = LOD2_COLOURS[kind]
        roofs = [[(x - E0, y - N0, z - H0) for x, y, z in poly] for poly in b["roofs"]]
        roof = g.Roof(roofs)
        z0 = b["zg"] - H0
        top = roof.top() if roof else z0 + 3.0
        M = Mesh()
        corners = np.asarray([q[:2] for poly in roofs for q in poly], float).reshape(-1, 2)
        for r in b["ground"]:
            walls(M, [(x - E0, y - N0) for x, y in r], z0, roof, top, f"lod2_{kind}", col, corners=corners)
        for poly in roofs:
            P = np.asarray(poly, float)
            if len(P) >= 3 and np.allclose(P[0], P[-1], rtol=0, atol=1e-6):
                P = P[:-1]
            M.face(P, f"lod2_{kind}_roof", _shade(col, 0.75))
        osms = sorted(set(owner.get(b["id"], [])))
        name = (f"{osms[0].replace('/', '_')} lod2" if osms else f"lod2 {b['id']}") + f" ({kind})"
        roof_zs = [z for poly in b["roofs"] for _, _, z in poly]
        M.finish(name, into, {"lod2": b["id"], "osm": ", ".join(osms) or None, "height_source": kind,
                              "height_codes": ", ".join(codes) or None, "lod2_function": b.get("fn"),
                              "lod2_roof_type": b.get("roof_type"),
                              "top_m": round(max(roof_zs) - b["zg"], 2) if roof_zs else None,
                              "eaves_m": round(min(roof_zs) - b["zg"], 2) if roof_zs else None})
        n += 1
    log(f"  layer 2 LoD2 only: {n} LoD2 buildings - roof height measured {kinds.get('measured', 0)}, by hand "
        f"{kinds.get('hand', 0)}, standard {kinds.get('standard', 0)}, from storeys {kinds.get('storeys', 0)}, "
        f"not known {kinds.get('unknown', 0)}")
    return n


# ----------------------------------------------------------------------------- 3 OSM only

def num(v):
    try:
        return float(str(v).lower().replace("m", "").replace(",", ".").strip())
    except (TypeError, ValueError):
        return None


def osm_heights(t):
    """tags -> (z_min, z_eaves, z_top, roof shape, what OSM gave) above the ground"""
    h, mh = num(t.get("height")), num(t.get("min_height"))
    lv, mlv = num(t.get("building:levels")), num(t.get("building:min_level"))
    rh, rlv = num(t.get("roof:height")), num(t.get("roof:levels"))
    shape = (t.get("roof:shape") or "flat").lower()
    if shape in ("dome", "onion", "cone"):
        shape = "pyramidal"
    elif shape in ("gambrel", "mansard", "round", "saltbox", "half-hipped"):
        shape = "gabled" if shape != "half-hipped" else "hipped"
    elif shape not in ("flat", "skillion", "gabled", "hipped", "pyramidal"):
        shape = "flat"
    if rh is None:
        rh = rlv * STOREY if rlv else None
    z_min = mh if mh is not None else (mlv * STOREY if mlv else 0.0)
    if h is not None:
        what = "height"
        top = h
        eaves = h - rh if rh is not None and shape != "flat" else (h if shape == "flat" else None)
    elif lv is not None:
        what = "levels"
        eaves = lv * STOREY
        top = eaves + (rh or 0.0) if shape == "flat" or rh is not None else None
    else:
        what = "guessed"
        eaves = GUESS_LEVELS * STOREY
        top = eaves + (rh or 0.0) if shape == "flat" or rh is not None else None
    return z_min, eaves, top, shape, what


def _min_rect(P):
    """smallest rectangle round points: (centre, u (long axis), v, half long, half short)"""
    best = None
    for i in range(len(P)):
        e = P[(i + 1) % len(P)] - P[i]
        L = float(np.hypot(*e))
        if L < 1e-6:
            continue
        u = e / L
        v = np.array([-u[1], u[0]])
        a, b = P @ u, P @ v
        area = (a.max() - a.min()) * (b.max() - b.min())
        if best is None or area < best[0]:
            best = (area, u, v, a, b)
    _, u, v, a, b = best
    c = u * (a.max() + a.min()) / 2 + v * (b.max() + b.min()) / 2
    ha, hb = (a.max() - a.min()) / 2, (b.max() - b.min()) / 2
    if hb > ha:
        u, v, ha, hb = v, -u, hb, ha
    return c, u, v, ha, hb


def roof_planes(ring, eaves, top, shape, t):
    """roof planes [(nx, ny, c): z = nx x + ny y + c] over the outline's rectangle; the roof is their lower envelope"""
    P = np.asarray(ring, float)[:, :2]
    if len(P) > 1 and np.allclose(P[0], P[-1], rtol=0, atol=1e-6):
        P = P[:-1]
    c, u, v, ha, hb = _min_rect(P)
    if (t.get("roof:orientation") or "") == "across" and shape in ("gabled", "hipped"):
        u, v, ha, hb = v, -u, hb, ha
    if shape == "flat" or hb < 0.5:
        return [(0.0, 0.0, top if top is not None else eaves)]
    if top is None or top <= eaves + 0.2:                               # no roof height: 35 degrees, at most 9 m
        span = hb if shape != "skillion" else 2 * hb
        top = eaves + min(9.0, span * math.tan(math.radians(35)))
    rise = top - eaves

    def plane(d, half):                                                # z = eaves + rise * (half - d.(x - c)) / half
        k = rise / max(half, 1e-6)
        return (-k * d[0], -k * d[1], eaves + rise + k * float(d @ c))   # (top on the centre line)
    if shape == "skillion":
        dirn = num(t.get("roof:direction"))
        d = np.array([math.sin(math.radians(dirn)), math.cos(math.radians(dirn))]) if dirn is not None else v
        half = float(np.abs((P - c) @ d).max())
        k = rise / max(2 * half, 1e-6)                                  # high at the back, eaves where it faces
        return [(-k * d[0], -k * d[1], eaves + rise / 2 + k * float(d @ c))]
    pl = [plane(v, hb), plane(-v, hb)]                                 # gabled: the two long sides
    if shape == "hipped":                                              # the ends at the same pitch: a ridge
        k = rise / max(hb, 1e-6)
        pl += [(-k * d[0], -k * d[1], eaves + k * ha + k * float(d @ c)) for d in (u, -u)]
    elif shape == "pyramidal":                                         # the ends up to the same apex
        pl += [plane(u, ha), plane(-u, ha)]
    return pl


class Envelope:
    """the roof as the lower envelope of planes, never below the eaves"""
    def __init__(self, planes, eaves):
        self.pl, self.eaves = planes, eaves

    def __bool__(self):
        return True

    def z(self, x, y):
        return max(self.eaves, min(a * x + b * y + c for a, b, c in self.pl)) if len(self.pl) > 1 else \
            self.pl[0][0] * x + self.pl[0][1] * y + self.pl[0][2]


def _clip(poly, a, b, c):
    """the part of a polygon where a x + b y + c <= 0 (Sutherland-Hodgman, one half-plane)"""
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        fp, fq = a * p[0] + b * p[1] + c, a * q[0] + b * q[1] + c
        if fp <= 0:
            out.append(p)
        if (fp < 0 < fq) or (fq < 0 < fp):
            s = fp / (fp - fq)
            out.append((p[0] + (q[0] - p[0]) * s, p[1] + (q[1] - p[1]) * s))
    return out


def roof_faces(M, outer, inners, planes, eaves, key, colour):
    """roof face k = the outline where plane k is the lowest (holes: courtyards), at its plane's height"""
    from mathutils.geometry import delaunay_2d_cdt
    K = len(planes)
    flat_eaves = K > 1
    for k, (a, b, c) in enumerate(planes):
        def cut(poly):
            for j, (a2, b2, c2) in enumerate(planes):
                if j != k and len(poly) >= 3:
                    poly = _clip(poly, a - a2, b - b2, c - c2)
            return poly
        regions = [cut(list(outer))] + [cut(list(r)) for r in inners]
        regions = [r for r in regions if len(r) >= 3]
        if not regions or len(regions[0]) < 3:
            continue
        vs, fs = [], []
        for r in regions:
            fs.append(list(range(len(vs), len(vs) + len(r))))
            vs += [tuple(map(float, p)) for p in r]
        try:
            V, _, F, *_ = delaunay_2d_cdt(vs, [], fs, 3, 1e-5)
        except Exception:                                              # noqa: BLE001
            V, F = vs, fs[:1]
        for f in F:
            pts = []
            for i in f:
                x, y = V[i][0], V[i][1]
                z = a * x + b * y + c
                pts.append((x, y, max(z, eaves) if flat_eaves else z))
            M.face(pts, key, colour)


def osm_parts_all(cen, adir):
    """every OSM building:part way (any tags) -> [{"id", "ring" (UTM), "tags"}]"""
    path = Path(adir) / "osm.json"
    if not path.exists():
        return []
    osm = json.loads(path.read_text(encoding="utf-8"))
    nodes = {e["id"]: e for e in osm.get("elements", []) if e["type"] == "node"}
    import mapgen_area
    out = []
    for el in osm.get("elements", []):
        t = el.get("tags") or {}
        if el["type"] != "way" or not t.get("building:part") or t.get("building:part") == "no":
            continue
        pts = [nodes[i] for i in el.get("nodes", []) if i in nodes]
        if len(pts) < 4:
            continue
        out.append({"id": f"way/{el['id']}", "ring": [mapgen_area.to_utm32(p["lat"], p["lon"]) for p in pts], "tags": t})
    return out


def osm_layer(cen, adir, box, origin, into, terrain=None, log=print):
    """every census building and OSM building:part from its OSM tags alone -> number of objects"""
    E0, N0, H0 = origin
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    zs = [f["z_ground"] for f in cen["buildings"] if f.get("z_ground") is not None]
    zdef = float(np.median(zs)) if zs else H0

    def ground(ring, f=None):
        if f is not None and f.get("z_ground") is not None:
            return f["z_ground"]
        P = np.asarray(ring, float)[:, :2]
        if terrain is not None and terrain.covers(*P.mean(0)):
            return float(np.min(terrain.z(P[:, 0], P[:, 1])))
        return zdef

    items = [(f["osm"], f["outer"][0], f.get("inner") or [], f.get("tags") or {}, ground(f["outer"][0], f), False)
             for f in cen["buildings"]]
    hosts = set()                                                      # outlines with building:parts in them
    for p in osm_parts_all(cen, adir):
        R = np.asarray(p["ring"], float)
        if (R.max(0) < lo).any() or (R.min(0) > hi).any():
            continue
        host = None                                                    # the outline it stands in (its ground)
        cxy = R[:-1].mean(0)
        for f in cen["buildings"]:
            O = np.asarray(f["outer"][0], float)
            if (O.min(0) <= cxy).all() and (O.max(0) >= cxy).all() and g.inside(cxy[0], cxy[1], O):
                host = f
                hosts.add(f["osm"])
                break
        items.append((p["id"], p["ring"], [], p["tags"], ground(p["ring"], host), True))
    n, what_n = 0, {}
    for oid, outer, inners, t, zg, is_part in items:
        try:
            z_min, eaves, top, shape, what = osm_heights(t)
            what_n[what] = what_n.get(what, 0) + 1
            key = "part" if is_part else what
            col = OSM_COLOURS[key] if is_part else OSM_COLOURS[what]
            if not is_part and oid in hosts:
                col = _shade(col, 0.6)                                 # an outline with parts: darker
            O = [(x - E0, y - N0) for x, y in [tuple(q[:2]) for q in outer]]
            I = [[(x - E0, y - N0) for x, y in [tuple(q[:2]) for q in r]] for r in inners]
            if len(O) > 1 and math.dist(O[0], O[-1]) < 1e-6:
                O = O[:-1]
            I = [r[:-1] if len(r) > 1 and math.dist(r[0], r[-1]) < 1e-6 else r for r in I]
            if len(O) < 3:
                continue
            z0 = zg - H0
            planes = roof_planes(O, z0 + eaves, None if top is None else z0 + top, shape, t)
            env = Envelope(planes, z0 + eaves)
            M = Mesh()
            zb = z0 + z_min
            walls(M, O, zb, env, z0 + eaves, f"osm_{key}", col)
            for r in I:
                walls(M, r, zb, env, z0 + eaves, f"osm_{key}", col, hole=True)
            if z_min > 0.05:                                           # a part standing on something: its floor
                M.face([(x, y, zb) for x, y in g.ring_ccw(O)[::-1]], f"osm_{key}", col)
            roof_faces(M, g.ring_ccw(O), [g.ring_ccw(r)[::-1] for r in I if len(r) >= 3], planes, z0 + eaves,
                       f"osm_{key}_roof", _shade(col, 0.75))
            hz = max(env.z(x, y) for x, y in O) - z0
            name = f"{oid.replace('/', '_')} osm" + (" part" if is_part else "") + f" ({what})"
            M.finish(name, into, {"osm": oid, "osm_gave": what, "roof_shape_used": shape,
                                  "tags": {k: v for k, v in t.items() if k.startswith(("building", "height", "min_height",
                                                                                       "roof", "name", "addr:h"))},
                                  "eaves_m": round(eaves, 2), "top_m": round(hz, 2), "min_m": round(z_min, 2)})
            n += 1
        except Exception as ex:                                        # noqa: BLE001
            log(f"  osm layer {oid}: {ex}")
    log(f"  layer 3 OSM only: {n} objects - OSM gives a height {what_n.get('height', 0)}, storeys only "
        f"{what_n.get('levels', 0)}, nothing (2 storeys guessed) {what_n.get('guessed', 0)}")
    return n


# ----------------------------------------------------------------------------- the scene

def hide_layer(coll):
    """switch a collection off with the Outliner's eye icon (every view layer), not the global disable"""
    def find(lc):
        if lc.collection == coll:
            return lc
        for ch in lc.children:
            r = find(ch)
            if r is not None:
                return r
        return None
    for vl in bpy.context.scene.view_layers:
        lc = find(vl.layer_collection)
        if lc is not None:
            lc.hide_viewport = True
    coll.hide_render = True


def build(cen, adir, lod2s, lod2_src, origin, c_lod2, c_osm, terrain=None, log=print):
    """layers 2 and 3 into their collections (hidden; switch them on with the eye icons)"""
    import time
    t0 = time.time()
    ring = np.asarray(cen["utm"], float)
    box = (ring.min(0) - 10.0, ring.max(0) + 10.0)
    n2 = lod2_layer(lod2s, lod2_src, cen["buildings"], box, origin, c_lod2, log)
    n3 = osm_layer(cen, adir, box, origin, c_osm, terrain, log)
    hide_layer(c_lod2)
    hide_layer(c_osm)
    log(f"  debug layers: {n2} LoD2 + {n3} OSM objects in {time.time() - t0:.0f} s (hidden: eye icons in the Outliner)")
    return n2, n3
