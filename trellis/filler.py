r"""
filler.py - a plain low block for an outline that gets no model of its own (stands.py: "too low and small"), so a
row of houses has no hole where its garage stands. Run by mapgen_auto.py (prepare) or by hand, in Blender:

    blender -b --factory-startup -P trellis\filler.py -- <building folder | way/<id>> [--height 2.4] [--door auto|yes|no]

What it makes (~20-40 triangles, no Qwen, no TRELLIS):
    the OSM outline as a block from 0.3 m below the lowest ground up to the roof the NRW 3D mesh shows inside the
    outline (median of the flat, up-facing parts at least 0.6 m in from the walls; the nDOM height if the mesh has
    none), with a flat roof. No wall where it stands against a neighbour (the neighbour's own wall closes it).
    Colours from the mesh's texture: roof = median of its roof; door = median of its open walls; the wall around
    the door = that colour lifted to at least 0.5 brightness (a garage's open side is mostly door, and a street
    side is often the scan's shaded side).
    A garage / carport (OSM building=garage, garages, carport; --door yes): a door on the open side that faces a
    named street (else the nearest street), 2.2 m high, up to 2.6 m wide.
Writes <name>.glb and <name>_lowpoly.glb (the same block; older models are kept as work\<file>.old) and
work\filler.json. Frame as every model here: X east, Y up, -Z north, origin = middle of the OSM outline, Y 0 = the
lowest ground at its walls (place_buildings.py places it like the others).
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

import bpy
import bmesh
import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the Automation folder (this script is in trellis)
sys.path[:0] = [p for p in (os.path.normpath(os.path.join(HERE, d)) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]
import stands                                                         # noqa: E402  (next to this script)

BELOW = 0.3                     # m: walls start this far below the lowest ground (slopes)
ROOF_IN = 0.6                   # m: roof measured this far in from the walls (a neighbour's eaves reach over)
DOOR_H, DOOR_W, DOOR_SIDE = 2.2, 2.6, 0.3
GARAGES = {"garage", "garages", "carport"}
DRIVABLE = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
            "living_street", "service", "motorway_link", "trunk_link", "primary_link", "secondary_link",
            "tertiary_link"}
WALL_DEFAULT, ROOF_DEFAULT = (0.62, 0.60, 0.56), (0.30, 0.30, 0.31)
WALL_MIN = 0.50                 # sRGB brightness the walls are lifted to at least (the door keeps the scan's)


def log(*a):
    print(*a, flush=True)


def read_json(p, default=None):
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def seg_dist(p, a, b):
    a, b, p = np.asarray(a, float), np.asarray(b, float), np.asarray(p, float)
    e = b - a
    t = min(1.0, max(0.0, float((p - a) @ e) / max(float(e @ e), 1e-12)))
    return float(np.hypot(*(p - a - t * e)))


def inside(p, ring):
    x, y = p
    ins = False
    for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            ins = not ins
    return ins


def on_shared(a, b, shared):
    """is the outline edge a-b a wall shared with a neighbour (building.json shared_walls)?"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    e = b - a
    L = float(np.hypot(*e))
    for w in shared:
        wa, wb = np.asarray(w["a"], float), np.asarray(w["b"], float)
        we = wb - wa
        wl = float(np.hypot(*we))
        if wl < 1e-6 or abs(float(e @ we)) / (L * wl) < 0.9:
            continue
        if seg_dist((a + b) / 2, wa, wb) < 0.5:
            return True
    return False


def srgb_to_lin(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ----------------------------------------------------------------------------- what the scan shows

def scan_faces(guide):
    """faces of the NRW cut-out: centre (x east, y north, z up), normal, area, colour of its texture (sRGB 0-1)"""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=guide)
    objs = [o for o in bpy.data.objects if o not in before]
    out = []
    pix_cache = {}
    for o in objs:
        if o.type != 'MESH':
            continue
        me, M = o.data, o.matrix_world
        uv = me.uv_layers.active.data if me.uv_layers.active else None
        imgs = []
        for slot in o.material_slots:
            img = None
            mat = slot.material
            if mat and mat.node_tree:
                img = next((n.image for n in mat.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image), None)
            imgs.append(img)
        for p in me.polygons:
            c = M @ p.center
            n = (M.to_3x3() @ p.normal).normalized()
            col = None
            img = imgs[p.material_index] if p.material_index < len(imgs) else None
            if uv is not None and img is not None and img.size[0] > 0:
                key = img.name
                if key not in pix_cache:
                    a = np.empty(img.size[0] * img.size[1] * 4, np.float32)
                    img.pixels.foreach_get(a)
                    pix_cache[key] = (a.reshape(img.size[1], img.size[0], 4), img.size)
                px, (w, h) = pix_cache[key]
                u = sum(uv[i].uv[0] for i in p.loop_indices) / p.loop_total
                v = sum(uv[i].uv[1] for i in p.loop_indices) / p.loop_total
                col = px[int(np.clip(v % 1.0, 0, 0.9999) * h), int(np.clip(u % 1.0, 0, 0.9999) * w), :3]
            out.append((np.array(c[:]), np.array(n[:]), p.area, col))
    for o in objs:
        bpy.data.objects.remove(o, do_unlink=True)
    return out


def weighted_median(vals, w):
    o = np.argsort(vals)
    cw = np.cumsum(np.asarray(w, float)[o])
    return float(np.asarray(vals)[o][np.searchsorted(cw, cw[-1] / 2)])


# ----------------------------------------------------------------------------- the block

def door_edge(ring, open_edges, info, osm, E0, N0):
    """index of the open edge that faces a named street (else any street) most closely, or None"""
    roads = []
    for e in osm.get("elements", []):
        t = e.get("tags", {})
        if e["type"] == "way" and t.get("highway") in DRIVABLE and e.get("geometry"):
            pts = [np.array(stands.to_utm32(q["lat"], q["lon"])) - (E0, N0) for q in e["geometry"] if q]
            roads.append((bool(t.get("name")), pts))
    best = None
    for i in open_edges:
        a, b = np.asarray(ring[i], float), np.asarray(ring[(i + 1) % len(ring)], float)
        e = b - a
        L = float(np.hypot(*e))
        n = np.array([e[1], -e[0]]) / L                                    # outward (ring is counter-clockwise)
        q = (a + b) / 2 + n * 1.0
        for named, pts in roads:
            for p0, p1 in zip(pts[:-1], pts[1:]):
                for t in np.linspace(0, 1, max(2, int(np.hypot(*(p1 - p0))) + 1)):
                    p = p0 + (p1 - p0) * t
                    v = p - q
                    d = float(np.hypot(*v))
                    if d < 1e-6 or float(n @ v) / d < 0.5:                 # the street must lie in front of it
                        continue
                    score = d - (15.0 if named else 0.0)                   # a named street wins over a driveway
                    if best is None or score < best[0]:
                        best = (score, i, d)
    return (best[1], best[2]) if best else (None, None)


def build(name, ring, z0, zr, open_edges, door, colours):
    """bmesh block -> object; materials 0 wall, 1 roof, 2 door"""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    n = len(ring)
    bot = [bm.verts.new((x, y, z0)) for x, y in ring]
    top = [bm.verts.new((x, y, zr)) for x, y in ring]
    roof = bm.faces.new(top)
    roof.material_index = 1
    for i in open_edges:
        j = (i + 1) % n
        if door is not None and door[0] == i:
            _, t0, t1, zd0, zd1 = door
            a, b = np.asarray(ring[i], float), np.asarray(ring[j], float)
            pa, pb = a + (b - a) * t0, a + (b - a) * t1
            v = lambda p, z: bm.verts.new((float(p[0]), float(p[1]), z))
            a0, a1, b0, b1 = v(pa, z0), v(pa, zr), v(pb, z0), v(pb, zr)
            ad0, ad1, bd0, bd1 = v(pa, zd0), v(pa, zd1), v(pb, zd0), v(pb, zd1)
            quads = [((bot[i], a0, a1, top[i]), 0), ((b0, bot[j], top[j], b1), 0),     # left, right of the door
                     ((ad1, bd1, b1, a1), 0), ((ad0, bd0, bd1, ad1), 2)]               # above it, the door
            if zd0 > z0 + 0.01:
                quads.append(((a0, b0, bd0, ad0), 0))                                    # below it (slope)
            for vs, m in quads:
                f = bm.faces.new(vs)
                f.material_index = m
        else:
            f = bm.faces.new((bot[i], bot[j], top[j], top[i]))
            f.material_index = 0
    bm.to_mesh(me)                                                     # (winding: the ring is counter-clockwise,
                                                                       #  so every face already looks outwards)
    bm.free()
    for k, (nm, col) in enumerate([("wall", colours["wall"]), ("roof", colours["roof"]), ("door", colours["door"])]):
        mat = bpy.data.materials.new(f"{name}_{nm}")
        if not mat.node_tree:                                          # (Blender < 5 needs use_nodes)
            mat.use_nodes = True
        bsdf = next(nd for nd in mat.node_tree.nodes if nd.type == 'BSDF_PRINCIPLED')
        bsdf.inputs["Base Color"].default_value = (*srgb_to_lin(col), 1.0)
        bsdf.inputs["Roughness"].default_value = 0.9 if nm != "door" else 0.6
        me.materials.append(mat)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def make(bdir, height=None, door_mode="auto"):
    name = os.path.basename(os.path.normpath(bdir))
    work = os.path.join(bdir, "work")
    info = read_json(os.path.join(work, "building.json"))
    if not info:
        raise SystemExit(f"{name}: no work\\building.json - run the prepare step first")
    osm = read_json(os.path.join(work, "osm.json"), {"elements": []})
    tags = (info.get("osm") or {}).get("tags", {})
    E0, N0 = info["place"]["origin_utm32"]
    ring = [tuple(map(float, p)) for p in info["outline"]["outer_m"][0]]
    if ring[0] == ring[-1]:
        ring = ring[:-1]
    if sum(ax * by - bx * ay for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1])) < 0:
        ring = ring[::-1]                                                  # counter-clockwise: outward = right
    shared = info.get("shared_walls") or []
    edges = list(range(len(ring)))
    open_edges = [i for i in edges if not on_shared(ring[i], ring[(i + 1) % len(ring)], shared)]
    guide = os.path.join(work, "guide", f"{name}_guide.glb")
    faces = scan_faces(guide) if os.path.isfile(guide) else []
    log(f"{name}: {len(faces):,} faces of the NRW cut-out, {len(open_edges)} of {len(ring)} walls open")

    # roof height
    segs = list(zip(ring, ring[1:] + ring[:1]))
    roof = [(c, ar, col) for c, n, ar, col in faces if n[2] > 0.8 and inside(c[:2], ring)
            and min(seg_dist(c[:2], a, b) for a, b in segs) >= ROOF_IN]
    st = info.get("stands") or {}
    how = ""
    if height:
        zr, how = float(height), "given"
    elif sum(ar for _, ar, _ in roof) > 1.0:
        zr = weighted_median([c[2] for c, _, _ in roof], [ar for _, ar, _ in roof])
        how = f"NRW mesh roof ({len(roof)} faces)"
    elif st.get("height_m"):
        zr, how = float(st["height_m"]), "nDOM height above the terrain"
    else:
        zr, how = 2.5, "default"
    zr = float(np.clip(zr, 1.8, 8.0))

    # colours
    def med(cols, default):
        cols = [c for c in cols if c is not None]
        return tuple(np.median(np.array(cols), 0)) if len(cols) >= 3 else default
    wall_faces = []
    for c, n, ar, col in faces:
        if abs(n[2]) > 0.35 or not (0.2 < c[2] < zr - 0.2):
            continue
        for i in open_edges:
            a, b = np.asarray(ring[i], float), np.asarray(ring[(i + 1) % len(ring)], float)
            e = b - a
            out = np.array([e[1], -e[0]]) / float(np.hypot(*e))
            if seg_dist(c[:2], a, b) < 1.2 and float(out @ n[:2]) > 0.5:
                wall_faces.append(col)
                break
    scan_wall = np.array(med(wall_faces, WALL_DEFAULT))
    colours = {"roof": med([col for _, _, col in roof], ROOF_DEFAULT)}
    # the open side of a garage is mostly its door, and the street side of a row is often the scan's shaded side:
    # the door keeps the scan's colour, the wall around it is that colour lifted to at least WALL_MIN brightness
    lum = float(scan_wall @ np.array([0.299, 0.587, 0.114]))
    wall = scan_wall * max(1.0, WALL_MIN / max(lum, 1e-3))
    wall = wall.mean() + (wall - wall.mean()) * 0.5                       # half the shade's blue cast out
    colours["wall"] = tuple(np.clip(wall, 0, 1))
    colours["door"] = tuple(np.clip(scan_wall * (0.85 if lum > WALL_MIN else 1.0), 0, 1))

    # door
    want_door = door_mode == "yes" or (door_mode == "auto" and tags.get("building") in GARAGES)
    door, door_note = None, "no door"
    if want_door and open_edges:
        i, d = door_edge(ring, open_edges, info, osm, E0, N0)
        if i is None:
            i = max(open_edges, key=lambda k: math.dist(ring[k], ring[(k + 1) % len(ring)]))
        L = math.dist(ring[i], ring[(i + 1) % len(ring)])
        w = min(DOOR_W, L - 2 * DOOR_SIDE)
        if w >= 1.5:
            a, b = np.asarray(ring[i], float), np.asarray(ring[(i + 1) % len(ring)], float)
            near = [c[2] for c, n, ar, col in faces if seg_dist(c[:2], a, b) < 1.5 and n[2] > 0.8 and c[2] < zr - 0.5]
            zg = float(np.clip(np.percentile(near, 10), -BELOW, zr - 1.9)) if near else 0.0
            t0, t1 = 0.5 - w / (2 * L), 0.5 + w / (2 * L)
            door = (i, t0, t1, zg, min(zg + DOOR_H, zr - 0.25))
            door_note = f"door {w:.1f} x {door[4] - zg:.1f} m on the wall facing " + \
                        (f"a street {d:.0f} m away" if d is not None else "nowhere in particular (longest open wall)")

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    obj = build(name, ring, -BELOW, zr, open_edges, door, colours)
    obj["filler"] = {"made_by": "filler.py", "roof_m": round(zr, 2), "roof_from": how}
    tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)

    model, low = os.path.join(bdir, f"{name}.glb"), os.path.join(bdir, f"{name}_lowpoly.glb")
    for f in (model, low):                                                 # an earlier model is kept aside
        if os.path.isfile(f) and not (read_json(os.path.join(work, "filler.json")) or {}).get("files"):
            shutil.move(f, os.path.join(work, os.path.basename(f) + ".old"))
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(filepath=model, export_format='GLB', use_selection=True, export_extras=True,
                              export_yup=True, export_apply=True)
    shutil.copyfile(model, low)
    rep = {"name": name, "made_by": "filler.py", "when": time.strftime("%Y-%m-%d %H:%M:%S"),
           "roof_m": round(zr, 2), "roof_from": how, "stands_height_m": st.get("height_m"),
           "walls_open": len(open_edges), "walls_shared": len(ring) - len(open_edges), "triangles": tris,
           "colours_srgb": {k: [round(float(x), 3) for x in v] for k, v in colours.items()}, "door": door_note,
           "files": [os.path.basename(model), os.path.basename(low)]}
    with open(os.path.join(work, "filler.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2)
    log(f"{name}: block {zr:.2f} m high ({how}), {tris} triangles, {door_note}; walls "
        f"{tuple(round(x * 255) for x in colours['wall'])}, roof {tuple(round(x * 255) for x in colours['roof'])} "
        f"-> {model} (+ _lowpoly.glb)")
    return rep


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="blender -b -P trellis\\filler.py --")
    ap.add_argument("building", help="building folder, its name, or way/<id>")
    ap.add_argument("--root", default=os.path.join(HERE, "buildings"))
    ap.add_argument("--height", type=float, help="roof height above the lowest ground, m (default: from the scan)")
    ap.add_argument("--door", choices=["auto", "yes", "no"], default="auto")
    a = ap.parse_args(argv)
    b = a.building
    if not os.path.isdir(b):
        index = read_json(os.path.join(a.root, "index.json"), {})
        key = b if "/" in b else f"way/{b}" if b.isdigit() else None
        b = os.path.join(a.root, index.get(key, b) if key else b)
    if not os.path.isdir(b):
        raise SystemExit(f"{a.building}: no such building folder")
    make(b, a.height, a.door)


if __name__ == "__main__":
    main()
