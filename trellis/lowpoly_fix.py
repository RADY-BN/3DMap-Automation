r"""
lowpoly_fix.py - two repairs on a finished low poly (Blender, after the low poly / row cut):

  1. closing walls in the building's own wall texture. row_join.py --phase cut closes a row house where it was cut
     at a shared wall with ONE texel of the wall colour: the wall is flat grey / beige / black (a texel in the
     atlas gap) and shows wherever the house is used as a library model at the end of a row. Here the wall gets
     the building's own plaster / brick: a plain patch of its texture (colour = the facades' median, windows and
     shadows left out), tiled (mirrored, no seams) every ~1.5 m, so all sides have the same colour and grain.
  2. tears: holes the generator / the reduction left in walls and roofs (see-through windows, gaps where the
     closing wall meets the cut) are closed; the new faces take the texture of their border. The open bottom
     (the building stands on the ground) and holes longer than --max-hole stay open.

    & "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b -P trellis\lowpoly_fix.py -- buildings\<name>\<name>_lowpoly.glb ...
    blender -b -P trellis\lowpoly_fix.py -- --area lieth          every library model + unique building of an area
    blender -b -P trellis\lowpoly_fix.py -- <lowpoly.glb ...> [--max-hole 12] [--patch 1.5] [--no-holes] [--no-walls]
mapgen_auto.py runs it on every new low poly (after the row cut).

The GLB is changed in place; the first run keeps the original as work\lowpoly\<name>_lowpoly_before_fix.glb and
every later run starts again from that one (the same result); a low poly made again (without this script's mark
in its node extras) becomes the new original. What was done is
in work\lowpoly\fix_report.json (place_area.py reads which sides are closing walls from it).
"""
import bpy
import bmesh
import json
import math
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
from mathutils import Vector


def log(*a):
    print(*a, flush=True)


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {"glbs": [], "max_hole": 12.0, "patch": 1.5, "holes": True, "walls": True}
    i = 0
    while i < len(argv):
        k = argv[i]
        if k == "--max-hole":
            a["max_hole"] = float(argv[i + 1]); i += 1
        elif k == "--patch":
            a["patch"] = float(argv[i + 1]); i += 1
        elif k == "--no-holes":
            a["holes"] = False
        elif k == "--no-walls":
            a["walls"] = False
        elif k == "--area":                                            # every model of an area's library
            here = Path(__file__).resolve().parents[1]           # the Automation folder
            lib = json.loads((here / "areas" / argv[i + 1] / "library.json").read_text(encoding="utf-8"))
            for m in lib.get("models", []) + lib.get("uniques", []):
                if m.get("made"):
                    a["glbs"].append(here / "buildings" / m["made"] / f"{m['made']}_lowpoly.glb")
            i += 1
        elif k.startswith("--"):
            sys.exit(f"unknown option {k}")
        else:
            a["glbs"].append(Path(k))
        i += 1
    if not a["glbs"]:
        sys.exit("give low poly GLBs:  blender -b -P trellis\\lowpoly_fix.py -- buildings\\<name>\\<name>_lowpoly.glb")
    return a


def already_fixed(glb):
    """does the GLB carry this script's mark (node extras lowpoly_fix)? A low poly made again does not."""
    try:
        with open(glb, "rb") as fh:
            head = fh.read(20)
            n = struct.unpack("<I", head[12:16])[0]
            j = json.loads(fh.read(n))
        return any("lowpoly_fix" in (nd.get("extras") or {}) for nd in j.get("nodes", []))
    except (OSError, ValueError, struct.error):
        return False


def clear():
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.textures):
        for x in list(coll):
            coll.remove(x)


def base_image(obj):
    for slot in obj.material_slots:
        m = slot.material
        if not (m and m.node_tree):
            continue
        for n in m.node_tree.nodes:
            if n.type == 'BSDF_PRINCIPLED':
                for link in n.inputs["Base Color"].links:
                    node = link.from_node
                    while node is not None and node.type != 'TEX_IMAGE':
                        node = next((ln.from_node for inp in node.inputs for ln in inp.links), None)
                    if node is not None and node.image is not None:
                        return node.image
    return None


def image_array(img):
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)[:, :, :3]                                 # row 0 = bottom (Blender's v = 0)


def sample(px, uv):
    h, w = px.shape[:2]
    x = np.clip((np.asarray(uv)[..., 0] % 1.0 * w).astype(int), 0, w - 1)
    y = np.clip((np.asarray(uv)[..., 1] % 1.0 * h).astype(int), 0, h - 1)
    return px[y, x]


def wmedian(v, w):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


def wall_patch(bm, uvl, px, closing, top, patch_m):
    """the building's wall colour and a plain patch of it in the texture -> (uv0, uv_size, metres, colour)"""
    lum = np.array([0.2126, 0.7152, 0.0722])
    rows = []
    for f in bm.faces:
        if f.index in closing:
            continue
        n = f.normal
        a = f.calc_area()
        z = f.calc_center_median().z
        if abs(n.z) > 0.3 or a < 0.02 or not (0.4 < z < max(1.0, 0.75 * top)):
            continue
        uv = np.array([l[uvl].uv[:] for l in f.loops])
        cs = sample(px, np.vstack([uv.mean(0)[None], uv]))
        if (cs @ lum).min() < 0.03:                                    # a corner in the atlas gap
            continue
        rows.append((f, a, uv, cs[0]))
    if not rows:
        return None, None, None, None
    col = np.array([r[3] for r in rows])
    area = np.array([r[1] for r in rows])
    L = col @ lum
    ok = (L > 0.18) & ~((col[:, 2] - col[:, 0] > 0.08) & (col[:, 2] > col[:, 1]))   # no windows / glass / shadow
    if ok.sum() < 5:
        ok = L > np.percentile(L, 40)
    target = np.array([wmedian(col[ok, c], area[ok]) for c in range(3)])
    h, w = px.shape[:2]
    tl = float(target @ lum)
    best = None
    order = np.argsort(-area)
    for i in order[:400]:
        f, a, uv, c = rows[i]
        if np.abs(c - target).max() > 0.15:
            continue
        uvs = np.array(uv)
        e1, e2 = uvs[1] - uvs[0], uvs[-1] - uvs[0]
        uv_area = 0.5 * abs(e1[0] * e2[1] - e1[1] * e2[0]) * w * h if len(uvs) >= 3 else 0
        if uv_area < 4:
            continue
        mpp = math.sqrt(a / uv_area)                                    # metres per texel on this face
        r = int(np.clip(patch_m / mpp / 2, 4, 96))
        # a few spots inside the face (its middle and towards each corner), not only the middle
        for t in (0.0, 0.3):
            for corner in uvs:
                p = uvs.mean(0) * (1 - t) + corner * t
                cx, cy = int(p[0] % 1 * w), int(p[1] % 1 * h)
                if cx - r < 0 or cy - r < 0 or cx + r >= w or cy + r >= h:
                    continue
                win = px[cy - r:cy + r, cx - r:cx + r]
                wl = win @ lum
                # plain wall: nothing much darker or lighter than the wall (window, frame, gap, shadow)
                if wl.min() < 0.03 or (np.abs(wl - tl) > 0.22).mean() > 0.01:
                    continue
                score = float(np.abs(win.mean((0, 1)) - target).mean() + 1.0 * wl.std())
                if best is None or score < best[0]:
                    best = (score, cx, cy, r, mpp)
                if t == 0.0:
                    break
    if best is None:
        return None, None, None, target
    _, cx, cy, r, mpp = best
    m = 0.85 * r                                                       # a bit inside: no bleeding at the border
    uv0 = np.array([(cx - m) / w, (cy - m) / h])
    size = np.array([2 * m / w, 2 * m / h])
    return uv0, size, 2 * r * mpp, target


def closing_groups(bm, closing):
    """closing-wall faces in groups of one plane -> [(faces, normal)]"""
    left, groups = set(closing), []
    by = {f.index: f for f in bm.faces}
    while left:
        seed = by[left.pop()]
        n0 = seed.normal.copy()
        grp, stack = [seed], [seed]
        while stack:
            f = stack.pop()
            for e in f.edges:
                for g in e.link_faces:
                    if g.index in left and g.normal.dot(n0) > 0.95:
                        left.discard(g.index)
                        grp.append(g)
                        stack.append(g)
        groups.append((grp, n0))
    return groups


def wall_info(faces, n, note=None):
    vs = {v for f in faces for v in f.verts}
    c = sum((v.co for v in vs), Vector()) / max(len(vs), 1)
    d = dict(normal=[round(n.x, 3), round(n.y, 3), round(n.z, 3)], centre=[round(c.x, 2), round(c.y, 2), round(c.z, 2)],
             area_m2=round(sum(f.calc_area() for f in faces), 1))
    if note:
        d["note"] = note
    return d


def retexture(bm, uvl, groups, uv0, size, metres):
    """tile the patch over every closing wall, about every `metres` (grid cut into the wall)"""
    up = Vector((0, 0, 1))
    done = []
    for faces, n in groups:
        hn = Vector((n.x, n.y, 0))
        s_dir = up.cross(hn).normalized() if hn.length > 0.3 else Vector((1, 0, 0))
        t_dir = up if hn.length > 0.3 else n.cross(s_dir).normalized()
        verts = {v for f in faces for v in f.verts}
        ss = [v.co.dot(s_dir) for v in verts]
        tt = [v.co.dot(t_dir) for v in verts]
        s0, t0 = min(ss), (0.0 if hn.length > 0.3 else min(tt))
        geom = list(faces) + list({e for f in faces for e in f.edges}) + list(verts)
        cuts = [(s_dir, s0 + k * metres) for k in range(1, int((max(ss) - s0) / metres) + 1)] + \
               [(t_dir, t0 + k * metres) for k in range(int((min(tt) - t0) / metres) + 1, int((max(tt) - t0) / metres) + 1)]
        for d, off in cuts:
            res = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-4, plane_co=d * off, plane_no=d,
                                         clear_inner=False, clear_outer=False)
            new = [x for x in res["geom"] if isinstance(x, bmesh.types.BMFace)]
            geom = list({x for x in geom if x.is_valid} | set(res["geom"]))
        faces = [x for x in geom if isinstance(x, bmesh.types.BMFace) and x.is_valid]
        for f in faces:
            c = f.calc_center_median()
            i, j = math.floor((c.dot(s_dir) - s0) / metres), math.floor((c.dot(t_dir) - t0) / metres)
            for l in f.loops:
                a = min(1.0, max(0.0, (l.vert.co.dot(s_dir) - s0) / metres - i))
                b = min(1.0, max(0.0, (l.vert.co.dot(t_dir) - t0) / metres - j))
                if i % 2:                                              # mirrored repeat: no seam between cells
                    a = 1.0 - a
                if j % 2:
                    b = 1.0 - b
                l[uvl].uv = (uv0[0] + a * size[0], uv0[1] + b * size[1])
        cen = sum((v.co for v in verts), Vector()) / max(len(verts), 1)
        done.append(dict(normal=[round(n.x, 3), round(n.y, 3), round(n.z, 3)],
                         centre=[round(cen.x, 2), round(cen.y, 2), round(cen.z, 2)],
                         area_m2=round(sum(f.calc_area() for f in faces), 1), faces=len(faces),
                         plane=dict(n=n.copy(), d=sum(v.co.dot(n) for v in verts) / max(len(verts), 1),
                                    s_dir=s_dir, t_dir=t_dir, s0=s0, t0=t0, uv0=uv0, size=size, metres=metres)))
    return done


def patch_uv(f, uvl, p):
    """give face f the tiled wall patch of the closing-wall plane p (as retexture does)"""
    c = f.calc_center_median()
    m = p["metres"]
    i, j = math.floor((c.dot(p["s_dir"]) - p["s0"]) / m), math.floor((c.dot(p["t_dir"]) - p["t0"]) / m)
    for l in f.loops:
        a = (l.vert.co.dot(p["s_dir"]) - p["s0"]) / m - i
        b = (l.vert.co.dot(p["t_dir"]) - p["t0"]) / m - j
        a, b = (1.0 - a if i % 2 else a), (1.0 - b if j % 2 else b)
        l[uvl].uv = (p["uv0"][0] + min(1.5, max(-0.5, a)) * p["size"][0],
                     p["uv0"][1] + min(1.5, max(-0.5, b)) * p["size"][1])


def fill_holes(bm, uvl, max_hole, top, planes=()):
    """close the boundary loops shorter than max_hole that are not the open bottom -> (filled, kept)"""
    bm.edges.ensure_lookup_table()
    seen, loops = set(), []
    for e in bm.edges:
        if e in seen or not e.is_boundary:
            continue
        grp, stack = [], [e]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            grp.append(x)
            for v in x.verts:
                for y in v.link_edges:
                    if y.is_boundary and y not in seen:
                        stack.append(y)
        loops.append(grp)
    filled, kept = 0, []
    for grp in loops:
        length = sum(e.calc_length() for e in grp)
        low = sum(e.calc_length() for e in grp if max(v.co.z for v in e.verts) < 0.3)
        if low > 0.5 * length and length > 3.0:                        # the open bottom on the ground
            kept.append(round(length, 1))
            continue
        if length > max_hole:
            kept.append(round(length, 1))
            continue
        old = {f for e in grp for v in e.verts for f in v.link_faces}
        try:
            res = bmesh.ops.holes_fill(bm, edges=grp, sides=0)
        except Exception:                                               # noqa: BLE001
            kept.append(round(length, 1))
            continue
        new = res.get("faces", [])
        if not new:
            continue
        tri = bmesh.ops.triangulate(bm, faces=new)["faces"]
        for f in tri:
            f.normal_update()
            c = f.calc_center_median()
            p = next((p for p in planes if abs(f.normal.dot(p["n"])) > 0.9 and abs(c.dot(p["n"]) - p["d"]) < 0.15), None)
            if p is not None:                                          # a gap in / at a closing wall: its texture
                patch_uv(f, uvl, p)
                continue
            for l in f.loops:                                          # texture of the border face that lies
                cands = [ol for ol in l.vert.link_loops if ol.face in old]   # most in the new face's plane
                if cands:
                    src = max(cands, key=lambda ol: abs(ol.face.normal.dot(f.normal)))
                    l[uvl].uv = src[uvl].uv
        filled += 1
    return filled, kept


def fix(glb, a):
    t0 = time.time()
    name = glb.stem[:-len("_lowpoly")] if glb.stem.endswith("_lowpoly") else glb.stem
    ldir = glb.parent / "work" / "lowpoly"
    ldir.mkdir(parents=True, exist_ok=True)
    backup = ldir / f"{glb.stem}_before_fix.glb"
    if not backup.is_file() or not already_fixed(glb):                 # a new low poly (or never fixed): keep it
        shutil.copy2(glb, backup)
    clear()
    bpy.ops.import_scene.gltf(filepath=str(backup))
    objs = [o for o in bpy.data.objects if o.type == 'MESH']
    rep = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "source": backup.name, "objects": []}
    for obj in objs:
        img = base_image(obj)
        px = image_array(img) if img is not None else None
        me = obj.data
        bm = bmesh.new()
        bm.from_mesh(me)
        uvl = bm.loops.layers.uv.active
        r = {"object": obj.name, "faces_before": len(bm.faces)}
        top = max(v.co.z for v in bm.verts)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.001)
        bm.faces.ensure_lookup_table()
        bm.faces.index_update()
        bm.normal_update()
        closing = set()
        if uvl is not None:
            for f in bm.faces:
                uv = np.array([l[uvl].uv[:] for l in f.loops])
                if np.ptp(uv, 0).max() < 1e-5:
                    closing.add(f.index)
        r["closing_faces"] = len(closing)
        if a["walls"] and closing and px is not None:
            uv0, size, metres, colour = wall_patch(bm, uvl, px, closing, top, a["patch"])
            r["wall_colour"] = [round(float(c), 3) for c in colour] if colour is not None else None
            groups = closing_groups(bm, closing)
            if uv0 is not None:
                r["patch"] = dict(uv0=[round(float(x), 5) for x in uv0], size=[round(float(x), 5) for x in size],
                                  metres=round(metres, 2))
                r["closing_walls"] = retexture(bm, uvl, groups, uv0, size, metres)
            else:
                r["closing_walls"] = [wall_info(fs, n, "no plain patch found") for fs, n in groups]
        elif closing:
            r["closing_walls"] = [wall_info(fs, n) for fs, n in closing_groups(bm, closing)]
        planes = [w.pop("plane") for w in r.get("closing_walls", []) if "plane" in w]
        if a["holes"] and uvl is not None:
            r["holes_filled"], r["holes_kept_m"] = fill_holes(bm, uvl, a["max_hole"], top, planes)
        r["faces_after"] = len(bm.faces)
        bm.to_mesh(me)
        bm.free()
        if "custom_normal" in me.attributes:                            # new faces have none: shade by angle
            me.attributes.remove(me.attributes["custom_normal"])
        for p in me.polygons:
            p.use_smooth = True
        me.set_sharp_from_angle(angle=math.radians(35))
        me.update()
        rep["objects"].append(r)
        log(f"  {name}: {r.get('closing_faces', 0)} closing-wall faces"
            + (f" -> own wall texture (patch {r['patch']['metres']} m)" if r.get("patch") else "")
            + (f", {r.get('holes_filled', 0)} holes closed" if a["holes"] else "")
            + f", {r['faces_before']} -> {r['faces_after']} faces")
    for o in bpy.data.objects:
        o.select_set(o.type == 'MESH')
        if o.type == 'MESH':
            o["lowpoly_fix"] = {"when": rep["when"], "report": "work/lowpoly/fix_report.json"}
    bpy.ops.export_scene.gltf(filepath=str(glb), export_format='GLB', use_selection=True, export_extras=True,
                              export_yup=True, export_apply=False, export_image_format='AUTO')
    rep["seconds"] = round(time.time() - t0, 1)
    (ldir / "fix_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def main():
    a = args()
    for g in a["glbs"]:
        if not g.is_file():
            log(f"  {g}: not there")
            continue
        try:
            fix(g.resolve(), a)
        except Exception as ex:                                          # noqa: BLE001  (the others still run)
            log(f"  {g.name}: FAILED - {ex}")


main()
