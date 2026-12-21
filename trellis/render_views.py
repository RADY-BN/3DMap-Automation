r"""
render_views.py - pictures of a cut-out building (nrw_building.py's <name>_guide.glb) for Qwen / TRELLIS.2, made in
Blender. Step 1b of mapgen_auto.py; by hand:

    "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b --factory-startup -P trellis\render_views.py --
        buildings\<name>\work\guide\<name>_guide.glb --bearings 130 220 310 40 --front 175
        -> buildings\<name>\work\views\<name>_az130.png ...   one picture per camera
           buildings\<name>\work\views\views.json             the cameras, what each picture shows, the one chosen

Only the cut-out building is in the scene, so nothing stands in front of it and nothing else is in the picture.
Walls it shares with a neighbour (row houses; "shared_walls" in work\building.json, written by nrw_building.py) are
closed with a plain wall in the building's own wall colour (the mesh has no wall there): the picture then shows a
house with a blank side, as a row house is, instead of its open inside. Those sides then count as closed below.
Camera: at compass bearing B from the building (0 = it stands north of it and looks south, 90 = east), --elev
degrees above the horizon, looking at the building, which fills --fill of the picture; white background; the
mesh's own colours without any lighting (its texture already has the sun of the flight day).
The number in the file name (az130) is that bearing.

Which picture is chosen ("chosen" in views.json):
    1. cameras on a side where a neighbour stands against the building are out: the mesh has no wall there, the
       cut-out is open ("neighbour_wall" = share of the walls seen from there, from OSM; "open_side" = share of
       the building's pixels that show the inside of a surface). A building built in on every side keeps its
       least blocked views.
       A camera that sees the front side within 45 degrees may show up to 20 % inside (a building in a row).
    2. of the rest only cameras that see the front side at an angle of 60 degrees or less count (--front = the
       compass direction the front faces; without it all cameras count)
    3. of those the one with the most detail: brightness x sharpness of the building's pixels (the sunlit sides
       of the aerial mesh are the sharp ones)
"""
import argparse
import json
import math
import os
import struct
import sys
import zlib

import bpy
import numpy as np
from mathutils import Matrix

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rowgeom                                                        # noqa: E402  (next to this script)
OPEN_MAX = 0.08                  # a view showing more inside than this share of the building is not used
WALL_MAX = 0.15                  # ... or with more than this share of its walls standing against a neighbour
FRONT_DEG, FRONT_OPEN_MAX = 45, 0.20   # a view that sees the front side within 45 deg may show up to 20 % inside
                                       # (Koenigstrasse 25: the street side was left out at 13 %, the roof-only
                                       # back side was used and Qwen drew 3 storeys + a pitched roof on a flat 4)


def log(*a):
    print(*a, flush=True)


def parse():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(prog="blender -b -P trellis\\render_views.py --")
    p.add_argument("glb")
    p.add_argument("--out", help="folder for the pictures (default: ..\\views next to the glb's folder)")
    p.add_argument("--name", help="start of the file names (default: the glb's name without _guide)")
    p.add_argument("--bearings", type=float, nargs="+", default=[45, 135, 225, 315])
    p.add_argument("--front", type=float, help="compass direction the front side faces")
    p.add_argument("--neighbour-wall", type=float, nargs="+",
                   help="per bearing: share of the walls seen from there that stand against a neighbour (no wall in the mesh)")
    p.add_argument("--elev", type=float, default=30.0, help="camera height angle in degrees (20-40 is good)")
    p.add_argument("--fov", type=float, default=35.0, help="camera opening angle in degrees")
    p.add_argument("--size", type=int, default=1600, help="picture size in pixels (square)")
    p.add_argument("--fill", type=float, default=0.86, help="share of the picture the building fills")
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--info", help="building.json with shared_walls (default: ..\\building.json next to the glb's folder)")
    p.add_argument("--no-caps", action="store_true", help="leave walls shared with a neighbour open")
    return p.parse_args(argv)


def write_png(path, rgb):
    """rgb: (H, W, 3) uint8, top row first"""
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgb.reshape(h, w * 3)], 1).tobytes()

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    with open(path + ".part", "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    os.replace(path + ".part", path)


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def wall_colour(meshes):
    """median colour (sRGB 0-1) of the texture on the cut-out's walls (faces standing upright)"""
    cache, cols = {}, []
    for o in meshes:
        me = o.data
        if not me.uv_layers or not me.materials:
            continue
        R = np.array(o.matrix_world)[:3, :3]
        nrm = np.empty(len(me.polygons) * 3)
        me.polygons.foreach_get("normal", nrm)
        nrm = nrm.reshape(-1, 3) @ R.T
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        area = np.empty(len(me.polygons))
        me.polygons.foreach_get("area", area)
        mi = np.empty(len(me.polygons), np.int64)
        me.polygons.foreach_get("material_index", mi)
        ls = np.empty(len(me.polygons), np.int64)
        me.polygons.foreach_get("loop_start", ls)
        uv = np.empty(len(me.loops) * 2)
        me.uv_layers.active.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        for k, mat in enumerate(me.materials):
            img = None
            if mat and mat.node_tree:
                img = next((n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image), None)
            if img is None or img.size[0] == 0:
                continue
            if img.name not in cache:
                px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
                img.pixels.foreach_get(px)
                cache[img.name] = px.reshape(img.size[1], img.size[0], 4)
            px = cache[img.name]
            sel = (mi == k) & (np.abs(nrm[:, 2]) < 0.35) & (area > 0.05)
            if not sel.any():
                continue
            u = np.clip((uv[ls[sel], 0] % 1.0) * px.shape[1], 0, px.shape[1] - 1).astype(int)
            v = np.clip((uv[ls[sel], 1] % 1.0) * px.shape[0], 0, px.shape[0] - 1).astype(int)
            w = np.minimum(np.round(area[sel] / 0.05).astype(int), 50)
            cols.append(np.repeat(px[v, u, :3], w, axis=0))
    if not cols:
        return np.array([0.8, 0.8, 0.78])
    c = np.concatenate(cols)
    lum = c @ np.array([0.2126, 0.7152, 0.0722])
    return np.median(c[lum >= np.percentile(lum, 40)], axis=0)       # windows / shadows are the dark part



def add_caps(meshes, walls, colour):
    """plain walls on the shared walls, made from the cut-out's own end there (rowgeom.cap)"""
    Vs, Ts, base = [], [], 0
    for o in meshes:
        me = o.data
        me.calc_loop_triangles()
        v = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", v)
        m = np.array(o.matrix_world)
        Vs.append(v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
        t = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", t)
        Ts.append(t.reshape(-1, 3) + base)
        base += len(me.vertices)
    V, T = np.concatenate(Vs), np.concatenate(Ts)
    mat = bpy.data.materials.new("shared_wall")
    nt = mat.node_tree if mat.node_tree else None
    if nt is None:
        mat.use_nodes = True
        nt = mat.node_tree
    nt.nodes.clear()
    em, out = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
    em.inputs["Color"].default_value = list(srgb_to_linear(colour)) + [1.0]
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    made = []
    for i, w in enumerate(walls):
        hs = (w.get("heights") or {})
        top = rowgeom.height_along([None if v is None else v + 0.3 for v in hs.get("neighbour_top_m") or []],
                                   hs.get("bin_m", 1.0))
        c = rowgeom.cap(V, T, w, ext=1.0, depth=1.0, cell=0.05, upto=top)      # up to the neighbour's height
        if c is None:
            continue
        cv, ct = c
        me = bpy.data.meshes.new(f"shared_wall_{i}")
        me.from_pydata(cv.tolist(), [], ct.tolist())
        me.materials.append(mat)
        ob = bpy.data.objects.new(f"shared_wall_{i}", me)
        bpy.context.scene.collection.objects.link(ob)
        made.append(ob)
    return made


def angdiff(a, b):
    return abs((a - b + 180) % 360 - 180)


def main():
    a = parse()
    glb = os.path.abspath(a.glb)
    name = a.name or os.path.splitext(os.path.basename(glb))[0].removesuffix("_guide")
    out = os.path.abspath(a.out) if a.out else os.path.join(os.path.dirname(os.path.dirname(glb)), "views")
    os.makedirs(out, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    sc = bpy.context.scene
    meshes = [o for o in sc.objects if o.type == "MESH"]
    if not meshes:
        sys.exit(f"no mesh in {glb}")

    info_path = a.info or os.path.join(os.path.dirname(os.path.dirname(glb)), "building.json")
    walls = []
    if not a.no_caps and os.path.isfile(info_path):
        with open(info_path, encoding="utf-8") as fh:
            walls = json.load(fh).get("shared_walls") or []
    caps = []
    if walls:
        col = wall_colour(meshes)
        caps = add_caps(meshes, walls, col)
        log(f"  {len(caps)} of {len(walls)} shared wall(s) closed with a plain wall, colour "
            f"{' '.join(f'{c:.2f}' for c in col)} (the cut-out's walls, windows left out)")

    # the texture as it is: no light, no shading
    for mat in bpy.data.materials:
        if mat.name.startswith("shared_wall"):
            continue
        nt = mat.node_tree
        if nt is None:
            continue
        image = next((n.image for n in nt.nodes if n.type == "TEX_IMAGE" and n.image), None)
        nt.nodes.clear()
        em, o = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
        if image:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = image
            tex.interpolation = "Cubic"
            tex.extension = "EXTEND"
            nt.links.new(tex.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], o.inputs["Surface"])

    pts = []
    for o in meshes + caps:
        v = np.empty(len(o.data.vertices) * 3, np.float32)
        o.data.vertices.foreach_get("co", v)
        m = np.array(o.matrix_world)
        pts.append(v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
    pts = np.concatenate(pts).astype(np.float64)
    centre = (pts.min(0) + pts.max(0)) / 2
    radius = float(np.linalg.norm(pts - centre, axis=1).max())

    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = a.samples
    for k, v in (("use_denoising", False), ("use_adaptive_sampling", False), ("max_bounces", 0)):
        try:
            setattr(sc.cycles, k, v)
        except AttributeError:
            pass
    sc.render.film_transparent = True
    sc.render.resolution_x = sc.render.resolution_y = a.size
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "8"
    sc.view_settings.view_transform = "Standard"
    try:
        sc.view_settings.look = "None"
    except TypeError:
        pass
    sc.view_settings.exposure, sc.view_settings.gamma = 0.0, 1.0

    cam_data = bpy.data.cameras.new("cam")
    cam_data.type = "PERSP"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.angle = math.radians(a.fov)
    cam_data.clip_start, cam_data.clip_end = max(0.1, radius / 100), radius * 40
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam

    probe = bpy.data.materials.new("inside_probe")           # white where the camera sees a surface from behind
    probe.use_nodes = True
    pn = probe.node_tree
    pn.nodes.clear()
    geo, pe, po = pn.nodes.new("ShaderNodeNewGeometry"), pn.nodes.new("ShaderNodeEmission"), pn.nodes.new("ShaderNodeOutputMaterial")
    pn.links.new(geo.outputs["Backfacing"], pe.inputs["Color"])
    pn.links.new(pe.outputs["Emission"], po.inputs["Surface"])

    def render_pixels(path):
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(path)
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        return px.reshape(h, w, 4)[::-1]

    tan_half = math.tan(math.radians(a.fov) / 2)
    views = []
    tmp = os.path.join(out, "_render_tmp.png")
    for bi, b in enumerate(a.bearings):
        b = b % 360
        rb, re_ = math.radians(b), math.radians(a.elev)
        d = np.array([math.sin(rb) * math.cos(re_), math.cos(rb) * math.cos(re_), math.sin(re_)])   # building -> camera
        right = np.cross(-d, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, -d)
        target, dist = centre.copy(), radius / tan_half
        for _ in range(8):                                   # aim and distance so the building fills --fill
            q = pts - (target + d * dist)
            z = q @ (-d)
            tx, ty = (q @ right) / z, (q @ up) / z
            target = target + (right * (tx.max() + tx.min()) / 2 + up * (ty.max() + ty.min()) / 2) * dist
            half = max(tx.max() - tx.min(), ty.max() - ty.min()) / 2
            dist *= half / (a.fill * tan_half)
        eye = target + d * dist
        m = Matrix.Identity(4)
        for i in range(3):
            m[i][0], m[i][1], m[i][2], m[i][3] = right[i], up[i], d[i], eye[i]
        cam.matrix_world = m

        px = render_pixels(tmp)
        vl = bpy.context.view_layer                          # small second picture: where is an inside visible?
        vl.material_override, sc.render.resolution_percentage, sc.cycles.samples = probe, 25, 4
        pp = render_pixels(tmp)
        vl.material_override, sc.render.resolution_percentage, sc.cycles.samples = None, 100, a.samples
        seen = pp[..., 3] > 0.5
        open_side = float(((pp[..., 0] > 0.5) & seen).sum() / max(1, seen.sum()))
        al = px[..., 3:4]
        rgb = px[..., :3] * al + (1.0 - al)                  # onto white
        fname = f"{name}_az{int(round(b)) % 360:03d}.png"
        write_png(os.path.join(out, fname), np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8))

        mask = al[..., 0] > 0.5
        lum = px[..., 0] * 0.2126 + px[..., 1] * 0.7152 + px[..., 2] * 0.0722
        gx = np.abs(np.diff(lum, axis=1))[:-1] * (mask[:-1, 1:] & mask[:-1, :-1])
        gy = np.abs(np.diff(lum, axis=0))[:, :-1] * (mask[1:, :-1] & mask[:-1, :-1])
        n = max(1, int(mask.sum()))
        view = {"bearing_deg": int(round(b)) % 360, "file": fname, "covers": round(float(mask.mean()), 3),
                "brightness": round(float(lum[mask].mean()) if mask.any() else 0.0, 3),
                "sharpness": round(float((gx.sum() + gy.sum()) / n), 4), "open_side": round(open_side, 3),
                "distance_m": round(float(dist), 1)}
        view["neighbour_wall"] = a.neighbour_wall[bi] if a.neighbour_wall and bi < len(a.neighbour_wall) else 0.0
        if caps:                                             # those sides are closed now (a plain wall)
            view["neighbour_wall_capped"], view["neighbour_wall"] = view["neighbour_wall"], 0.0
        bad = view["neighbour_wall"] > WALL_MAX or open_side > OPEN_MAX
        if a.front is not None:
            view["front_seen_at_deg"] = round(angdiff(b, a.front), 0)
        view["detail"] = round(view["brightness"] * view["sharpness"], 5)
        views.append(view)
        log(f"  {fname}: camera {dist:.0f} m away, brightness {view['brightness']:.2f}, sharpness "
            f"{view['sharpness']:.3f}" + (f", front seen at {view['front_seen_at_deg']:.0f} deg"
                                          if a.front is not None else "")
            + (f", open side ({view['neighbour_wall'] * 100:.0f} % of the walls are a neighbour's, "
               f"{open_side * 100:.0f} % inside visible)" if bad else ""))
    if os.path.exists(tmp):
        os.remove(tmp)

    closed = [v for v in views if v["open_side"] <= OPEN_MAX and v["neighbour_wall"] <= WALL_MAX]
    if a.front is not None:                                  # the front side is worth some open edge: a building
        closed += [v for v in views if v not in closed and v["front_seen_at_deg"] <= FRONT_DEG  # in a row shows
                   and v["open_side"] <= FRONT_OPEN_MAX and v["neighbour_wall"] <= WALL_MAX]     # its cut sides
    if not closed:                                           # built in on every side: the least blocked ones
        least = min(v["neighbour_wall"] + v["open_side"] for v in views)
        closed = [v for v in views if v["neighbour_wall"] + v["open_side"] <= least + 0.10]
    cands = [v for v in closed if a.front is None or v["front_seen_at_deg"] <= 60] or closed
    best = max(cands, key=lambda v: v["detail"])
    why = "most detail (brightness x sharpness)"
    if a.front is not None and any(v["front_seen_at_deg"] <= 60 for v in closed) and len(cands) < len(views):
        why += f" of the {len(cands)} view(s) that show the front side ({a.front:.0f} deg)"
    if len(closed) < len(views):
        why += f"; {len(views) - len(closed)} view(s) left out: a neighbour stands against that side"
    meta = {"name": name, "glb": os.path.basename(glb), "elev_deg": a.elev, "fov_deg": a.fov, "size_px": a.size,
            "fill": a.fill, "front_deg": a.front, "views": views, "chosen": best["bearing_deg"], "why": why,
            "note": "bearing = compass direction from the building to the camera (0 north, 90 east)"}
    with open(os.path.join(out, "views.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    log(f"  chosen: {best['file']} - {why}")


if __name__ == "__main__":
    main()
