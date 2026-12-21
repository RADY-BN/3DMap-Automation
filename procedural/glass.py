"""glass buildings and mirror-glass (curtain wall) facades for the procedural houses (2026-12-18)

Which walls get glass - in this order:
  1. the area's own list: areas/<area>/area.json  "glass": {"way/123": "all" | "curved", ...}, "not_glass": ["way/9"]
     (what you know from photos wins over everything below)
  2. OpenStreetMap says so: building:material / building:facade:material / facade:material / material = glass
     -> the whole building ("all"): every outside wall above the ground floor is a glass curtain wall
  3. a curved facade on an office / shop / department store / hotel / public building (not a church, chapel,
     monastery, tower, castle, museum in an old building) -> the curved part ("curved") gets mirror glass under a
     flat roof (a round tower under a cone stays as it is); its straight walls keep their windows. A curve: 3+ wall segments under 4 m each, turning the same way by 3-35 deg each,
     40+ deg and 5+ m in all (LoD2 outline).
Everything else keeps punched windows. The decision and its reason go into the placements report ("glass") and onto
the Blender object (custom property "glass"), so you can select them and check them against photos.

The curtain wall is ONE shared material (like the other house materials): a 1.5 m x one-storey module texture - thin
anthracite mullions, a dark spandrel band at each floor - and mirror glass (metallic, roughness 0.03); the glass tone
comes from the per-house tint colour (blue, green, grey, bronze), so all glass buildings share one material + one
small image.
"""
import numpy as np

try:
    import bpy
except ImportError:                                                    # (decide / curved_runs work without Blender)
    bpy = None

MODULE_W = 1.5                                                         # metres: mullion spacing (a run divides evenly)
TONES = {"blue": (0.30, 0.38, 0.46), "green": (0.31, 0.40, 0.38), "grey": (0.36, 0.37, 0.39),
         "bronze": (0.42, 0.35, 0.28)}
GLASS_KEYS = ("building:material", "building:facade:material", "facade:material", "material")
GLASS_USES = {"office", "retail", "department_store", "hotel", "public", "landmark", "parking"}
NOT_GLASS_BUILDINGS = {"church", "cathedral", "chapel", "monastery", "tower", "castle", "shrine", "temple", "mosque",
                       "synagogue", "bell_tower", "fortification", "ruins"}
NOT_GLASS_NAMES = ("turm", "kirche", "dom ", "kapelle", "kloster", "mutterhaus", "kaiserpfalz", "pfalz", "burg")

IMG_W, IMG_H = 128, 256
SPANDREL = 0.11                                                        # of a storey: the band at the floor slab
MULLION = 2.5 / IMG_W                                                  # half a mullion at each side of the module


def _is_glass(v):
    return v is not None and "glass" in str(v).lower().replace(" ", "").split(";")


def decide(f, cfg=None):
    """f: census building -> None or {"mode": "all" | "curved", "why": str, "tone": str}; cfg: area.json"""
    osm = f["osm"]
    cfg = cfg or {}
    tone = list(TONES)[(sum(map(ord, osm)) * 7) % len(TONES)]
    if osm in set(cfg.get("not_glass", [])):
        return None
    mine = (cfg.get("glass") or {})
    if isinstance(mine, list):
        mine = {k: "all" for k in mine}
    if osm in mine:
        v = mine[osm]
        mode, tn = (v.get("mode", "all"), v.get("tone", tone)) if isinstance(v, dict) else (str(v), tone)
        return {"mode": mode if mode in ("all", "curved") else "all", "why": "area.json", "tone": tn}
    t = f.get("tags") or {}
    for k in GLASS_KEYS:
        if _is_glass(t.get(k)):
            return {"mode": "all", "why": f"OSM {k}={t[k]}", "tone": tone}
    use = (f.get("use") or {}).get("kind")
    b = (t.get("building") or "").lower()
    name = (t.get("name") or "").lower() + " "
    if use not in GLASS_USES or b in NOT_GLASS_BUILDINGS or t.get("historic") or t.get("heritage") or \
            any(s in name for s in NOT_GLASS_NAMES):
        return None
    return {"mode": "curved", "why": f"curved facade ({use})", "tone": tone}


def curved_runs(edges, shared, max_seg=4.0, turn_lo=3.0, turn_hi=35.0, turn_min=40.0, len_min=5.0):
    """edges: [g.Edge] of a closed ring, shared: [bool] -> [[edge index, ...], ...] the curved runs"""
    n = len(edges)
    if n < 4:
        return []
    ang = [float(np.degrees(np.arctan2(e.e[1], e.e[0]))) for e in edges]
    turn = [((ang[(i + 1) % n] - ang[i] + 180.0) % 360.0) - 180.0 for i in range(n)]
    ok = [not shared[i] and edges[i].L < max_seg for i in range(n)]
    bend = [turn_lo <= abs(turn[i]) <= turn_hi for i in range(n)]     # edge i -> i+1 bends like a curve
    # start where the chain breaks, so a run is not split at index 0
    start = next((i for i in range(n) if not (ok[i] and bend[(i - 1) % n] and ok[(i - 1) % n])), None)
    if start is None:                                                  # a round building all the way
        return [list(range(n))] if sum(abs(x) for x in turn) >= turn_min and sum(e.L for e in edges) >= len_min else []
    runs, cur = [], []
    for k in range(n):
        i = (start + k) % n
        if ok[i] and cur and bend[cur[-1]] and ok[cur[-1]] and np.sign(turn[cur[-1]]) == np.sign(turn[cur[0]]):
            cur.append(i)
        else:
            if len(cur) >= 3:
                runs.append(cur)
            cur = [i] if ok[i] else []
    if len(cur) >= 3:
        runs.append(cur)
    out = []
    for r in runs:
        tt = abs(sum(turn[i] for i in r[:-1]))
        if tt >= turn_min and sum(edges[i].L for i in r) >= len_min:
            out.append(r)
    return out


def chains(idx, n):
    """edge indices -> runs of consecutive indices round the ring"""
    s = set(idx)
    if not s:
        return []
    if len(s) == n:
        return [list(range(n))]
    starts = [i for i in s if (i - 1) % n not in s]
    out = []
    for i in starts:
        c = [i]
        while (c[-1] + 1) % n in s:
            c.append((c[-1] + 1) % n)
        out.append(c)
    return out


def _module_image():
    """RGBA: anthracite mullions + transom, the dark spandrel band, glass at sRGB 0.5 (alpha 1 = tinted glass)"""
    name = "glass_curtain_module"
    img = bpy.data.images.get(name)
    if img is not None:
        return img
    x = (np.arange(IMG_W) + 0.5) / IMG_W
    y = (np.arange(IMG_H) + 0.5) / IMG_H
    X, Y = np.meshgrid(x, y)
    mull = (X < MULLION) | (X > 1 - MULLION)
    spand = Y < SPANDREL
    trans = (np.abs(Y - SPANDREL) < 1.5 / IMG_H) | (Y > 1 - 1.5 / IMG_H)
    rgba = np.zeros((IMG_H, IMG_W, 4), np.float32)
    glass = ~mull & ~spand & ~trans
    rgba[..., :3] = 0.5
    # a faint gradient on the glass (the sky reflected brighter at the top of each pane)
    rgba[..., :3] += (0.05 * (Y - 0.5))[..., None]
    rgba[spand & ~mull] = (0.16, 0.17, 0.18, 0.0)
    rgba[mull | trans] = (0.22, 0.23, 0.24, 0.0)
    rgba[..., 3] = glass.astype(np.float32)
    img = bpy.data.images.new(name, IMG_W, IMG_H, alpha=True)
    img.alpha_mode = 'CHANNEL_PACKED'
    img.colorspace_settings.name = "sRGB"
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def curtain_material():
    """the one shared curtain-wall material: module texture, tint on the glass, mirror glass / satin frames"""
    import garages as g
    name = "glass_curtain_tint"
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    m["kind"], m["shared"] = "curtain", 1
    nt = m.node_tree
    bsdf = next(nd for nd in nt.nodes if nd.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = _module_image()
    tex.location = (-1150, 300)
    nt.links.new(g.tint_nodes(nt, tex.outputs["Color"], tex.outputs["Alpha"]), bsdf.inputs["Base Color"])
    met = nt.nodes.new("ShaderNodeMapRange")                           # glass 1.0, frames / spandrel 0.6
    met.location = (-600, 0)
    met.inputs["To Min"].default_value, met.inputs["To Max"].default_value = 0.6, 1.0
    nt.links.new(tex.outputs["Alpha"], met.inputs["Value"])
    nt.links.new(met.outputs["Result"], bsdf.inputs["Metallic"])
    rgh = nt.nodes.new("ShaderNodeMapRange")                           # glass 0.03, frames / spandrel 0.35
    rgh.location = (-600, -250)
    rgh.inputs["To Min"].default_value, rgh.inputs["To Max"].default_value = 0.35, 0.03
    nt.links.new(tex.outputs["Alpha"], rgh.inputs["Value"])
    nt.links.new(rgh.outputs["Result"], bsdf.inputs["Roughness"])
    m.diffuse_color = (0.25, 0.30, 0.36, 1.0)
    m.metallic, m.roughness = 0.9, 0.1
    return m


def fix_uv(B, faces, mat, run_off, ped, z0, storey):
    """the curtain wall's faces: u = metres along the run / module width, v = (z - z0) / storey height"""
    uvl = B.uv
    a = np.asarray(ped.a, float)
    for f in faces:
        if f.material_index != mat:
            continue
        for lp in f.loops:
            co = lp.vert.co
            s = (co.x - a[0]) * ped.u[0] + (co.y - a[1]) * ped.u[1]
            lp[uvl].uv = ((run_off[0] + s) / run_off[1], (co.z - z0) / storey)
