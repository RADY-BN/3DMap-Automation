r"""
place_area.py - the whole AREA in one Blender scene: every building of the census gets its type's library model
(turned so its front faces the building's front, scaled to the OSM outline and the NRW LoD2 height, rows mirrored
house by house), the unique buildings their own model, garages / carports / sheds a plain block.

Run from the Automation folder after  python mapgen_area.py <area> --steps generate :

    & "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -P place_area.py -- lieth
    & "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -P place_area.py -- lieth --save areas\lieth\lieth.blend
    blender -b -P place_area.py -- lieth --save areas\lieth\lieth.blend          (no window, just make the file)

    --full          the full TRELLIS models instead of the low polys (heavy)
    --no-outlines   no OSM outlines (thin lines on the ground, to check each building's place / size)
    --seed 1        another random choice of models / mirroring
    --buildings DIR default buildings\ next to this script
    --boxes         garages / carports / sheds as plain boxes (default: their real LoD2 shape, garages.py)
    --procedural    every house built from its own LoD2 shape by rules (house.py: walls, windows, doors, roof,
                    gutters, terraces, balconies, dormers, solar modules - no TRELLIS model, no library), the
                    unique buildings too; style by row and by the era of the street (Zensus); photo materials
                    from textures\cc0 (cc0.py). Saves e.g. areas\lieth\lieth_procedural.blend
    --no-terrain    no terrain surface in the scene (the houses still use areas\<area>\dgm1.npy for their ground)
    --terrain-step 3   grid of the terrain surface in metres (default 3)
    --no-debug-layers  leave out the two layers to compare with (2026-12-21, procedural/debug_layers.py):
                    "2 LoD2 only" (LoD2 as it is, coloured by how LoD2 got the roof height: orange = by hand) and
                    "3 OSM only" (every building / building:part from its OSM tags alone: green = height, teal =
                    storeys only, red = nothing). Same place as "1 final"; hidden - switch them with the eye icons
    --no-mesh-guide leave out the shapes read from the NRW 3D mesh (2026-12-22, data/guide_parts.py +
                    areas\<area>\mesh_guide.json, mesh_dsm.npz: python data\mesh_guide.py <area>): set-back top
                    storeys, higher / lower parts, wrong heights, flat roofs LoD2 draws pitched, dormers in their
                    real places. On by default when the two files exist. Every building it changes:
                    custom property "mesh_guide", a line in the log. The order: NRW 3D mesh, then OSM, then LoD2
    --no-nrw-mesh   leave out the layer "4 NRW 3D mesh" (procedural/nrw_layer.py: the mesh itself, geometry only, made
                    once into areas\<area>\nrw_mesh.blend and linked; hidden: eye icon). --nrw-mesh-refresh: again
Heights LoD2 does not have (house.refine_parts): OSM building:part towers; roof heights LoD2 did not measure moved
to the NRW mesh (areas\<area>\mesh_top.npy, mesh_heights.py); measured ones the mesh contradicts are listed in
areas\<area>\lod2_check.json. area.json: "mesh_height" / "no_mesh_height" / "no_osm_parts": [osm ids].
    --keep-unique   with --procedural: a unique building with a TRELLIS model (buildings\<way_id>_<name>\, made by
                    mapgen_auto.py in any run) gets that model; the others are built procedurally too
    --no-weather    with --procedural: clean walls and roofs (no dirt, streaks, faded colour, moss - weather.py)
    --steps N       with --procedural: steps up to a front door at most (default 1; 0 = the door at the ground, 2 =
                    two; 16 cm each, no handrails, no raised ground floors). 3 = as before 2026-12-21 (45 cm, 3 steps,
                    4-6 to a raised ground floor, handrails). Doors on slopes get as many as it takes (logged)
    --massing       with --procedural: invented massing for realism (massing.py: wall bays standing out 0.25-0.3 m
                    or back 0.35-0.9 m, rounded corners, a set-back top storey with a roof terrace). Default (off,
                    2026-12-21): the walls follow the outline as OSM / LoD2 draw it; data-based shapes stay (ALKIS
                    overhangs / arcades, passages)
    --palette-colours  with --procedural: colours from the era palette even when areas\<area>\mesh_colours.json
                    (python mesh_colours.py <area>: real wall / roof colours measured on the NRW mesh) exists

Scene: X east, Y north, Z up, metres; 0,0,0 = middle of the area's box at the area's median ground height (both
stored as scene properties origin_utm32 / origin_height_dhhn2016). Collections: "1 final" (what this script builds:
buildings, unique, blocks), "2 LoD2 only" and "3 OSM only" (see --no-debug-layers), library (the models, hidden),
buildings (one Empty per building = place / turn / scale, the shared model under it), unique, blocks (garages,
carports and sheds in their real LoD2 shape with garage doors - garages.py; boxes for buildings whose type has no
model yet), OSM outlines. All copies of a model share ONE mesh (linked), so the file
stays small and editing a model's mesh changes every copy.
Also writes areas\<area>\placements.json (every building: model, UTM place, turn, scale, mirror) for the Unreal
step.

How a library model is placed: front and facade of the model's own building and of every target building are
found the same way - row houses / pairs: the facade runs along the row (party walls = its sides), the front is the
row side towards the census front (main entrance, street of the address) or, for a side entrance, the nearest
street; other buildings: the census front snapped to the outline's axes (turned 90 deg when the model fits the
outline far better that way: gable front vs eaves front). The model's wall extents are measured at 0.5-3 m height
(eaves do not count); the model is turned onto the target and scaled along the facade / depth / height (limits: facade 0.5-2.0 for
row houses, else 0.65-1.55; depth 0.65-1.55; height 0.75-1.35 of the source building's real height - a model made
too tall or low is first brought to its own building's real height, with a warning). A row (pair, terrace) uses one model, every
second house mirrored; an end house is mirrored so the model's closing wall (where its source house was cut at a
shared wall; lowpoly_fix.py's report) faces its neighbour, not the street; other buildings mirror at random.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Matrix

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]   # (scripts in procedural\, data\, trellis\)
LIMITS = {"facade_row": (0.5, 2.0), "facade": (0.65, 1.55), "depth": (0.65, 1.55), "height": (0.75, 1.35)}
BLOCK_COLOUR = (0.62, 0.62, 0.60, 1.0)


MESH_OFF = False                # --palette-colours: ignore areas\<area>\mesh_colours.json
WEATHER = True                  # --no-weather: no weathering atlas (weather.py)
STEPS = None                    # --steps N: front door steps at most (None: house.py's default, 1)
MESH_GUIDE = True               # --no-mesh-guide: without the shapes read from the NRW 3D mesh (guide_parts.py)
MASSING = False                 # --massing: house.py's invented massing (bays, rounded corners, set-back top storey)


def log(*a):
    print(*a, flush=True)


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {"area": None, "save": None, "full": False, "outlines": True, "seed": 0, "buildings": None, "boxes": False,
         "procedural": False, "keep_unique": False, "terrain": True, "terrain_step": 3.0, "debug_layers": True,
         "nrw_mesh": True, "nrw_refresh": False}
    i = 0
    while i < len(argv):
        k = argv[i]
        if k == "--save":
            a["save"] = Path(argv[i + 1]); i += 1
        elif k == "--full":
            a["full"] = True
        elif k == "--no-outlines":
            a["outlines"] = False
        elif k == "--boxes":
            a["boxes"] = True
        elif k == "--procedural":
            a["procedural"] = True
        elif k == "--keep-unique":
            a["keep_unique"] = True
        elif k == "--no-terrain":
            a["terrain"] = False
        elif k == "--no-debug-layers":
            a["debug_layers"] = False
        elif k == "--no-nrw-mesh":
            a["nrw_mesh"] = False
        elif k == "--nrw-mesh-refresh":
            a["nrw_refresh"] = True
        elif k == "--terrain-step":
            a["terrain_step"] = float(argv[i + 1]); i += 1
        elif k == "--palette-colours":
            global MESH_OFF
            MESH_OFF = True
        elif k == "--no-weather":
            global WEATHER
            WEATHER = False
        elif k == "--no-mesh-guide":
            global MESH_GUIDE
            MESH_GUIDE = False
        elif k == "--massing":
            global MASSING
            MASSING = True
        elif k == "--steps":
            global STEPS
            STEPS = int(argv[i + 1]); i += 1
        elif k == "--seed":
            a["seed"] = int(argv[i + 1]); i += 1
        elif k == "--buildings":
            a["buildings"] = Path(argv[i + 1]); i += 1
        elif not k.startswith("--") and a["area"] is None:
            a["area"] = k
        else:
            sys.exit(f"unknown option {k}")
        i += 1
    if not a["area"]:
        sys.exit("give the area:  blender -P place_area.py -- lieth")
    return a


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def read_json_maybe(p):
    try:
        return read_json(p)
    except (OSError, ValueError):
        return None


def h(text, seed):
    return int(hashlib.md5(f"{seed}:{text}".encode()).hexdigest(), 16)


def unit(bearing_deg):
    b = math.radians(bearing_deg)
    return np.array([math.sin(b), math.cos(b)])                       # compass -> (east, north)


def frame(front_deg, axis_deg):
    """front snapped to the outline's axes -> (F front, P along the facade = F turned 90 deg left)"""
    u = unit(axis_deg)
    v = np.array([u[1], -u[0]])
    cands = [u, -u, v, -v]
    f = unit(front_deg)
    F = max(cands, key=lambda c: float(c @ f))
    return F, np.array([-F[1], F[0]])


DRIVABLE = {"residential", "living_street", "tertiary", "secondary", "primary", "unclassified", "service",
            "tertiary_link", "secondary_link", "primary_link", "trunk", "pedestrian"}


def street_dir(f, streets):
    """unit vector from the building's middle to the nearest street point (None if none within 80 m)"""
    c = np.array([f["cx"], f["cy"]])
    best = None
    for s in streets:
        if s["kind"] not in DRIVABLE:
            continue
        L = np.asarray(s["line"], float)
        a, b = L[:-1], L[1:]
        e = b - a
        l2 = np.maximum((e * e).sum(1), 1e-9)
        t = np.clip(((c - a) * e).sum(1) / l2, 0, 1)
        q = a + e * t[:, None]
        d = np.hypot(*(q - c).T)
        i = int(np.argmin(d))
        if d[i] < 80 and (best is None or d[i] < best[0]):
            best = (float(d[i]), q[i])
    if best is None or best[0] < 1e-6:
        return None
    v = best[1] - c
    return v / np.linalg.norm(v)


def turn_left(F):
    return np.array([-F[1], F[0]])


def frame_for(f, by, streets):
    """(F front, P along the facade) of a building. Row houses / pairs: the facade runs along the row (the
    party walls are its sides), the front is the side of the row towards the building's front / its street.
    Others: the front (census) snapped to the outline's axes."""
    u = unit(f["axis_deg"])
    axes = [u, np.array([u[1], -u[0]])]
    fd = f.get("front_deg")
    nb = [by[n] for n in f.get("nbrs", []) if n in by and by[n]["type"] != "G"]
    if f["type"][0] == "A" and nb:
        v = np.zeros(2)
        for n in nb:
            d = np.array([n["cx"] - f["cx"], n["cy"] - f["cy"]])
            d /= max(np.linalg.norm(d), 1e-9)
            v += d if (v @ d) >= 0 else -d
        P = max(axes, key=lambda a: abs(float(a @ v)))
        F = turn_left(P) * -1                                          # one of the two sides of the row
        s = unit(fd) if fd is not None else None
        if s is None or abs(float(F @ s)) < 0.5:                       # side entrance: the street decides
            s = street_dir(f, streets)
        if s is not None and float(F @ s) < 0:
            F = -F
        return F, turn_left(F)
    if fd is None:
        s = street_dir(f, streets)
        fd = float(np.degrees(np.arctan2(s[0], s[1]))) if s is not None else f["axis_deg"] + 90
    return frame(fd, f["axis_deg"])


def extents(xy, F, P):
    """(centre, facade width, depth) of points along P / F (1 / 99 % so a stray vertex does not count)"""
    p, d = xy @ P, xy @ F
    p0, p1 = np.percentile(p, [1, 99]) if len(p) > 20 else (p.min(), p.max())
    d0, d1 = np.percentile(d, [1, 99]) if len(d) > 20 else (d.min(), d.max())
    c = P * (p0 + p1) / 2 + F * (d0 + d1) / 2
    return c, float(p1 - p0), float(d1 - d0)


def coll(name, parent=None, hide=False):
    c = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    par = parent or bpy.context.scene.collection
    if c.name not in [x.name for x in par.children]:
        par.children.link(c)
    if hide:
        c.hide_viewport = True
        c.hide_render = True
    return c


def import_model(glb, into, name):
    """GLB -> ONE mesh object (parts joined, transforms applied), in the model's own frame"""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        into.objects.link(o)
    meshes = [o for o in new if o.type == 'MESH']
    for o in meshes:                                                   # world matrix into the mesh, parents away
        mw = o.matrix_world.copy()
        o.parent = None
        o.data.transform(mw)
        o.matrix_world = Matrix.Identity(4)
    for o in new:
        if o.type != 'MESH':
            bpy.data.objects.remove(o, do_unlink=True)
    if not meshes:
        return None
    if len(meshes) > 1:
        with bpy.context.temp_override(active_object=meshes[0], selected_editable_objects=meshes,
                                       selected_objects=meshes):
            bpy.ops.object.join()
    obj = meshes[0]
    obj.name = obj.data.name = name
    return obj


def verts(obj):
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def block_mesh(name, items, E0, N0, H0, into):
    """plain blocks: each outline straight up to its height (one object for all)"""
    bm = bmesh.new()
    for ring, z0, ht in items:
        pts = [(x - E0, y - N0) for x, y in ring[:-1]]
        if len(pts) < 3:
            continue
        a = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
        if a < 0:
            pts = pts[::-1]
        bot = [bm.verts.new((x, y, z0)) for x, y in pts]
        top = [bm.verts.new((x, y, z0 + ht)) for x, y in pts]
        try:
            bm.faces.new(top)
            bm.faces.new(bot[::-1])
        except ValueError:
            pass
        for i in range(len(pts)):
            j = (i + 1) % len(pts)
            try:
                bm.faces.new((bot[i], bot[j], top[j], top[i]))
            except ValueError:
                pass
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    mat = bpy.data.materials.get("mapgen_block") or bpy.data.materials.new("mapgen_block")
    mat.diffuse_color = BLOCK_COLOUR
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    into.objects.link(ob)
    return ob


def outline_mesh(name, items, E0, N0, into):
    vs, es = [], []
    for ring, z in items:
        k = len(vs)
        pts = ring[:-1]
        vs += [(x - E0, y - N0, z + 0.05) for x, y in pts]
        es += [(k + i, k + (i + 1) % len(pts)) for i in range(len(pts))]
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, es, [])
    ob = bpy.data.objects.new(name, me)
    ob.hide_render = True
    into.objects.link(ob)
    return ob


def build_garages(items, placements, models, unique_colours, by, cen, origin, into, seed):
    """garages / carports / sheds in their LoD2 shape (garages.py), coloured like the house they stand against"""
    import garages
    import describe
    E0, N0, H0 = origin
    model_cols = {m["name"]: m.get("colours") for ms in models.values() for m in ms}
    house_cols = {p["osm"]: model_cols.get(p.get("model")) for p in placements if p.get("kind") == "library"}
    house_cols.update({k: v for k, v in unique_colours.items() if v})
    tiles = {}

    def lod2(f):
        """the LoD2 building under the outline's middle (smallest footprint that holds it)"""
        key = (int(f["cx"] // 1000), int(f["cy"] // 1000))
        if key not in tiles:
            try:
                tiles[key] = describe.lod2_compact(key[0], key[1], HERE / "areas" / "_lod2")
            except Exception as ex:                                      # noqa: BLE001  (no LoD2: boxes)
                log(f"  LoD2 tile {key}: {ex}")
                tiles[key] = []
        x, y = f["cx"], f["cy"]
        best = None
        for b in tiles[key]:
            for r in b["ground"]:
                xs, ys = [q[0] for q in r], [q[1] for q in r]
                if not (min(xs) <= x <= max(xs) and min(ys) <= y <= max(ys)):
                    continue
                P = np.array(r, float) - (x, y)                          # near 0: no float trouble
                if garages.inside(0.0, 0.0, P):
                    ar = abs(0.5 * float(P[:-1, 0] @ P[1:, 1] - P[1:, 0] @ P[:-1, 1]))
                    if best is None or ar < best[0]:
                        best = (ar, b)
        return best[1] if best else None
    out = []
    for f in items:
        b = lod2(f)
        ring = [tuple(q) for q in max(b["ground"], key=len)] if b and b.get("ground") else [tuple(q) for q in f["outer"][0]]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        shared, house = [], None
        for n in f.get("nbrs", []):
            g = by.get(n)
            if g is None or g["type"] == "G":
                continue
            house = house or (n if house_cols.get(n) else None)
            go = [np.array(q) for q in g["outer"][0]]
            for i in range(len(ring) - 1):
                mid = (np.array(ring[i]) + np.array(ring[i + 1])) / 2
                if min(garages.seg_dist(mid, go[k], go[k + 1]) for k in range(len(go) - 1)) < 0.4:
                    shared.append((ring[i], ring[i + 1]))
        sd = street_dir(f, cen["streets"])
        out.append({"osm": f["osm"], "kind": f["tags"].get("building", "garage"), "ring": ring,
                    "zg": b["zg"] if b else (f.get("z_ground") if f.get("z_ground") is not None else H0),
                    "height": f.get("h_top"), "roof_polys": b["roofs"] if b else None,
                    "door_dir": None if sd is None else [float(sd[0]), float(sd[1])], "shared": shared, "house": house})
    ob, rep = garages.build(out, origin, house_cols, into, seed)
    log(f"  garages / carports / sheds: {len(out)} ({rep['lod2_shape']} in their LoD2 shape, {rep['box']} as boxes; "
        f"roofs {rep['roofs']}), {rep['doors']} garage doors, {rep['side_doors']} side doors, {rep['windows']} "
        f"windows, {rep['gutters']} gutters, {rep['downpipes']} downpipes, {rep['carports']} carports on posts; "
        f"{rep['triangles']} triangles" + (f"; {rep['failed']} failed (left out)" if rep['failed'] else ""))


def build_procedural(items, placements, blocks, house_colours, cen, origin, into, seed):
    """every building in items built by house.py from its LoD2 parts (one object each, in the scene frame)"""
    import time
    import describe
    import house
    house.MASSING = MASSING                                            # (--massing; off: walls on the outline)
    if STEPS is not None:
        house.set_steps(STEPS)                                         # (--steps N)
    log(f"  massing: {'on (bays, rounded corners, set-back top storeys)' if MASSING else 'off - walls on the outline (--massing turns it on)'}")
    E0, N0, H0 = origin
    t0 = time.time()
    keys = sorted({(int(f["cx"] // 1000), int(f["cy"] // 1000)) for f in cen["buildings"]})
    lod2s, lod2_src = [], {}
    for e, n in keys:
        try:
            lod2s += describe.lod2_compact(e, n, HERE / "areas" / "_lod2")
            lod2_src.update(describe.lod2_sources(e, n, HERE / "areas" / "_lod2"))   # how each roof height was got
        except Exception as ex:                                          # noqa: BLE001  (no LoD2: OSM roofs)
            log(f"  LoD2 tile {e} {n}: {ex}")
    mesh = None
    try:
        import mesh_heights
        adir_ = HERE / "areas" / str(cen.get("area"))
        if not (adir_ / "mesh_top.npy").exists() and (adir_ / "_mesh_cache" / "index.json").exists():
            mesh_heights.write(adir_, log=log)
        mesh = mesh_heights.load(adir_)
    except Exception as ex:                                              # noqa: BLE001
        log(f"  mesh heights: not read ({ex})")
    n_un = sum(1 for v in lod2_src.values() if v and not set(v) & describe.LOD2_MEASURED)
    log(f"  heights: LoD2 roof heights not measured: {n_un} of {len(lod2_src)} in the tiles; NRW mesh "
        f"{'mesh_top.npy' if mesh is not None else 'none (python mesh_colours.py <area>, then mesh_heights.py)'}")
    mc = HERE / "areas" / str(cen.get("area")) / "mesh_colours.json"   # real colours measured on the NRW mesh
    measured = json.loads(mc.read_text(encoding="utf-8")) if mc.exists() and not MESH_OFF else None
    log(f"  colours: {'measured on the NRW mesh (' + mc.name + ')' if measured else 'palette by era (no mesh_colours.json)'}")
    wj_, rz_ = (HERE / "areas" / str(cen.get("area")) / n_ for n_ in ("mesh_walls.json", "mesh_roofs.npz"))   # (2026-12-22)
    walls = json.loads(wj_.read_text(encoding="utf-8")) if wj_.exists() and not MESH_OFF else None
    roofs3d = house.mesh_walls.Roofs(rz_) if rz_.exists() and not MESH_OFF else None
    fz_ = HERE / "areas" / str(cen.get("area")) / "mesh_facades.npz"  # how the big buildings' walls are made (mesh_facades.py)
    fac3d = house.mesh_facades.Facades(fz_) if fz_.exists() and not MESH_OFF else None
    log(f"  facades of big buildings on the 3D mesh: {fz_.name + f' ({len(fac3d.k)} buildings)' if fac3d is not None else 'none (python data/mesh_facades.py <area>)'}")
    log(f"  walls on the 3D mesh: {wj_.name + ' (' + str(len(walls['houses'])) + ' houses, every wall)' if walls else 'none - the run_<area>.bat makes it (data/mesh_walls.py)'}"
        f"{'; roof colours by part: ' + rz_.name if roofs3d is not None else ''}")
    pj_ = HERE / "areas" / str(cen.get("area")) / "dop_roofs.json"   # (2026-12-21) roofs on the aerial photo
    photo = json.loads(pj_.read_text(encoding="utf-8")) if pj_.exists() and not MESH_OFF else None
    log(f"  roofs on the aerial photo: {pj_.name + ' (' + str(sum(1 for r in photo['roofs'].values() if r.get('clear'))) + ' clear)' if photo else 'none - the run_<area>.bat makes it (data/dop_roofs.py); the NRW mesh measures the roofs'}")
    guide = None
    if MESH_GUIDE:
        try:
            import guide_parts
            guide = guide_parts.load(HERE / "areas" / str(cen.get("area")), cen)
        except Exception as ex:                                          # noqa: BLE001  (built from LoD2 / OSM alone)
            log(f"  mesh guide: not read ({ex})")
    log(f"  mesh guide: {'mesh_guide.json + mesh_dsm.npz (shapes read from the NRW 3D mesh: it comes first, then OSM, then LoD2)' if guide is not None else ('off (--no-mesh-guide)' if not MESH_GUIDE else 'none (python data/mesh_guide.py ' + str(cen.get('area')) + ')')}")
    res, tot = house.build_area(items, cen["buildings"], lod2s, origin, into, seed, cache=HERE / "areas" / "_zensus",
                                cen=cen, log=log, measured=measured, photo=photo, walls=walls, roofs=roofs3d, facades=fac3d, weathering=WEATHER, terrain=TERRAIN,
                                glass_cfg=GLASS_CFG, mesh=mesh, lod2_src=lod2_src, area_cfg=GLASS_CFG, guide=guide)
    for f in items:
        rec = {"osm": f["osm"], "type": f["type"], "group": f["group"],
               "street": " ".join(filter(None, (f["tags"].get("addr:street"), f["tags"].get("addr:housenumber"))))}
        r = res.get(f["osm"])
        if r is not None and r.get("absorbed_by"):                     # inside another house's LoD2 block
            placements.append(dict(rec, kind="absorbed", model=None, absorbed_by=r["absorbed_by"]))
            continue
        if r is None:                                                  # every part failed: a plain block
            z = (f["z_ground"] if f.get("z_ground") is not None else H0) - H0
            ht = min(max(f.get("h_top") or 6.0, 3.0), 60.0)
            blocks.append((f["outer"][0], z, ht))
            placements.append(dict(rec, kind="block", model=None, utm=[f["cx"], f["cy"], z + H0], height=round(ht, 2)))
            continue
        c = r["colours"]
        house_colours[f["osm"]] = (tuple(c["wall"]), tuple(c["roof"]))
        placements.append(dict(rec, kind="procedural", model=None, object=r["object"].name, utm=r["origin"],
                               rot_z_deg=0.0, scale=[1, 1, 1], mirror=False, style=c["style"],
                               colours={k: [round(x, 3) for x in v] for k, v in c.items()
                                        if isinstance(v, tuple) and len(v) == 3 and all(isinstance(x, float) for x in v)},
                               facade={k: c[k] for k in ("facade", "wall_kind", "roof_kind", "door", "canopy", "shutters", "terrace", "terrace_cover", "colour_source") if k in c},
                               lod2=r["lod2"], report=r["report"]))
    log(f"  procedural houses: {tot['buildings']} in {time.time() - t0:.0f} s ({tot['parts']} LoD2 parts, "
        f"{tot['synth']} without LoD2 - roof from OSM, {tot.get('absorbed', 0)} inside another house's LoD2 block (built "
        f"there), {tot['failed']} failed -> blocks, {tot['failed_parts']} parts "
        f"left out); {tot['windows']} windows, {tot['doors']} front doors, {tot['roof_windows']} roof windows, "
        f"{tot['balconies']} balconies, {tot.get('terraces', 0)} terraces ({tot.get('awnings', 0)} awnings, "
        f"{tot.get('glassroof', 0)} glass roofs, {tot.get('pergola', 0)} pergolas, {tot.get('screens', 0)} privacy screens), "
        f"{tot.get('dormers', 0)} dormers, {tot.get('pv_modules', 0)} solar modules, "
        f"{tot['chimneys']} chimneys, {tot['shops']} with shop windows; "
        f"{tot['hidden_walls']} party walls left out (inside the neighbour); {tot['triangles']:,} triangles; "
        f"{tot['lod2_without_osm']} LoD2 parts nearby have no OSM building (not built)")
    cs_w, cs_r = {}, {}                                                # (2026-12-21) where the colours came from
    for pl_ in placements:
        cs_ = ((pl_.get("facade") or {}).get("colour_source") or "") if pl_.get("kind") == "procedural" else ""
        if cs_.startswith("wall: "):
            w_, r_ = (cs_.split(";") + [""])[:2]
            cs_w[w_[6:].strip()] = cs_w.get(w_[6:].strip(), 0) + 1
            cs_r[r_.replace("roof:", "").strip()] = cs_r.get(r_.replace("roof:", "").strip(), 0) + 1
    log("  colours (walls: what covers most of the facade on the NRW 3D mesh, then OSM; roofs: aerial photo / 3D mesh, then OSM): walls " +
        ", ".join(f"{k} {v}" for k, v in sorted(cs_w.items(), key=lambda kv: -kv[1])) + "; roofs " +
        ", ".join(f"{k} {v}" for k, v in sorted(cs_r.items(), key=lambda kv: -kv[1])))
    sc_ = house.hp.STEP_COUNT                                          # (2026-12-21) entrance steps
    log(f"  entrance steps (at most {house.STEPS}, ground floor {house.Z0:.2f} m up"
        f"{'' if house.STEPS < 3 else ', handrails'}): " +
        ", ".join(f"{k} steps: {v}" for k, v in sorted((k, v) for k, v in sc_.items() if k != "slope")) +
        (f"; {sc_['slope']} doors on a slope got more" if sc_.get("slope") else ""))
    hf = tot.get("height_fixes", [])
    log(f"  heights: {len(hf)} buildings got heights LoD2 does not have (OSM building:part / NRW mesh):")
    for osm, note in hf[:40]:
        log(f"    {osm:<18} {note}")
    if guide is not None:
        gl, ch = tot.get("guide_list", []), guide.changes
        b_ = [ch[o]["off_before_m"] for o, _ in gl if o in ch]
        a_ = [ch[o]["off_after_m"] for o, _ in gl if o in ch]
        log(f"  mesh guide: {len(gl)} buildings shaped by the NRW 3D mesh" +
            (f" - their roofs were {sum(b_) / len(b_):.2f} m off the mesh on average, now {sum(a_) / len(a_):.2f} m" if b_ else "") +
            " (the others already fit it, or the mesh is not clear there):")
        for osm, note in gl:
            f = next((b for b in items if b["osm"] == osm), {})
            t = f.get("tags", {})
            nm = t.get("name") or " ".join(filter(None, (t.get("addr:street"), t.get("addr:housenumber"))))
            log(f"    changed {osm:<18} {ch[osm]['off_before_m']:.2f} -> {ch[osm]['off_after_m']:.2f} m  {nm + ': ' if nm else ''}{note[12:]}")
        nb_ = sum(1 for r in res.values() if "report" in r and r["report"].get("dormers_real"))
        log(f"  dormers: {tot.get('dormers_real', 0)} built where the NRW 3D model shows them, on {nb_} buildings "
            f"({guide.dstat['dormers']} found; {tot.get('dormers_no_room', 0)} did not fit their roof); {guide.dstat['roofs'] - guide.dstat['with']} roofs "
            f"it shows without any stay plain; where the model is not clear: at random, as before")
    chk = tot.get("lod2_check", [])
    cpath = HERE / "areas" / str(cen.get("area")) / "lod2_check.json"
    cpath.write_text(json.dumps({"what": "LoD2 roof heights that were MEASURED (laser) but disagree with the NRW 3D mesh "
                                         "by > 4 m on > 25 % of the roof - not changed (the building may have changed "
                                         "since the scan, trees, a crane). area.json \"mesh_height\": [ids] takes the "
                                         "mesh's height for them, \"no_mesh_height\": [ids] never",
                                 "buildings": sorted(chk, key=lambda c: -max(c["share_higher"], c["share_lower"]))},
                                indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"  heights: {len(chk)} measured LoD2 heights disagree with the mesh -> {cpath.name} (not changed)")
    gls = tot.get("glass_list", [])
    log(f"  glass: {len(gls)} buildings with glass curtain walls ({tot.get('glass_walls', 0)} walls) - check them on "
        f"photos; area.json \"glass\" / \"not_glass\" corrects them (glass.py)")
    for osm, why, nw in gls:
        f = next((b for b in items if b["osm"] == osm), {})
        t = f.get("tags", {})
        nm = t.get("name") or " ".join(filter(None, (t.get("addr:street"), t.get("addr:housenumber"))))
        log(f"    {osm:<18} {why:<34} {nw:>3} walls  {nm}")
    bl = tot.get("big_list", [])
    from collections import Counter
    cnt = Counter(s_ for _, st_, _ in bl for s_ in st_.split("+"))
    log(f"  big buildings: {len(bl)} with a big-building facade ({', '.join(f'{k} {v}' for k, v in cnt.most_common())}), "
        f"{tot.get('facade_windows', 0):,} windows in the texture, {tot.get('fins', 0)} fins; roofs: "
        f"{tot.get('roof_units', 0)} air-handling units, {tot.get('roof_housing', 0)} lift housings, "
        f"{tot.get('pv_rows', 0)} solar rows, {tot.get('green_roof', 0)} green roofs (bigfacade.py; area.json "
        f"\"facade\" / \"not_big\" sets them)")
    for osm, st_, nw in bl[:60]:
        f = next((b for b in items if b["osm"] == osm), {})
        t = f.get("tags", {})
        nm = t.get("name") or " ".join(filter(None, (t.get("addr:street"), t.get("addr:housenumber"))))
        log(f"    {osm:<18} {(f.get('use') or {}).get('kind', ''):<17} {st_:<22} {nw:>3} walls  {nm}")


def debug_layers_find(lc, coll_):
    """the view layer's entry of a collection"""
    if lc.collection == coll_:
        yield lc
    for ch in lc.children:
        yield from debug_layers_find(ch, coll_)


def build_debug_layers(cen, adir, origin, c_l2, c_osm):
    """the layers "2 LoD2 only" and "3 OSM only" (procedural/debug_layers.py): where a wrong building comes from"""
    try:
        import debug_layers
        import describe
        lod2s, lod2_src = [], {}
        for e, n in sorted({(int(f["cx"] // 1000), int(f["cy"] // 1000)) for f in cen["buildings"]}):
            try:
                lod2s += describe.lod2_compact(e, n, HERE / "areas" / "_lod2")
                lod2_src.update(describe.lod2_sources(e, n, HERE / "areas" / "_lod2"))
            except Exception as ex:                                      # noqa: BLE001
                log(f"  debug layers: LoD2 tile {e} {n}: {ex}")
        debug_layers.build(cen, adir, lod2s, lod2_src, origin, c_l2, c_osm, terrain=TERRAIN, log=log)
    except Exception as ex:                                              # noqa: BLE001  (the scene is still made)
        log(f"  debug layers: not made ({ex})")


def unique_model(f, uniques, bdir, suffix):
    """the TRELLIS model folder of a building: library.json "made", else any buildings\\<way_id>_* folder with
    <folder><suffix> and <folder>.json (mapgen_auto.py made it, maybe in another run) -> folder name or None"""
    nm = uniques.get(f["osm"], {}).get("made")
    cands = [nm] if nm else []
    cands += sorted(d.name for d in bdir.glob(f["osm"].replace("/", "_") + "_*") if d.is_dir())
    for c in cands:
        if c and (bdir / c / f"{c}{suffix}").is_file() and (bdir / c / f"{c}.json").is_file():
            return c
    return None


TERRAIN = None                                                         # terrain.Terrain of the area (dgm1.npy)
GLASS_CFG = None                                                       # area.json: "glass" / "not_glass" (glass.py)


def terrain_mesh(T, box, step, E0, N0, H0, into):
    """the terrain (NRW DGM1) as a grid surface over the area box, in the scene frame - to see where a building
    stands too high or too low; in its own collection "terrain" (leave it out when you export for Unreal: the
    CARLA map has its own ground)"""
    e0, n0, e1, n1 = box
    xs = np.arange(e0, e1 + step * 0.5, step)
    ys = np.arange(n0, n1 + step * 0.5, step)
    X, Y = np.meshgrid(xs, ys)
    Z = T.z(X.ravel(), Y.ravel()).reshape(X.shape)
    nx, ny = len(xs), len(ys)
    verts = np.column_stack([X.ravel() - E0, Y.ravel() - N0, Z.ravel() - H0]).astype(np.float32)
    i = np.arange(nx * ny).reshape(ny, nx)
    quads = np.column_stack([i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()])
    me = bpy.data.meshes.new("terrain")
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(quads.size)
    me.loops.foreach_set("vertex_index", quads.ravel().astype(np.int32))
    me.polygons.add(len(quads))
    me.polygons.foreach_set("loop_start", (np.arange(len(quads)) * 4).astype(np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(quads), 4, np.int32))
    me.update(calc_edges=True)
    me.validate()
    m = bpy.data.materials.get("terrain_ground") or bpy.data.materials.new("terrain_ground")
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    bsdf = next((nd for nd in m.node_tree.nodes if nd.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.20, 0.21, 0.19, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.9
    m.diffuse_color = (0.20, 0.21, 0.19, 1.0)
    me.materials.append(m)
    ob = bpy.data.objects.new("terrain (DGM1, to check heights)", me)
    ob["kind"] = "terrain"
    into.objects.link(ob)
    return len(quads)


def fill_ground(cen, H0):
    """buildings without a LoD2 match have no measured ground height (census z_ground None); they used to stand at
    the area's median height H0 - metres too high or too low where the town slopes (inner ring: ground 105-133 m).
    Now: the lowest terrain around its outline (dgm1.npy, terrain.py), else the inverse-distance mean of the ground of
    the LoD2 buildings around (the 6 nearest within 60 m), else the census neighbours within 100 m, else H0. Sets f["z_ground"] (and f["z_ground_est"] = how) -> count"""
    import describe
    miss = [f for f in cen["buildings"] if f.get("z_ground") is None]
    if not miss:
        return 0
    pts = []
    for e, n in sorted({(int(f["cx"] // 1000), int(f["cy"] // 1000)) for f in miss}):
        try:
            for b in describe.lod2_compact(e, n, HERE / "areas" / "_lod2"):
                R = np.asarray(b["ground"][0], float)[:, :2] if b.get("ground") else None
                if R is not None and len(R) and b.get("zg") is not None:
                    pts.append((*R.mean(0), float(b["zg"])))
        except Exception as ex:                                          # noqa: BLE001
            log(f"  LoD2 tile {e} {n}: {ex}")
    P = np.asarray(pts, float).reshape(-1, 3)
    known = np.asarray([(f["cx"], f["cy"], f["z_ground"]) for f in cen["buildings"]
                        if f.get("z_ground") is not None], float).reshape(-1, 3)
    for f in miss:
        z, how = None, "median"
        if TERRAIN is not None and TERRAIN.covers(f["cx"], f["cy"]):  # the terrain: the lowest ground around it
            zt = TERRAIN.around(f["outer"][0])
            if np.isfinite(zt).all():
                f["z_ground"], f["z_ground_est"] = round(float(zt.min()), 2), "terrain"
                continue
        if len(P):
            d = np.hypot(P[:, 0] - f["cx"], P[:, 1] - f["cy"])
            k = np.argsort(d)[:6]
            k = k[d[k] < 60.0]
            if len(k):
                w = 1.0 / (d[k] + 2.0) ** 2
                z, how = float((w * P[k, 2]).sum() / w.sum()), "lod2 around"
        if z is None and len(known):
            d = np.hypot(known[:, 0] - f["cx"], known[:, 1] - f["cy"])
            if (d < 100).any():
                z, how = float(np.median(known[d < 100, 2])), "neighbours"
        f["z_ground"], f["z_ground_est"] = (round(z, 2) if z is not None else H0), how
    return len(miss)


def main():
    a = args()
    adir = HERE / "areas" / a["area"]
    bdir = a["buildings"] or (HERE / "buildings")
    cen, lib = read_json(adir / "census.json"), read_json(adir / "library.json")
    by = {f["osm"]: f for f in cen["buildings"]}
    ring = cen["utm"][:-1]
    E0 = sum(p[0] for p in ring) / len(ring)
    N0 = sum(p[1] for p in ring) / len(ring)
    zs = sorted(f["z_ground"] for f in cen["buildings"] if f.get("z_ground") is not None)
    H0 = zs[len(zs) // 2] if zs else 0.0
    sc = bpy.context.scene
    if not bpy.data.filepath:
        for n in ("Cube", "Light", "Camera"):
            ob = bpy.data.objects.get(n)
            if ob is not None:
                bpy.data.objects.remove(ob, do_unlink=True)
    sc["origin_utm32"] = [E0, N0]
    sc["origin_height_dhhn2016"] = H0
    sc["mapgen_area"] = a["area"]
    log(f"area {a['area']}: scene 0,0,0 = UTM32 {E0:.2f} E {N0:.2f} N, height {H0:.2f} m (X east, Y north, Z up)")
    global TERRAIN, GLASS_CFG
    aj = adir / "area.json"
    GLASS_CFG = read_json(aj) if aj.exists() else {}
    try:
        import terrain as terrain_mod
        TERRAIN = terrain_mod.load(adir)
    except Exception as ex:                                              # noqa: BLE001
        log(f"  terrain: not read ({ex})")
    if TERRAIN is not None:
        log(f"  terrain: {adir / 'dgm1.npy'} ({TERRAIN.w} x {TERRAIN.h} m) - ground floors on slopes at street level")
    else:
        log(f"  terrain: none (python terrain.py {a['area']} downloads it) - every house stands on its LoD2 ground")
    n_est = fill_ground(cen, H0)                                       # (after H0: the scene origin stays the same)
    if n_est:
        log(f"  ground height estimated for {n_est} buildings without LoD2 (terrain, else the LoD2 buildings around)")
    top = coll(f"area {a['area']}")
    c_fin = coll("1 final", top)                                       # what this script builds
    c_l2 = coll("2 LoD2 only", top) if a["debug_layers"] else None     # to compare with (debug_layers.py)
    c_osm = coll("3 OSM only", top) if a["debug_layers"] else None
    c_lib = coll("library (models)", top, hide=True)
    c_bld = coll("buildings", c_fin)
    c_uni = coll("unique", c_fin)
    c_blk = coll("blocks", c_fin)

    # ---- library models: import once, measure, snap their front
    suffix = ".glb" if a["full"] else "_lowpoly.glb"
    models, bad = {}, []
    for m in ([] if a["procedural"] else lib["models"]):
        nm = m.get("made")
        if not nm:
            log(f"  {m['model']}: not made yet - its buildings become blocks")
            continue
        glb = bdir / nm / f"{nm}{suffix}"
        js = bdir / nm / f"{nm}.json"
        if not glb.is_file() or not js.is_file():
            log(f"  {m['model']}: {glb.name} / json missing - its buildings become blocks")
            continue
        info = read_json(js)
        obj = import_model(glb, c_lib, f"model {m['model']} {nm}")
        if obj is None:
            continue
        V = verts(obj)
        hm = float(V[:, 2].max())
        band = V[(V[:, 2] > 0.5) & (V[:, 2] < min(3.0, 0.5 * hm))]
        if len(band) < 10:
            band = V[V[:, 2] > 0.3]
        src = by.get(m["source"])
        if src is not None:
            F, P = frame_for(src, by, cen["streets"])
        else:
            F, P = frame((info.get("front") or {}).get("bearing_deg") or 180.0,
                         (info.get("outline") or {}).get("long_side_bearing_deg") or 0.0)
        c, wm, dm = extents(band[:, :2], F, P)
        M = Matrix(((P[0], P[1], 0, -float(P @ c)), (-F[0], -F[1], 0, float(F @ c)), (0, 0, 1, 0), (0, 0, 0, 1)))
        # the real height of the source building (LoD2, else the NRW mesh): a model made too tall / low
        # (TRELLIS drew extra storeys, the height fit was refused) is brought to it first
        hs = (src or {}).get("h_top") or (info.get("nrw_mesh") or {}).get("height_m") or hm
        fix = hs / hm
        if abs(fix - 1) > 0.15:
            bad.append(f"{m['model']} ({m['source']}): model {hm:.1f} m high, the real building {hs:.1f} m")
        # closing walls (where the source house was cut at a shared wall, lowpoly_fix.py's report): on which side
        # of the facade they are, so they can be turned towards the neighbour instead of the street end of a row
        sides = set()
        rep = read_json_maybe(bdir / nm / "work" / "lowpoly" / "fix_report.json")
        for ob in (rep or {}).get("objects", []):
            for cw in ob.get("closing_walls", []):
                if cw.get("area_m2", 0) < 3 or "centre" not in cw:
                    continue
                v = np.array(cw["centre"][:2]) - c
                if abs(float(v @ P)) > abs(float(v @ F)):
                    sides.add(1 if float(v @ P) > 0 else -1)
        try:
            import garages
            cols = garages.model_colours(obj)
        except Exception as ex:                                          # noqa: BLE001
            cols = None
            log(f"  {m['model']}: colours not measured ({ex})")
        models.setdefault(m["type"], []).append({"model": m["model"], "name": nm, "obj": obj, "M": M, "w": wm,
                                                 "colours": cols,
                                                 "d": dm, "h": hm, "h_src": hs, "source": m["source"],
                                                 "closing": sides})
        log(f"  {m['model']:5} {nm}: facade {wm:.1f} m, depth {dm:.1f} m, height {hm:.1f} m "
            f"(real {hs:.1f} m), {len(obj.data.polygons)} faces")
    borrowed = dict(lib.get("borrowed") or {})

    def models_for(t):
        seen = set()
        while t not in models and t in borrowed and t not in seen:
            seen.add(t)
            t = borrowed[t]
        return models.get(t, [])

    # ---- rows: order along the row, every second house mirrored
    groups = {}
    for f in cen["buildings"]:
        groups.setdefault(f["group"], []).append(f)
    mirror = {}
    for g, mem in groups.items():
        if len(mem) > 1:
            F, P = frame_for(mem[0], by, cen["streets"])
            mem = sorted(mem, key=lambda f: f["cx"] * P[0] + f["cy"] * P[1])
            first = h(g, a["seed"]) & 1
            for i, f in enumerate(mem):
                mirror[f["osm"]] = bool((i + first) & 1)
        else:
            mirror[mem[0]["osm"]] = bool(h(g, a["seed"] + 7) & 1)

    placements, blocks, outlines, clamped, garage_items = [], [], [], [0, 0, 0], []
    unique_colours = {}
    turned = [0, 0]                                                    # cut side to the neighbour / nobody there
    uniques = {u["source"]: u for u in lib.get("uniques", [])}
    proc_items = []
    for f in cen["buildings"]:
        z = (f["z_ground"] if f.get("z_ground") is not None else H0) - H0
        outlines.append((f["outer"][0], z))
        t = f["type"]
        rec = {"osm": f["osm"], "type": t, "group": f["group"],
               "street": " ".join(filter(None, (f["tags"].get("addr:street"), f["tags"].get("addr:housenumber"))))}
        um = unique_model(f, uniques, bdir, suffix) if t == "U" else None
        if a["procedural"] and t != "G" and not (t == "U" and a["keep_unique"] and um):
            proc_items.append(f)                                       # (--keep-unique: a unique with a TRELLIS
            continue                                                   #  model gets it, the others procedural)
        if t == "U":
            nm = um
            glb = bdir / str(nm) / f"{nm}{suffix}" if nm else None
            if nm and glb.is_file():
                pl = read_json(bdir / nm / f"{nm}.json")["place"]
                obj = import_model(glb, c_uni, f"unique {nm}")
                try:
                    import garages
                    unique_colours[f["osm"]] = garages.model_colours(obj)
                except Exception:                                        # noqa: BLE001
                    pass
                root = bpy.data.objects.new(nm, None)
                root.empty_display_size = 3
                c_uni.objects.link(root)
                obj.parent = root
                E, N = pl["origin_utm32"][:2]
                Hh = pl.get("ground_height_dhhn2016") or (f.get("z_ground") or H0)
                root.location = (E - E0, N - N0, Hh - H0)
                root.rotation_euler = (0, 0, math.radians(-(pl.get("turn_deg_about_up") or 0)))
                placements.append(dict(rec, kind="unique", model=nm, utm=[E, N, Hh], rot_z_deg=-(pl.get("turn_deg_about_up") or 0),
                                       scale=[1, 1, 1], mirror=False))
                continue
            log(f"  unique {f['osm']} not made yet - block")
        if t == "G" and not a["boxes"]:
            garage_items.append(f)
            placements.append(dict(rec, kind="garage", model=None, utm=[f["cx"], f["cy"], z + H0],
                                   building=f["tags"].get("building")))
            continue
        ms = models_for(t) if t not in ("G", "U") else []
        if not ms:
            ht = f.get("h_top") or (2.6 if t == "G" else 3.0 * (int(float(f["tags"].get("building:levels", 2) or 2)) + 0.5))
            ht = min(max(ht, 2.2 if t == "G" else 3.0), 60.0)
            blocks.append((f["outer"][0], z, ht))
            placements.append(dict(rec, kind="block", model=None, utm=[f["cx"], f["cy"], z + H0], height=round(ht, 2)))
            continue
        m = ms[h(f["group"], a["seed"]) % len(ms)]
        F, P = frame_for(f, by, cen["streets"])
        xy = np.array(f["outer"][0][:-1], float) - np.array([E0, N0])
        c, wt, dt = extents(xy, F, P)
        row = t[0] == "A" and f.get("row_n", 1) > 1
        if not row:                                                    # a free-standing building: if the model
            F2 = P if (street_dir(f, cen["streets"]) is None                # fits far better turned by 90 deg
                       or float(P @ street_dir(f, cen["streets"])) >= 0) else -P  # (gable vs eaves front), turn it
            P2 = turn_left(F2)
            c2, wt2, dt2 = extents(xy, F2, P2)
            d1 = abs(math.log(wt / m["w"])) + abs(math.log(dt / m["d"]))
            d2 = abs(math.log(wt2 / m["w"])) + abs(math.log(dt2 / m["d"]))
            if d1 - d2 > 0.4:
                F, P, c, wt, dt = F2, P2, c2, wt2, dt2
        lo, hi = LIMITS["facade_row" if row else "facade"]
        raw = (wt / m["w"], dt / m["d"], (f.get("h_top") or m["h_src"]) / m["h_src"])
        sx = min(max(raw[0], lo), hi)
        sy = min(max(raw[1], LIMITS["depth"][0]), LIMITS["depth"][1])
        sz = min(max(raw[2], LIMITS["height"][0]), LIMITS["height"][1]) * m["h_src"] / m["h"]
        for k, (r, v) in enumerate(zip(raw, (sx, sy, sz * m["h"] / m["h_src"]))):
            if abs(r - v) > 1e-6:
                clamped[k] += 1
        mir = mirror.get(f["osm"], False)
        if len(m["closing"]) == 1:                                     # the cut side towards the neighbour
            nb = set()
            for n in f.get("nbrs", []):
                g = by.get(n)
                if g is None or g["type"] == "G":
                    continue
                d = np.array([g["cx"] - f["cx"], g["cy"] - f["cy"]])
                if abs(float(d @ P)) > abs(float(d @ F)):
                    nb.add(1 if float(d @ P) > 0 else -1)
            if len(nb) == 1:
                mir = next(iter(m["closing"])) != next(iter(nb))
                turned[0] += 1
            elif not nb:
                turned[1] += 1
        rot = math.atan2(P[1], P[0])
        root = bpy.data.objects.new(f"{f['osm'].replace('/', '_')} {m['model']}", None)
        root.empty_display_size = 1.5
        c_bld.objects.link(root)
        root.location = (float(c[0]), float(c[1]), z)
        root.rotation_euler = (0, 0, rot)
        root.scale = (-sx if mir else sx, sy, sz)
        ob = bpy.data.objects.new(f"{f['osm'].replace('/', '_')} {m['model']} mesh", m["obj"].data)
        c_bld.objects.link(ob)
        ob.parent = root
        ob.matrix_parent_inverse = Matrix.Identity(4)
        ob.matrix_basis = m["M"]
        root["osm"], root["model"], root["type"] = f["osm"], m["name"], t
        placements.append(dict(rec, kind="library", model=m["name"], library_model=m["model"],
                               utm=[float(c[0]) + E0, float(c[1]) + N0, z + H0], rot_z_deg=round(math.degrees(rot), 3),
                               front_deg=round(float(np.degrees(np.arctan2(F[0], F[1]))) % 360, 1),
                               scale=[round(sx, 4), round(sy, 4), round(sz, 4)], mirror=mir,
                               fit={"facade_m": round(wt, 2), "depth_m": round(dt, 2), "height_m": f.get("h_top")}))
        if f["osm"] == m["source"]:
            log(f"  check {m['model']} on its own building: facade x{sx:.2f}, depth x{sy:.2f}, height "
                f"x{sz * m['h'] / m['h_src']:.2f} (about 1 expected)")
    if proc_items:
        build_procedural(proc_items, placements, blocks, unique_colours, cen, (E0, N0, H0), c_bld, a["seed"])
    if blocks:
        block_mesh("blocks (no model yet)", blocks, E0, N0, H0, c_blk)
    if garage_items:
        build_garages(garage_items, placements, models, unique_colours, by, cen, (E0, N0, H0), c_blk, a["seed"])
    if a["debug_layers"]:
        build_debug_layers(cen, adir, (E0, N0, H0), c_l2, c_osm)
    if a["nrw_mesh"]:
        U_ = np.asarray(cen["utm"], float)
        try:
            import debug_layers
            import nrw_layer
            c_nrw = nrw_layer.add(adir, (*(U_.min(0) - 20.0), *(U_.max(0) + 20.0)), (E0, N0, H0), top, save=a["save"],
                                  refresh=a["nrw_refresh"], log=log)
            if c_nrw is not None:
                lc = next((l for l in debug_layers_find(bpy.context.view_layer.layer_collection, c_nrw)), None)
                if lc is not None:
                    lc.hide_viewport = True
        except Exception as ex:                                          # noqa: BLE001  (the scene is still made)
            log(f"  layer NRW 3D mesh: not made ({ex})")
    if a["outlines"]:
        outline_mesh("OSM outlines", outlines, E0, N0, coll("OSM outlines", top))
    if TERRAIN is not None and a["terrain"]:
        ring = np.asarray(cen["utm"], float)
        lo_, hi_ = ring.min(0) - 20.0, ring.max(0) + 20.0
        nq = terrain_mesh(TERRAIN, (lo_[0], lo_[1], hi_[0], hi_[1]), a["terrain_step"], E0, N0, H0, coll("terrain", top))
        log(f"  terrain surface: {nq:,} quads ({a['terrain_step']:g} m grid; --no-terrain leaves it out)")
    lib_models = {m["name"]: {"model": m["model"], "type": t, "to_model_frame": [list(r) for r in m["M"]],
                              "facade_m": round(m["w"], 2), "depth_m": round(m["d"], 2), "height_m": round(m["h"], 2),
                              "real_height_m": round(m["h_src"], 2)}
                  for t, ms in models.items() for m in ms}
    out = {"area": a["area"], "origin_utm32": [E0, N0], "origin_height_dhhn2016": H0,
           "frame": "X east, Y north, Z up, metres; library model: first to_model_frame (front -> -Y, facade along X, "
                    "centre 0), then scale (mirror = -x), then rot_z_deg about Z, then move to utm",
           "models": lib_models, "buildings": placements}
    pj = adir / ("placements_procedural.json" if a["procedural"] else "placements.json")
    pj.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    kinds = {}
    for p in placements:
        kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
    log(f"placed: {kinds.get('library', 0)} with library models, {kinds.get('procedural', 0)} procedural, "
        f"{kinds.get('unique', 0)} unique, {kinds.get('garage', 0)} garages / carports / sheds, "
        f"{kinds.get('block', 0)} plain blocks -> {pj}")
    log(f"  at a scale limit: facade {clamped[0]}, depth {clamped[1]}, height {clamped[2]} (the model is then a bit "
        f"off the outline / height)")
    log(f"  row houses: {turned[0]} with their cut (closing) wall turned to the neighbour; {turned[1]} stand alone with "
        f"it showing (it has the house's own wall texture after lowpoly_fix.py)")
    for b in bad:
        log(f"  WARNING model height: {b} - brought to the real height (storeys squeezed); better make it again: "
            f"python mapgen_area.py {a['area']} --exclude <way> , then --steps generate")
    for area in (bpy.context.screen.areas if bpy.context.screen else []):         # big scene: see it all
        if area.type == 'VIEW_3D':
            for sp in area.spaces:
                if sp.type == 'VIEW_3D':
                    sp.clip_end = 20000.0
                    sp.shading.type = 'MATERIAL'
            try:
                region = next(r for r in area.regions if r.type == 'WINDOW')
                with bpy.context.temp_override(area=area, region=region):
                    bpy.ops.view3d.view_all()
            except Exception:                                            # noqa: BLE001
                pass
    for scr in bpy.data.screens:                                       # Solid view: show each house's colours
        for ar in scr.areas:                                           # (the tint attribute; the materials are
            if ar.type == 'VIEW_3D':                                   # shared, so their own colour is plain grey)
                for sp in ar.spaces:
                    if sp.type == 'VIEW_3D':
                        sp.shading.color_type = 'VERTEX'
                        sp.clip_end = max(sp.clip_end, 20000.0)
    if a["save"]:
        bpy.ops.wm.save_as_mainfile(filepath=str(a["save"].resolve()))
        log(f"saved {a['save']}")
    elif bpy.app.background:
        log("(background run without --save: nothing kept)")


main()
