r"""
nrw_layer.py - the NRW 3D mesh (Geobasis NRW, the model www.dz.nrw.de shows) as a layer in the area scene (2026-12-22):
geometry only, no texture, at the same place as the houses, to compare with. Used by place_area.py.

The mesh is big (InnerRing: 6 million triangles), so it is made once into areas\\<area>\\nrw_mesh.blend and LINKED into the
scene: the scene file stays small and saving it stays fast. Keep nrw_mesh.blend beside the scene file. To edit or export
it: open nrw_mesh.blend itself, or Object > Library Override / Make Local. --nrw-mesh-refresh makes it again.
Pieces: areas\\<area>\\_mesh_cache (mesh_colours.py downloads them). Data: Datenlizenz Deutschland - Zero - 2.0.
"""
import json
import struct
import time
from pathlib import Path

import bpy
import numpy as np

NAME = "4 NRW 3D mesh"


def _piece(path, centre):
    b = path.read_bytes()
    vc = struct.unpack_from("<I", b, 0)[0] // 3 * 3
    return np.frombuffer(b, "<f4", vc * 3, 8).reshape(-1, 3, 3).astype(np.float64) + np.asarray(centre, float)


def make(adir, box, origin, log=print):
    """areas/<area>/nrw_mesh.blend: one object per mesh piece, cut to box (x0, y0, x1, y1 UTM) -> path or None"""
    adir = Path(adir)
    idx = adir / "_mesh_cache" / "index.json"
    if not idx.exists():
        return None
    out, note = adir / "nrw_mesh.blend", adir / "nrw_mesh.json"
    key = {"box": [round(float(v), 1) for v in box], "origin": [round(float(v), 3) for v in origin], "v": 2}
    if out.exists() and note.exists() and json.loads(note.read_text())["key"] == key:
        return out
    t0 = time.time()
    E0, N0, H0 = origin
    col = bpy.data.collections.new(NAME)
    mat = bpy.data.materials.new("NRW 3D mesh")
    mat.diffuse_color = (0.55, 0.62, 0.70, 1.0)
    tris = verts = 0
    made = []
    for n in json.loads(idx.read_text())["nodes"]:
        r = n["mesh"]["geometry"]["resource"]
        p = adir / "_mesh_cache" / f"{r}.geo"
        if not p.exists():
            continue
        T = _piece(p, n["obb"]["center"])
        c = T.mean(1)
        T = T[(c[:, 0] > box[0]) & (c[:, 0] < box[2]) & (c[:, 1] > box[1]) & (c[:, 1] < box[3])]
        if not len(T):
            continue
        o = np.array([np.floor(T[..., 0].min()), np.floor(T[..., 1].min()), H0])
        V, inv = np.unique(np.round((T - o).reshape(-1, 3) * 1000).astype(np.int64), axis=0, return_inverse=True)   # welded (1 mm)
        F = inv.reshape(-1, 3)
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
        me = bpy.data.meshes.new(f"nrw {r}")
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", (V / 1000.0).astype(np.float32).ravel())
        me.loops.add(len(F) * 3)
        me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
        me.polygons.add(len(F))
        me.polygons.foreach_set("loop_start", np.arange(0, len(F) * 3, 3, dtype=np.int32))
        me.update(calc_edges=True)
        me.materials.append(mat)
        ob = bpy.data.objects.new(f"NRW mesh {r}", me)
        ob.location = (o[0] - E0, o[1] - N0, 0.0)
        col.objects.link(ob)
        made.append((ob, me))
        tris += len(F)
        verts += len(V)
    if not made:
        return None
    col.hide_render = True                                             # to look at, never in a render / the map
    bpy.data.libraries.write(str(out), {col}, compress=True)
    for ob, me in made:
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
    bpy.data.collections.remove(col)
    bpy.data.materials.remove(mat)
    note.write_text(json.dumps({"key": key, "pieces": len(made), "triangles": tris, "vertices": verts,
                                "source": "Geobasis NRW 3D-Mesh, geometry only; Datenlizenz Deutschland - Zero - 2.0"}, indent=1))
    log(f"  NRW 3D mesh: {len(made)} pieces, {tris:,} triangles -> {out.name} ({out.stat().st_size / 1e6:.0f} MB, "
        f"{time.time() - t0:.0f} s; made once)")
    return out


def add(adir, box, origin, parent, save=None, refresh=False, log=print):
    """the layer in the scene (linked), hidden by its eye icon -> the collection or None"""
    adir = Path(adir)
    if refresh:
        for n in ("nrw_mesh.blend", "nrw_mesh.json"):
            (adir / n).unlink(missing_ok=True)
    path = make(adir, box, origin, log)
    if path is None:
        log(f"  layer {NAME}: none (python mesh_colours.py {adir.name} downloads the mesh)")
        return None
    with bpy.data.libraries.load(str(path), link=True) as (src, dst):
        dst.collections = [c for c in src.collections if c == NAME]
    col = dst.collections[0]
    parent.children.link(col)
    if save is not None:                                               # beside the scene: a relative path
        for lib in bpy.data.libraries:
            if Path(bpy.path.abspath(lib.filepath)).name == path.name and Path(save).resolve().parent == adir.resolve():
                lib.filepath = "//" + path.name
    info = json.loads((adir / "nrw_mesh.json").read_text())
    log(f"  layer {NAME}: {info['triangles']:,} triangles, geometry only (hidden: eye icon in the Outliner; linked from "
        f"{path.name})")
    return col
