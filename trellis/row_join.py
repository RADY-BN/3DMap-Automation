r"""
row_join.py - buildings that stand wall to wall (row houses, closed blocks): their TRELLIS models are made to meet
at the walls they share. Step "join" of mapgen_auto.py (after trellis + snap_turn, before the low poly); by hand,
from the Automation folder:

    "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b --factory-startup -P trellis\row_join.py -- 261526282 261526283 262040470 262040471
    python trellis\row_join.py way/261526282 way/261526283 way/262040470 way/262040471
    python trellis\row_join.py --all                    every building in buildings\ that shares a wall
    python trellis\row_join.py 261526283 --dry-run      only measure and print

    (Blender or Pillow is used to read the texture for the closing wall's colour; plain Python + numpy works too,
    the wall then gets the texel of a wall face next to the cut.)

First, per row house (a building with shared walls and a near-rectangular OSM outline): its size and place are set
from the outline, not from TRELLIS' fit onto the NRW cut-out (that fit fails on small row houses: coarse mesh,
cut-out open at the sides - Schillerstrasse 2026-11-24: 3 of 4 rejected, models 15-35 % too big). Its main outer
walls (median first surface seen from each side, 35-65 % of its height: porches, bays, annexes do not count) are
put onto the outline's sides, along and across, and its height onto the NRW cut-out's (--no-outline-fit: off).

Then per building and per wall it shares with a neighbour ("shared_walls" in work\building.json, written by
nrw_building.py; for older cut-outs worked out from work\osm.json - OSM outlines that touch):
  1. stretch   the model does not reach 5 cm past the wall: it is stretched along the wall's normal until it does;
               its far side stays where it is (at most --max-stretch)
  2. cut       whatever reaches past the wall is cut off, triangles across the line are split exactly on it - so the
               model's own side wall there (often with invented windows) is gone, nothing is left in that plane
  3. level     neighbours that are equally high in the NRW mesh (cut-out tops within --level-tol) get the same roof
               height: each model is scaled in height (from its ground) so its roof line at the seams is the row's
               average (or that of a neighbour made before) - straight roofs instead of a bend at every seam
  4. seam      the neighbour's model is there too: along the seam the roof line and the front / back walls are bent
               to meet (both halfway when both are in this run; only this one when the neighbour was made before),
               blended over --blend metres; where they differ by more than --max-seam the step is real and stays
  5. close     the cut is closed with a flat wall on the shared line, shaped like the model's end there
               (rowgeom.cap) and coloured with a texel of the building's own wall colour. Between two models it is
               hidden; where the neighbour is lower or not made (yet) it is the plain fire wall of a row house.

The model is changed in place, in its own frame (X east, Y up, -Z north, origin = middle of the OSM outline, Y 0 =
lowest ground at its walls); a turn from snap_turn.py is applied to the vertices. The TRELLIS original is kept as
work\trellis\<name>_before_join.glb, and every later run starts from it again (a fresh TRELLIS model replaces it).
Report: work\join.json per building (+ --report FILE for mapgen_auto.py).
"""
import argparse
import io
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]                         # the Automation folder (this script is in trellis)
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]   # (scripts in procedural\, data\, trellis\)
import rowgeom                                                        # noqa: E402

try:
    import bpy                                                        # inside Blender: textures can be read
except ImportError:
    bpy = None

PAST = 0.05             # m: every model is made to reach this far past a shared wall, then cut on it


def log(*a):
    print(*a, flush=True)


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(p, data):
    p = Path(p)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


# ----------------------------------------------------------------------------- GLB in / out

COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_glb(path):
    data = Path(path).read_bytes()
    magic, _, _ = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        raise ValueError(f"{path}: not a GLB")
    clen, _ = struct.unpack_from("<II", data, 12)
    j = json.loads(data[20:20 + clen].decode("utf-8"))
    rest = data[20 + clen:]
    binv = None
    if len(rest) >= 8:
        blen, btype = struct.unpack_from("<II", rest, 0)
        if btype == 0x004E4942:
            binv = memoryview(rest)[8:8 + blen]
    return j, binv


def accessor(j, binv, i):
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    dt = np.dtype(COMP[a["componentType"]])
    n, k = a["count"], NCOMP[a["type"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride") or dt.itemsize * k
    raw = np.frombuffer(binv, dtype=np.uint8, count=stride * (n - 1) + dt.itemsize * k, offset=off)
    if stride == dt.itemsize * k:
        out = raw.view(dt).reshape(n, k)
    else:
        out = np.lib.stride_tricks.as_strided(raw.view(dt), shape=(n, k), strides=(stride, dt.itemsize))
    if a.get("normalized") and dt != np.float32:
        out = out.astype(np.float64) / np.iinfo(dt).max
    return np.array(out, dtype=np.float64 if dt == np.float32 or a.get("normalized") else out.dtype)


def node_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    t = np.array(n.get("translation", [0, 0, 0]), float)
    x, y, z, w = n.get("rotation", [0, 0, 0, 1])
    s = np.array(n.get("scale", [1, 1, 1]), float)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R * s
    M[:3, 3] = t
    return M


def gl_to_plan(P):
    return np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)                 # glTF (X, Y up, -Z north) -> x east, y north, z up


def plan_to_gl(P):
    return np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1)


class Model:
    """the triangles of a GLB in the plan frame (node transforms applied), per primitive: V, N, UV, T, material"""

    def __init__(self, path):
        self.path = Path(path)
        self.j, self.binv = read_glb(path)
        j = self.j
        self.prims, self.root_extras, self.root_name, self.mesh_name = [], {}, None, None
        scene = j["scenes"][j.get("scene", 0)]

        def walk(i, parent):
            n = j["nodes"][i]
            M = parent @ node_matrix(n)
            if self.root_name is None:
                self.root_name, self.root_extras = n.get("name"), dict(n.get("extras", {}))
            if "mesh" in n:
                mesh = j["meshes"][n["mesh"]]
                self.mesh_name = self.mesh_name or mesh.get("name")
                for p in mesh["primitives"]:
                    if p.get("mode", 4) != 4 or "POSITION" not in p.get("attributes", {}):
                        continue
                    if "KHR_draco_mesh_compression" in p.get("extensions", {}):
                        raise ValueError(f"{path}: Draco-compressed GLB")
                    at = p["attributes"]
                    V = accessor(j, self.binv, at["POSITION"]) @ M[:3, :3].T + M[:3, 3]
                    N = None
                    if "NORMAL" in at:
                        N = accessor(j, self.binv, at["NORMAL"]) @ np.linalg.inv(M[:3, :3])
                        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
                        N = gl_to_plan(N)
                    UV = accessor(j, self.binv, at["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in at else None
                    idx = (accessor(j, self.binv, p["indices"]).reshape(-1) if "indices" in p
                           else np.arange(len(V))).astype(np.int64)
                    dropped = [k for k in at if k not in ("POSITION", "NORMAL", "TEXCOORD_0")]
                    self.prims.append(dict(V=gl_to_plan(V), N=N, UV=UV, T=idx.reshape(-1, 3),
                                           material=p.get("material"), dropped=dropped))
            for c in n.get("children", []):
                walk(c, M)

        for r in scene["nodes"]:
            walk(r, np.eye(4))
        if not self.prims:
            raise ValueError(f"{path}: no triangles")

    def all_V(self):
        return np.concatenate([p["V"] for p in self.prims])

    def triangles(self):
        Vs, Ts, base = [], [], 0
        for p in self.prims:
            Vs.append(p["V"])
            Ts.append(p["T"] + base)
            base += len(p["V"])
        return np.concatenate(Vs), np.concatenate(Ts)

    def n_tris(self):
        return sum(len(p["T"]) for p in self.prims)

    def image(self, prim):
        """base colour texture of a primitive as (h, w, 3) floats 0-1, row 0 = top (v = 0), or None"""
        mi = prim.get("material")
        if mi is None:
            return None
        try:
            ti = self.j["materials"][mi]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            im = self.j["images"][self.j["textures"][ti]["source"]]
            bv = self.j["bufferViews"][im["bufferView"]]
        except (KeyError, IndexError, TypeError):
            return None
        o = bv.get("byteOffset", 0)
        data = bytes(self.binv[o:o + bv["byteLength"]])
        try:
            from PIL import Image
            return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), np.float32) / 255.0
        except Exception:
            pass
        if bpy is None:
            return None
        suffix = ".png" if im.get("mimeType", "image/png") == "image/png" else ".jpg"
        fd, tmp = tempfile.mkstemp(suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            img = bpy.data.images.load(tmp)
            img.colorspace_settings.name = "sRGB"
            w, h = img.size
            px = np.empty(w * h * 4, np.float32)
            img.pixels.foreach_get(px)
            bpy.data.images.remove(img)
            return px.reshape(h, w, 4)[::-1, :, :3].copy()
        except Exception:
            return None
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass

    def save(self, path, extras):
        """write the primitives back (plan -> glTF frame), one node, images copied byte for byte"""
        j, binv = self.j, self.binv
        out, views, accs = bytearray(), [], []

        def add_view(data, target=None):
            while len(out) % 4:
                out.append(0)
            v = {"buffer": 0, "byteOffset": len(out), "byteLength": len(data)}
            if target:
                v["target"] = target
            out.extend(data)
            views.append(v)
            return len(views) - 1

        def add_acc(arr, ctype, typ, target=None, minmax=False):
            a = {"bufferView": add_view(arr.tobytes(), target), "componentType": ctype, "count": len(arr), "type": typ}
            if minmax:
                a["min"], a["max"] = arr.min(0).tolist(), arr.max(0).tolist()
            accs.append(a)
            return len(accs) - 1

        images = []
        override = getattr(self, "image_override", {})
        for ii, im in enumerate(j.get("images", [])):
            im = dict(im)
            if ii in override:                                        # recoloured (house_types.recolour)
                im["bufferView"] = add_view(override[ii])
                im["mimeType"] = "image/png"
                im.pop("uri", None)
            elif "bufferView" in im:
                bv = j["bufferViews"][im["bufferView"]]
                o = bv.get("byteOffset", 0)
                im["bufferView"] = add_view(bytes(binv[o:o + bv["byteLength"]]))
            images.append(im)
        prims = []
        for p in self.prims:
            at = {"POSITION": add_acc(plan_to_gl(p["V"]).astype("<f4"), 5126, "VEC3", 34962, True)}
            if p["N"] is not None:
                at["NORMAL"] = add_acc(plan_to_gl(p["N"]).astype("<f4"), 5126, "VEC3", 34962)
            if p["UV"] is not None:
                at["TEXCOORD_0"] = add_acc(p["UV"].astype("<f4"), 5126, "VEC2", 34962)
            pr = {"attributes": at, "indices": add_acc(p["T"].astype("<u4").reshape(-1), 5125, "SCALAR", 34963), "mode": 4}
            if p.get("material") is not None:
                pr["material"] = p["material"]
            prims.append(pr)
        g = {k: j[k] for k in ("asset", "materials", "textures", "samplers", "extensionsUsed", "extensionsRequired")
             if k in j}
        g["asset"] = dict(g.get("asset", {"version": "2.0"}))
        g["images"] = images
        if not images:
            g.pop("images")
        g.update(scene=0, scenes=[{"nodes": [0]}],
                 nodes=[{"name": self.root_name or "geometry_0", "mesh": 0, "extras": extras}],
                 meshes=[{"name": self.mesh_name or "geometry_0", "primitives": prims}],
                 accessors=accs, bufferViews=views, buffers=[{"byteLength": len(out)}])
        js = json.dumps(g, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        js += b" " * (-len(js) % 4)
        out += b"\0" * (-len(out) % 4)
        tmp = Path(str(path) + ".part")
        with open(tmp, "wb") as fh:
            fh.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(out)))
            fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
            fh.write(struct.pack("<II", len(out), 0x004E4942) + out)
        try:
            os.replace(tmp, path)
        except PermissionError:                                       # Windows: the file is open somewhere
            shutil.copyfile(tmp, path)
            try:
                os.remove(tmp)
            except OSError:
                pass


# ----------------------------------------------------------------------------- one building

class Building:
    def __init__(self, root, name):
        self.name, self.dir = name, root / name
        self.work = self.dir / "work"
        self.model_path = self.dir / f"{name}.glb"
        self.backup = self.work / "trellis" / f"{name}_before_join.glb"
        self.info = read_json(self.work / "building.json") or {}
        o = self.info.get("osm", {})
        self.key = f"{o.get('type')}/{o.get('id')}" if o else None
        pl = self.info.get("place") or (read_json(self.dir / f"{name}.json") or {}).get("place") or {}
        self.E, self.N = pl.get("origin_utm32", [0.0, 0.0])
        self.H = float(pl.get("ground_height_dhhn2016", 0.0))
        self.walls = self.info.get("shared_walls")
        self.walls_from = "building.json"
        if self.walls is None:
            self.walls, self.walls_from = self.walls_from_osm(), "osm.json"
        self.model = None
        self.off = np.zeros(3)

    def walls_from_osm(self):
        osm = read_json(self.work / "osm.json") or {}
        outer = [np.asarray(r, float) for r in (self.info.get("outline") or {}).get("outer_m", [])]
        if not outer:
            return []
        nbs = []
        for e in osm.get("elements", []):
            if "building" not in e.get("tags", {}) or e["type"] == "node" or f"{e['type']}/{e['id']}" == self.key:
                continue
            rings = []
            if e["type"] == "way" and e.get("geometry"):
                rings.append(e["geometry"])
            for m in e.get("members", []):
                if m.get("role") in ("outer", "outline", "", None) and m.get("geometry"):
                    rings.append(m["geometry"])
            for g in rings:
                r = np.array([rowgeom.to_utm32(q["lat"], q["lon"]) for q in g]) - [self.E, self.N]
                if len(r) >= 3 and not np.allclose(r[0], r[-1]):
                    r = np.vstack([r, r[:1]])
                if len(r) >= 4:
                    nbs.append((f"{e['type']}/{e['id']}", r))
        return rowgeom.shared_walls(outer, nbs)

    def source(self):
        """the model to start from: the TRELLIS original (a joined model is never joined again)"""
        if not self.model_path.is_file():
            return None, "no model yet"
        try:
            j, _ = read_glb(self.model_path)
        except ValueError as ex:
            return None, str(ex)
        joined = any("row_join" in (n.get("extras") or {}) for n in j.get("nodes", []))
        if joined:
            if self.backup.is_file():
                return self.backup, "the TRELLIS original kept before the last join"
            return None, "the model was joined before and its original is gone - make it again (--redo trellis)"
        return self.model_path, "the model from TRELLIS"

    def z_range(self):
        V = self.model.all_V()
        top = float(np.percentile(V[:, 2], 99.8)) - self.off[2]
        return top


def shifted(w, off):
    return rowgeom.moved(w, float(off[0]), float(off[1]))


def opposite(w):
    """the same line, normal the other way (the neighbour's side), same along-coordinate"""
    v = dict(w)
    v["n"] = [-w["n"][0], -w["n"][1]]
    return v


# ----------------------------------------------------------------------------- the steps

def cut_all(b, walls, ext):
    n = 0
    for p in b.model.prims:
        for w in walls:
            attrs = [x for x in (p["UV"], p["N"]) if x is not None]
            V, T, attrs, k = rowgeom.clip_mesh(p["V"], p["T"], attrs, w, ext)
            n += k
            if k:
                i = 0
                if p["UV"] is not None:
                    p["UV"] = attrs[i]
                    i += 1
                if p["N"] is not None:
                    p["N"] = attrs[i]
                    p["N"] /= np.maximum(np.linalg.norm(p["N"], axis=1, keepdims=True), 1e-12)
                p["V"], p["T"] = V, T
        V, T, attrs = rowgeom.compact(p["V"], p["T"], [x for x in (p["UV"], p["N"]) if x is not None])
        i = 0
        if p["UV"] is not None:
            p["UV"] = attrs[i]
            i += 1
        if p["N"] is not None:
            p["N"] = attrs[i]
        p["V"], p["T"] = V, T
    return n


KEEP_SIDE = 0.25        # a building higher than its neighbour (> 1 m) along this share of the wall keeps its side


def keeps_side(w, share=None):
    """this building rises above the neighbour along this wall (nrw_building.py: rises_above): its own side shows
    above the neighbour, so it is only stretched to touch - not cut, not closed with a plain wall"""
    return (w.get("rises_above") or 0.0) >= (KEEP_SIDE if share is None else share)


def band_top(w, top):
    """the height both buildings stand at this wall: where the side is measured"""
    nb = w.get("neighbour_top_max_m")
    return min(top, nb) if nb and nb > 2.0 else top


def stretch_building(b, w, limit, top):
    """one affine stretch along the wall's normal for all primitives (measured on all of them, between 15 and 85 %
    of the height both buildings stand at this wall)"""
    allV = b.model.all_V()
    z0 = b.off[2]
    h = band_top(w, top)
    V2, _, (k, r) = rowgeom.stretch(allV, None, w, limit, z0 + 0.15 * h, z0 + 0.85 * h, PAST)
    if k == 1.0:
        return k, r
    a, e, n, L = rowgeom.frame(w)
    d = (allV[:, :2] - a) @ n
    far = float(np.percentile(d, 0.5))
    n3 = np.array([n[0], n[1], 0.0])
    for p in b.model.prims:
        dp = (p["V"][:, :2] - a) @ n
        p["V"] = p["V"].copy()
        p["V"][:, :2] += np.outer((far + (dp - far) * k) - dp, n)
        if p["N"] is not None:
            p["N"] = p["N"] - np.outer((p["N"] @ n3) * (1.0 - 1.0 / k), n3)
            p["N"] /= np.maximum(np.linalg.norm(p["N"], axis=1, keepdims=True), 1e-12)
    return k, r


def smooth_bins(x, k=2):
    y = x.copy()
    for i in range(len(x)):
        win = x[max(0, i - k):i + k + 1]
        win = win[~np.isnan(win)]
        y[i] = np.median(win) if len(win) else np.nan
    return y


def bend(b, w, prof, dz, ds_front, ds_back, blend):
    """move b's vertices near the wall: heights by dz (per bin of prof, scaled from 0 at the ground to all at the
    top) and along the wall by ds (front end / back end, in between linear), fading out over blend metres"""
    a, e, n, L = rowgeom.frame(w)
    ok = ~np.isnan(dz)
    okt = ~np.isnan(prof["top"])
    if ok.sum() < 2 and abs(ds_front) < 1e-4 and abs(ds_back) < 1e-4:
        return 0
    moved = 0
    for p in b.model.prims:
        V = p["V"]
        d = (V[:, :2] - a) @ n
        s = (V[:, :2] - a) @ e
        m = (d > -blend) & (d < 0.05) & (s > -2.0) & (s < L + 2.0)
        if not m.any():
            continue
        wt = rowgeom.blend_weight(np.minimum(d[m], 0.0), blend)
        V = V.copy()
        if ok.sum() >= 2:
            dzv = np.interp(s[m], prof["s"][ok], dz[ok])
            topv = np.interp(s[m], prof["s"][okt], prof["top"][okt])
            frac = np.clip((V[m, 2] - b.off[2]) / np.maximum(topv - b.off[2], 0.5), 0.0, 1.0)
            V[m, 2] += wt * dzv * frac
        span = max(prof["back"] - prof["front"], 1e-3)
        dsv = ds_front + (ds_back - ds_front) * np.clip((s[m] - prof["front"]) / span, 0.0, 1.0)
        V[m, :2] += np.outer(wt * dsv, e)
        p["V"] = V
        moved += int(m.sum())
    return moved


def _wquant(x, wt, q):
    """weighted quantile (q 0-1) of x"""
    o = np.argsort(x)
    c = np.cumsum(wt[o])
    return x[o][min(int(np.searchsorted(c, q * c[-1])), len(x) - 1)]


def wall_texel(b, prim, top, side_walls=()):
    """uv of a texel in the building's own wall colour (and that colour), for the closing wall. Measured on the
    facades by their area (a low poly has many small faces at the foot): above the plinth, and not on the sides
    that are shared (side_walls) - those are cut away or are the generator's guess"""
    V, T, UV = prim["V"], prim["T"], prim["UV"]
    if UV is None:
        return None, None
    P = V[T]
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area = np.linalg.norm(fn, axis=1) / 2
    nz = np.abs(fn[:, 2]) / np.maximum(2 * area, 1e-12)
    zc = P[:, :, 2].mean(1) - b.off[2]
    sel = (nz < 0.3) & (zc > max(0.3, 0.2 * top)) & (zc < 0.7 * top) & (area > 1e-6)
    for w in side_walls:
        _, _, n, _ = rowgeom.frame(w)
        sel &= np.abs(fn[:, :2] @ n) / np.maximum(2 * area, 1e-12) < 0.7
    walls = np.flatnonzero(sel)
    if len(walls) < 10:
        walls = np.flatnonzero((nz < 0.3) & (zc > 0.3) & (zc < 0.7 * top) & (area > 1e-6))
    if len(walls) < 10:
        walls = np.flatnonzero(area > 1e-6)
    uvc = UV[T[walls]].mean(1)
    img = b.model.image(prim)
    if img is None:                                                   # no reader: the biggest wall face's texel
        k = walls[np.argsort(area[walls])[-1]]
        return UV[T[k]].mean(0), None
    h, w_ = img.shape[:2]
    pix = lambda uv: img[np.clip((uv[:, 1] % 1.0 * h).astype(int), 0, h - 1),
                         np.clip((uv[:, 0] % 1.0 * w_).astype(int), 0, w_ - 1)]
    col = pix(uvc)
    lum = col @ np.array([0.2126, 0.7152, 0.0722])
    wa = area[walls]
    bright = lum >= _wquant(lum, wa, 0.4)                             # windows / shadows are the dark part
    target = np.array([_wquant(col[bright, c], wa[bright], 0.5) for c in range(3)])
    dist = np.linalg.norm(col - target, axis=1)
    corners = np.stack([pix(UV[T[walls, i]]) for i in range(3)], 1)   # all three corners near it too: a flat patch
    flat = np.linalg.norm(corners - target, axis=2).max(1) < 0.06
    cand = np.flatnonzero(flat) if flat.any() else np.argsort(dist)[:max(1, len(dist) // 100)]
    k = cand[np.argmax(area[walls[cand]])] if flat.any() else cand[np.argmin(dist[cand])]
    return uvc[k], target


def add_cap(b, w, ext, top, texel_cache):
    """flat wall on the shared line, added to the primitive with the most triangles"""
    V, T = b.model.triangles()
    c = rowgeom.cap(V, T, w, ext, depth=0.5, cell=0.02, close=3)
    if c is None:
        return 0, 0.0
    cv, ct = c
    prim = max(b.model.prims, key=lambda p: len(p["T"]))
    if "texel" not in texel_cache:
        texel_cache["texel"], texel_cache["colour"] = wall_texel(b, prim, top, getattr(b, "cw", ()))
    uv = texel_cache["texel"]
    base = len(prim["V"])
    prim["V"] = np.concatenate([prim["V"], cv])
    prim["T"] = np.concatenate([prim["T"], ct + base])
    if prim["UV"] is not None:
        prim["UV"] = np.concatenate([prim["UV"], np.tile(uv if uv is not None else [0.0, 0.0], (len(cv), 1))])
    if prim["N"] is not None:
        a, e, n, L = rowgeom.frame(w)
        prim["N"] = np.concatenate([prim["N"], np.tile([n[0], n[1], 0.0], (len(cv), 1))])
    P = cv[ct]
    area = float(np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum() / 2)
    return len(ct), area


def put_source(b, src_b, src_path, mirror, row_dir):
    """b gets the model of another building (src_b, file src_path): turned so its front faces b's front (and its
    walls run like b's outline), mirrored left / right if asked, put at b's place. Returns the turn in degrees."""
    m = Model(src_path)
    f_s = (src_b.info.get("front") or {}).get("bearing_deg")
    f_t = (b.info.get("front") or {}).get("bearing_deg")
    a_s = (src_b.info.get("outline") or {}).get("long_side_bearing_deg")
    a_t = (b.info.get("outline") or {}).get("long_side_bearing_deg")
    turn = 0.0
    if a_s is not None and a_t is not None:
        base = (a_t - a_s + 90) % 180 - 90                            # walls parallel ...
        cands = [base + 90 * k for k in range(4)]
        if f_s is not None and f_t is not None:                       # ... and the front to the front
            turn = min(cands, key=lambda c: abs((f_s + c - f_t + 180) % 360 - 180))
        else:
            turn = base
    elif f_s is not None and f_t is not None:
        turn = (f_t - f_s + 180) % 360 - 180
    th = -math.radians(turn)                                          # compass clockwise -> maths angle
    R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1.0]])
    front = math.radians(f_t) if f_t is not None else None
    if front is not None:
        side = np.array([math.cos(front), -math.sin(front), 0.0])     # along the facade
    elif row_dir is not None:
        side = np.array([row_dir[0], row_dir[1], 0.0])
    else:
        side = np.array([1.0, 0.0, 0.0])
    for p in m.prims:
        W = p["V"] @ R.T                                              # the source's own frame -> turned
        N = p["N"] @ R.T if p["N"] is not None else None
        if mirror:
            c = float(np.median(W @ side))
            W = W - np.outer(2 * (W @ side - c), side)
            if N is not None:
                N = N - np.outer(2 * (N @ side), side)
            p["T"] = p["T"][:, [0, 2, 1]]
        p["V"], p["N"] = W + b.off, N
    m.root_extras = {}
    b.model = m
    b.top = b.z_range()
    b.tris_before = m.n_tris()
    b.rep["triangles_before"] = b.tris_before
    return round(float(turn), 1)


def fit_outline(b, min_rect):
    """put the model's main outer walls onto the OSM outline's rectangle (along and across) and its top onto the
    NRW cut-out's height: one scale + shift per axis. Returns what was done (dict) or why not (str)."""
    try:                                                              # fit_place.py fitted it already (any outline,
        j, _ = read_glb(b.src)                                        # height from the NRW mesh inside its own
        fp = [(n.get("extras") or {}).get("fit_place") for n in j.get("nodes", [])]   # outline, not the cut-out's)
        if any(isinstance(f, dict) and f.get("fit") for f in fp):
            return "not fitted: fit_place.py already fitted it onto the OSM outline"
    except (OSError, ValueError, AttributeError):
        pass
    ol = b.info.get("outline") or {}
    rings = ol.get("outer_m") or []
    if len(rings) != 1 or ol.get("inner_m"):
        return "not fitted: outline is not one ring"
    ring = np.asarray(rings[0], float)
    x, y = ring[:, 0], ring[:, 1]
    area = abs(float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))) / 2
    ax = math.radians(float(ol.get("long_side_bearing_deg", 0.0)))
    u = np.array([math.sin(ax), math.cos(ax)])
    v = np.array([-u[1], u[0]])
    U0, U1 = float((ring @ u).min()), float((ring @ u).max())
    V0, V1 = float((ring @ v).min()), float((ring @ v).max())
    rect = area / max((U1 - U0) * (V1 - V0), 1e-9)
    if rect < min_rect:
        return f"not fitted: outline not rectangular enough ({rect:.2f} of its rectangle)"
    off = b.off
    V = b.model.all_V() - off
    top = float(np.percentile(V[:, 2], 99.5))
    H = float((b.info.get("mesh") or {}).get("height_m") or 0.0)
    pu = rowgeom.outer_planes(V, u, 0.35 * top, 0.65 * top)
    pv = rowgeom.outer_planes(V, v, 0.35 * top, 0.65 * top)
    res, maps = {}, []
    for name, (lo, hi), (T0, T1), axis in (("along", pu, (U0, U1), u), ("across", pv, (V0, V1), v)):
        if lo is None or hi - lo < 1.0:
            res[name] = "no walls found"
            continue
        k = (T1 - T0) / (hi - lo)
        if not 0.6 <= k <= 1.6:
            res[name] = f"not fitted: would need x{k:.2f}"
            continue
        maps.append((axis, lo, T0, k))
        res[name] = dict(walls_m=[round(lo, 2), round(hi, 2)], outline_m=[round(T0, 2), round(T1, 2)], factor=round(k, 4))
    kz = H / top if H > 1.0 and top > 1.0 else 1.0
    if not 0.6 <= kz <= 1.6:
        res["height"] = f"not fitted: would need x{kz:.2f}"
        kz = 1.0
    else:
        res["height"] = dict(model_m=round(top, 2), nrw_m=round(H, 2), factor=round(kz, 4))
    for p in b.model.prims:
        W = p["V"] - off
        Nn = p["N"]
        for axis, lo, T0, k in maps:
            c = W[:, :2] @ axis
            W[:, :2] += np.outer(T0 + (c - lo) * k - c, axis)
            if Nn is not None:
                a3 = np.array([axis[0], axis[1], 0.0])
                Nn = Nn + np.outer((Nn @ a3) * (1.0 / k - 1.0), a3)
        W[:, 2] *= kz
        if Nn is not None:
            Nn = Nn.copy()
            Nn[:, 2] /= kz
            p["N"] = Nn / np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-12)
        p["V"] = W + off
    return res


def cut_lowpolys(names, root, a):
    """--phase cut: every low poly (<name>_lowpoly.glb) stretched to 5 cm past each shared wall, cut exactly on it
    and closed with a wall made from the cut's outline (rowgeom.cap_profile: corners = the cut's, a few dozen
    triangles, nothing reduces it afterwards). The uncut low poly is kept as work\\lowpoly\\<name>_lowpoly_uncut.glb; a new run starts from it."""
    report = {}
    for n in names:
        b = Building(root, n)
        if not b.walls:
            report[n] = dict(ok=True, changed=False, message="no shared walls - nothing to do")
            continue
        lp = b.dir / f"{n}_lowpoly.glb"
        keep = b.work / "lowpoly" / f"{n}_lowpoly_uncut.glb"
        if not lp.is_file():
            report[n] = dict(ok=False, changed=False, message="no low poly yet")
            log(f"{n}: no low poly yet")
            continue
        j, _ = read_glb(lp)
        done = any("row_cut" in (nd.get("extras") or {}) for nd in j.get("nodes", []))
        if done and not keep.is_file():
            report[n] = dict(ok=False, changed=False, message="low poly was cut before and its uncut one is gone")
            log(f"{n}: low poly was cut before and its uncut one is gone - make the low poly again")
            continue
        src = keep if done else lp
        t0 = time.time()
        b.model, b.off = Model(src), np.zeros(3)
        top = b.z_range()
        rep = dict(ok=True, changed=True, triangles_before=b.model.n_tris(), walls=[])
        cache = {}
        prim0 = max(b.model.prims, key=lambda p: len(p["T"]))
        cache["texel"], cache["colour"] = wall_texel(b, prim0, top, b.walls)
        for w in b.walls:
            k, r = stretch_building(b, w, a.max_stretch, top)
            if keeps_side(w, a.keep_side):                            # higher than the neighbour: own side shows
                rep["walls"].append(dict(neighbour=w.get("neighbour"), length_m=w.get("length"),
                                         reach_cm=None if r is None else round(100 * r, 1), stretch=round(k, 4),
                                         rises_above=w.get("rises_above"),
                                         did="rises above the neighbour: own side kept, not cut"))
                continue
            segs = []
            for p in b.model.prims:
                attrs = [x for x in (p["UV"], p["N"]) if x is not None]
                V, T, attrs, _ = rowgeom.clip_mesh(p["V"], p["T"], attrs, w, a.ext, segments=segs)
                V, T, attrs = rowgeom.compact(V, T, attrs)
                i = 0
                if p["UV"] is not None:
                    p["UV"] = attrs[i]
                    i += 1
                if p["N"] is not None:
                    p["N"] = attrs[i]
                p["V"], p["T"] = V, T
            cv, ct = rowgeom.cap_profile(segs, w)
            how = "from the cut's outline"
            if cv is None:                                            # nothing was cut: grid wall from the model
                c = rowgeom.cap(*b.model.triangles(), w, a.ext, depth=0.5, cell=0.02, close=3)
                cv, ct = c if c is not None else (None, None)
                how = "grid (the cut had no outline)"
            area_ = 0.0
            if cv is not None:
                prim = max(b.model.prims, key=lambda p: len(p["T"]))
                base = len(prim["V"])
                prim["V"] = np.concatenate([prim["V"], cv])
                prim["T"] = np.concatenate([prim["T"], ct + base])
                if prim["UV"] is not None:
                    uv = cache["texel"] if cache["texel"] is not None else [0.0, 0.0]
                    prim["UV"] = np.concatenate([prim["UV"], np.tile(uv, (len(cv), 1))])
                if prim["N"] is not None:
                    _, _, nn, _ = rowgeom.frame(w)
                    prim["N"] = np.concatenate([prim["N"], np.tile([nn[0], nn[1], 0.0], (len(cv), 1))])
                P = cv[ct]
                area_ = float(np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum() / 2)
            rep["walls"].append(dict(neighbour=w.get("neighbour"), length_m=w.get("length"),
                                     reach_cm=None if r is None else round(100 * r, 1), stretch=round(k, 4),
                                     closing_wall=dict(how=how, triangles=0 if ct is None else len(ct),
                                                       area_m2=round(area_, 1))))
        rep["triangles_after"] = b.model.n_tris()
        if cache.get("colour") is not None:
            rep["wall_colour_srgb"] = [round(float(c), 3) for c in cache["colour"]]
        log(f"{n}: low poly {rep['triangles_before']:,} -> {rep['triangles_after']:,} triangles; "
            + "; ".join(f"wall with {wr['neighbour']}: " + ("" if wr["reach_cm"] is None else f"{wr['reach_cm']:+.0f} cm, ")
                        + (wr["did"] if "closing_wall" not in wr else
                           f"closed {wr['closing_wall']['how']}, {wr['closing_wall']['triangles']} triangles, "
                           f"{wr['closing_wall']['area_m2']} m2") for wr in rep["walls"]) + f" ({time.time() - t0:.0f} s)")
        if a.dry_run:
            report[n] = rep
            continue
        if not done:
            keep.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lp, keep)
        extras = {k: v for k, v in b.model.root_extras.items() if k != "row_cut"}
        extras["row_cut"] = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "walls": rep["walls"],
                             "uncut": str(keep.relative_to(b.dir)).replace("\\", "/")}
        b.model.save(lp, extras)
        write_json(b.work / "cut.json", rep)
        report[n] = rep
    return report


# ----------------------------------------------------------------------------- main

def resolve(item, root, index):
    s = item.strip().rstrip("/\\")
    if (root / s).is_dir():
        return s
    keys = [s] if "/" in s else [f"way/{s}", f"relation/{s}"]
    for k in keys:
        if k in index:
            return index[k]
    return None


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="*", help="OSM ids (way/123 or 123) or folder names under buildings\\")
    ap.add_argument("--all", action="store_true", help="every building in buildings\\ with shared walls")
    ap.add_argument("--buildings", default=str(HERE / "buildings"))
    ap.add_argument("--max-stretch", type=float, default=0.15, help="largest stretch towards a wall (0.15 = 15 %%)")
    ap.add_argument("--blend", type=float, default=1.5, help="metres over which the seam bend fades out")
    ap.add_argument("--max-seam", type=float, default=0.8, help="metres: bigger height / wall differences are real")
    ap.add_argument("--ext", type=float, default=1.0, help="metres past the ends of a shared wall that are cut too")
    ap.add_argument("--no-seam", action="store_true", help="do not bend the seams (only stretch, cut and close)")
    ap.add_argument("--types", help="type library from house_types.py (name under types\\ or a .json): every house "
                    "gets one of its types at random (stable per OSM id, not the same as the house next to it)")
    ap.add_argument("--template", help="one building of the run (OSM id / name) whose TRELLIS model is used for ALL "
                    "of them (rows of identical houses: one look; each copy is fitted onto its own outline)")
    ap.add_argument("--mirror-alternate", action="store_true",
                    help="with --template: every second house along the row mirrored (doors / stairs alternate)")
    ap.add_argument("--no-outline-fit", action="store_true",
                    help="keep the model's size and place from TRELLIS' fit (do not put it onto the OSM outline)")
    ap.add_argument("--min-rect", type=float, default=0.85,
                    help="outline area / its smallest rectangle at least this for the outline fit (row houses)")
    ap.add_argument("--level-tol", type=float, default=0.3,
                    help="metres: neighbours whose NRW cut-outs are this close in height get one roof height (0 = off)")
    ap.add_argument("--phase", choices=["all", "fit", "cut"], default="all",
                    help="all = everything on the full models (default); fit = type / outline / height / colour on "
                         "the full model, no cut (mapgen_auto: before the low poly, so it is reduced like a whole "
                         "house); cut = stretch, cut and close the LOW POLY at the shared walls (after it, nothing "
                         "reduces the closing wall again: it cannot tear)")
    ap.add_argument("--keep-side", type=float, default=KEEP_SIDE,
                    help="a building more than 1 m higher than its neighbour along at least this share of their wall "
                         "keeps its own side there (only stretched to touch; nrw_building.py measures it from the "
                         "NRW mesh). 2 = always cut and close (before 2026-11-27)")
    ap.add_argument("--report", help="results of all buildings as JSON (mapgen_auto.py)")
    ap.add_argument("--dry-run", action="store_true", help="only measure and print, write nothing")
    a = ap.parse_args(argv)
    root = Path(a.buildings)
    index = read_json(root / "index.json", {})
    names = []
    for it in a.items:
        n = resolve(it, root, index)
        if n is None:
            log(f"{it}: not found in {root}")
        elif n not in names:
            names.append(n)
    if a.all:
        names += [n for n in sorted(set(index.values())) if n not in names and (root / n).is_dir()]
    if not names:
        ap.error("give OSM ids / folder names, or --all")

    t_all = time.time()
    if a.phase == "cut":
        report = cut_lowpolys(names, root, a)
        if a.report:
            write_json(a.report, report)
        return 0
    report, run = {}, []
    for n in names:
        b = Building(root, n)
        if not b.walls:
            report[n] = dict(ok=True, changed=False, message="no shared walls - nothing to do")
            if a.items:
                log(f"{n}: no shared walls - nothing to do")
            continue
        src, why = b.source()
        if src is None:
            report[n] = dict(ok=False, changed=False, message=why)
            log(f"{n}: {why}")
            continue
        b.src, b.src_why = src, why
        run.append(b)
    if not run:
        if a.report:
            write_json(a.report, report)
        return 0

    E0, N0, H0 = run[0].E, run[0].N, run[0].H
    by_key = {}
    for b in run:
        t0 = time.time()
        b.model = Model(b.src)
        b.off = np.array([b.E - E0, b.N - N0, b.H - H0])
        for p in b.model.prims:
            p["V"] = p["V"] + b.off
        b.cw = [shifted(w, b.off) for w in b.walls]
        b.tris_before = b.model.n_tris()
        b.top = b.z_range()
        b.rep = dict(ok=True, changed=True, source=str(Path(b.src).name), walls=[], triangles_before=b.tris_before)
        by_key[b.key] = b
        log(f"{b.name}: {len(b.walls)} shared wall(s) ({b.walls_from}), {b.tris_before:,} triangles, "
            f"{b.top:.1f} m high  ({b.src_why}, {time.time() - t0:.0f} s)")

    # other models for these houses: --types (a type library) or --template (one model for all)
    row_dir = next((np.asarray(w["n"], float) for b in run for w in b.walls), None)
    along = lambda b: float(np.array([b.E, b.N]) @ (row_dir if row_dir is not None else np.array([1.0, 0.0])))
    if a.types:
        import house_types
        lib = read_json(house_types.library_path(a.types, root))
        if lib is None:
            log(f"--types {a.types}: no type library ({house_types.library_path(a.types, root)}) - every house keeps its own model")
        else:
            picks = house_types.pick_types(lib, [(b.key, along(b)) for b in run], None)
            for b in run:
                t, mirror = picks[b.key]
                src = house_types.source_model(root, t["source"])
                if src is None:
                    b.rep["type"] = f"{t['id']}: source {t['source']} has no model - keeps its own"
                    continue
                turned = put_source(b, Building(root, t["source"]), src, mirror, row_dir)
                b.type = t
                He, pitched = house_types.apply_shape(b.model, b.off[2], t["wall_height"], t["roof_pitch"])
                b.eave = He
                b.rep["type"] = dict(id=t["id"], source=t["source"], mirrored=mirror, turned_deg=turned,
                                     roof_pitch=t["roof_pitch"] if pitched else "flat roof: not used",
                                     wall_height=t["wall_height"], walls=t["wall_colour_name"], roof=t["roof_colour_name"])
                log(f"  {b.name}: type {t['id']} ({t['source']}" + (", mirrored" if mirror else "")
                    + f"; walls {t['wall_colour_name']}, roof {t['roof_colour_name']})")
    elif a.template:
        tn = resolve(a.template, root, index)
        tb = next((b for b in run if b.name == tn), None)
        if tb is None:
            log(f"--template {a.template}: not one of the buildings of this run - every house keeps its own model")
        else:
            order = sorted(run, key=along)
            ti = order.index(tb)
            for i, b in enumerate(order):
                mirror = a.mirror_alternate and (i - ti) % 2 == 1
                if b is tb and not mirror:
                    b.rep["template"] = "its own model (the template)"
                    continue
                put_source(b, tb, tb.src, mirror, row_dir)
                b.rep["template"] = f"model of {tb.name}" + (", mirrored" if mirror else "")
                log(f"  {b.name}: gets the model of {tb.name}" + (" (mirrored)" if mirror else ""))

    # neighbours made in an earlier run: their model is read, not changed
    fixed = {}
    for b in run:
        for w in b.walls:
            k = w.get("neighbour")
            if k in by_key or k in fixed or k not in index:
                continue
            nb = Building(root, index[k])
            if nb.model_path.is_file():
                try:
                    nb.model = Model(nb.model_path)
                except ValueError:
                    continue
                nb.off = np.array([nb.E - E0, nb.N - N0, nb.H - H0])
                for p in nb.model.prims:
                    p["V"] = p["V"] + nb.off
                fixed[k] = nb
                log(f"  neighbour {nb.name}: made before - {b.name} is fitted to it, it stays as it is")

    # 0: row houses: size and place from the OSM outline (and the NRW cut-out's height)
    if not a.no_outline_fit:
        for b in run:
            b.rep["outline_fit"] = fit_outline(b, a.min_rect)
            b.top = b.z_range()

    # 1 + 2: stretch to the wall, cut what is past it
    for b in run:
        if a.phase == "fit":
            b.rep["walls"] = [dict(neighbour=w.get("neighbour"), length_m=w.get("length"),
                                   did="not cut yet: the low poly is cut (row_join.py --phase cut)") for w in b.walls]
            continue
        for w, wc in zip(b.walls, b.cw):
            k, r = stretch_building(b, wc, a.max_stretch, b.top)
            b.rep["walls"].append(dict(neighbour=w.get("neighbour"), length_m=w.get("length"),
                                       reach_cm=None if r is None else round(100 * r, 1),
                                       stretch=round(k, 4), keeps_side=keeps_side(w, a.keep_side)))
        b.rep["cut_triangles"] = cut_all(b, [wc for w, wc in zip(b.walls, b.cw) if not keeps_side(w, a.keep_side)],
                                         a.ext)
        for wr in b.rep["walls"]:
            r = wr["reach_cm"]
            if wr["keeps_side"]:
                wr["did"] = "rises above the neighbour: own side kept" + (
                    f", stretched x{wr['stretch']:.3f} to touch" if wr["stretch"] > 1.0 else "")
                continue
            wr["did"] = ("nothing to measure" if r is None else
                         (f"stretched x{wr['stretch']:.3f} ({-r:.0f} cm short), then cut" if r < 0 else
                          f"stretched x{wr['stretch']:.3f} (ended {r:.0f} cm past it), then cut") if wr["stretch"] > 1.0 else
                         f"cut ({r:.0f} cm past the wall)")

    # 3: rows of equal height (NRW cut-outs) get one roof height: a vertical scale per model
    pairs = []
    for b in run:
        for w, wc in zip(b.walls, b.cw):
            p = by_key.get(w.get("neighbour")) or fixed.get(w.get("neighbour"))
            if p is not None:
                pairs.append((b, p, wc))
    top_of = lambda x: (x.info.get("mesh") or {}).get("top_dhhn2016")
    if a.level_tol > 0:
        parent = {}

        def find(x):
            while parent.setdefault(x, x) != x:
                x = parent[x]
            return x
        for b, p, wc in pairs:
            tb, tp = top_of(b), top_of(p)
            if tb is not None and tp is not None and abs(tb - tp) <= a.level_tol:
                parent[find(b.name)] = find(p.name)
        ridge = {}
        for b, p, wc in pairs:                                        # roof line at each seam: its highest bin
            if find(b.name) != find(p.name):
                continue
            pr = rowgeom.seam_profile(b.model.all_V(), wc, a.ext)
            if pr is not None and np.isfinite(pr["top"]).any():
                ridge.setdefault(b.name, []).append(float(np.nanmax(pr["top"])))
            if p.key in fixed:
                pp = rowgeom.seam_profile(p.model.all_V(), opposite(wc), a.ext)
                if pp is not None and np.isfinite(pp["top"]).any():
                    ridge.setdefault(p.name, []).append(float(np.nanmax(pp["top"])))
        groups = {}
        for x in list(by_key.values()) + list(fixed.values()):
            if x.name in ridge:
                groups.setdefault(find(x.name), []).append(x)
        for g, members in groups.items():
            if len(members) < 2:
                continue
            ref = [m for m in members if m.key in fixed] or members
            target = float(np.mean([np.mean(ridge[m.name]) for m in ref]))
            for m in members:
                if m.key in fixed:
                    continue
                g0 = m.off[2]
                r = float(np.mean(ridge[m.name]))
                k = (target - g0) / max(r - g0, 0.5)
                if abs(k - 1.0) > 0.15:
                    m.rep["level"] = f"not levelled: would need x{k:.3f} in height"
                    continue
                for pm in m.model.prims:
                    pm["V"] = pm["V"].copy()
                    pm["V"][:, 2] = g0 + (pm["V"][:, 2] - g0) * k
                    if pm["N"] is not None:
                        pm["N"] = pm["N"].copy()
                        pm["N"][:, 2] /= k
                        pm["N"] /= np.maximum(np.linalg.norm(pm["N"], axis=1, keepdims=True), 1e-12)
                m.rep["level"] = dict(factor=round(k, 4), roof_line_before_m=round(r - g0, 2),
                                      roof_line_after_m=round(target - g0, 2), row=[x.name for x in members])

    # 4: seams
    if not a.no_seam and a.phase != "fit":
        done = set()
        for b in run:
            for i, (w, wc) in enumerate(zip(b.walls, b.cw)):
                k = w.get("neighbour")
                p = by_key.get(k) or fixed.get(k)
                if p is None or (b.key, k) in done:
                    continue
                done |= {(b.key, k), (k, b.key)}
                other = next((v for v in getattr(p, "walls", []) if v.get("neighbour") == b.key), {})
                if keeps_side(w, a.keep_side) or keeps_side(other, a.keep_side):
                    b.rep["walls"][i]["seam"] = "not bent: one of them rises above the other here"
                    continue
                both = k in by_key
                wp = opposite(wc)
                pb = rowgeom.seam_profile(b.model.all_V(), wc, a.ext)
                pp = rowgeom.seam_profile(p.model.all_V(), wp, a.ext)
                if pb is None or pp is None:
                    b.rep["walls"][i]["seam"] = "one side has nothing at the wall"
                    continue
                pb["top"] = smooth_bins(pb["top"])
                pp["top"] = smooth_bins(pp["top"])
                tb, tp = pb["top"], pp["top"]
                dz = tp - tb                                          # common frame: heights compare directly
                max_seam = a.max_seam
                tb_, tp_ = getattr(b, "type", None), getattr(p, "type", None)
                if tb_ is not None and tp_ is not None and tb_["id"] != tp_["id"]:
                    max_seam = min(a.max_seam, 0.25)                 # different types: their steps are real
                real = np.abs(dz) > max_seam
                dz_used = np.where(real, np.nan, dz)
                dsf, dsb = pp["front"] - pb["front"], pp["back"] - pb["back"]
                fitted = lambda x: isinstance((x.rep if hasattr(x, "rep") else {}).get("outline_fit"), dict)
                if fitted(b) and (not both or fitted(p)):               # main walls already on the outline
                    dsf = dsb = 0.0
                dsf = dsf if abs(dsf) <= max_seam else 0.0
                dsb = dsb if abs(dsb) <= max_seam else 0.0
                wb, wpp = (0.5, 0.5) if both else (1.0, 0.0)
                mb = bend(b, wc, pb, wb * dz_used, wb * dsf, wb * dsb, a.blend)
                mp = bend(p, wp, pp, -wpp * dz_used, -wpp * dsf, -wpp * dsb, a.blend) if both else 0
                valid = ~np.isnan(dz)
                seam = dict(partner=p.name, both_move=both,
                            height_diff_cm_median=round(100 * float(np.nanmedian(np.abs(dz))), 1) if valid.any() else None,
                            height_diff_cm_max=round(100 * float(np.nanmax(np.abs(dz))), 1) if valid.any() else None,
                            real_steps_bins=int(real.sum()),
                            front_diff_cm=round(100 * (pp["front"] - pb["front"]), 1),
                            back_diff_cm=round(100 * (pp["back"] - pb["back"]), 1),
                            vertices_moved=mb + mp)
                b.rep["walls"][i]["seam"] = seam
                if both:
                    j = next((jj for jj, ww in enumerate(p.walls) if ww.get("neighbour") == b.key), None)
                    if j is not None:
                        p.rep["walls"][j]["seam"] = dict(seam, partner=b.name)

    # 5: cut once more (the bend can push a little past the wall), close every shared wall
    for b in run:
        cache, n_cap, area = {}, 0, 0.0
        for i, (w, wc) in enumerate(zip(b.walls, b.cw) if a.phase != "fit" else []):
            if i == 0:
                cut_all(b, [c for v, c in zip(b.walls, b.cw) if not keeps_side(v, a.keep_side)], a.ext)
            if keeps_side(w, a.keep_side):
                continue
            k, ar = add_cap(b, wc, a.ext, b.top, cache)
            b.rep["walls"][i]["closing_wall"] = dict(triangles=k, area_m2=round(ar, 1))
            n_cap += k
            area += ar
        if getattr(b, "type", None) is not None:                      # the type's colours, texture detail kept
            import house_types
            t = b.type
            V_, T_ = b.model.triangles()
            V_ = V_ - [0.0, 0.0, b.off[2]]
            He, _ = house_types.eave_height(V_, T_, float(np.percentile(V_[:, 2], 99.5)))
            b.rep["recolour"] = house_types.recolour(b.model, b.off[2], t["wall_colour"], t["roof_colour"], He)
        if cache.get("colour") is not None:
            b.rep["wall_colour_srgb"] = [round(float(c), 3) for c in cache["colour"]]
        elif cache:
            b.rep["wall_colour_srgb"] = "texture not read (no Pillow / Blender): a wall texel next to the cut"
        b.rep["triangles_after"] = b.model.n_tris()

    # write
    when = time.strftime("%Y-%m-%d %H:%M:%S")
    for b in run:
        for p in b.model.prims:
            p["V"] = p["V"] - b.off
        dropped = sorted({k for p in b.model.prims for k in p["dropped"]})
        if dropped:
            b.rep["note"] = f"vertex attributes not carried over: {', '.join(dropped)}"
        b.rep.update(when=when)
        lines = [f"{b.name}: {b.rep['triangles_before']:,} -> {b.rep['triangles_after']:,} triangles"]
        ty = b.rep.get("type")
        if isinstance(ty, dict):
            lines.append(f"  type {ty['id']} from {ty['source']}" + (" (mirrored)" if ty["mirrored"] else "")
                         + f", turned {ty['turned_deg']} deg; recolour: {b.rep.get('recolour')}")
        of = b.rep.get("outline_fit")
        if isinstance(of, dict):
            part = []
            for k_ in ("along", "across", "height"):
                v_ = of.get(k_)
                part.append(f"{k_} x{v_['factor']:.3f}" if isinstance(v_, dict) else f"{k_}: {v_}")
            lines.append("  onto the OSM outline / NRW height: " + ", ".join(part))
        elif of:
            lines.append(f"  {of}")
        lv = b.rep.get("level")
        if isinstance(lv, dict):
            lines.append(f"  height x{lv['factor']:.3f}: roof line at the seams {lv['roof_line_before_m']} -> "
                         f"{lv['roof_line_after_m']} m (one height for {len(lv['row'])} equally high neighbours)")
        elif lv:
            lines.append(f"  {lv}")
        for wr in b.rep["walls"]:
            s = wr.get("seam")
            txt = f"  wall with {wr['neighbour']} ({wr['length_m']} m): {wr['did']}"
            if isinstance(s, dict):
                txt += (f"; seam with {s['partner']}: roof line {s['height_diff_cm_median']} cm apart (max "
                        f"{s['height_diff_cm_max']}), front {s['front_diff_cm']} cm, back {s['back_diff_cm']} cm"
                        + (" -> met halfway" if s["both_move"] else " -> fitted to it")
                        + (f", {s['real_steps_bins']} bins kept as a real step" if s["real_steps_bins"] else ""))
            elif s:
                txt += f"; seam: {s}"
            cw = wr.get("closing_wall")
            if cw:
                txt += f"; closed: {cw['area_m2']} m2"
            lines.append(txt)
        log("\n".join(lines))
        if a.dry_run:
            continue
        if Path(b.src) == b.model_path:                               # first join of this TRELLIS model: keep it
            b.backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(b.model_path, b.backup)
        extras = {k: v for k, v in b.model.root_extras.items() if k != "row_join"}
        if b.rep.get("template"):
            extras["row_join_template"] = b.rep["template"]
        if isinstance(b.rep.get("type"), dict):
            extras["house_type"] = b.rep["type"]
        extras["row_join"] = {"when": when, "phase": a.phase, "walls": [{k: v for k, v in wr.items() if k != "seam"} for wr in b.rep["walls"]],
                              "original": str(b.backup.relative_to(b.dir)).replace("\\", "/")}
        if "turn_snap_deg" in extras:
            extras["turn_snap_note"] = "the turn is in the vertices now (row_join.py)"
        b.model.save(b.model_path, extras)
        write_json(b.work / "join.json", b.rep)
        report[b.name] = b.rep
    log(f"{len(run)} building(s) joined in {time.time() - t_all:.0f} s" + (" (dry run: nothing written)" if a.dry_run else ""))
    if a.report:
        write_json(a.report, report)
    return 0


if __name__ == "__main__":
    code = main()
    if bpy is None:
        sys.exit(code)
