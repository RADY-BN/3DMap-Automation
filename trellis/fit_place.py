r"""
fit_place.py - after TRELLIS (and snap_turn): put a model the right way round and to the right size, from what is
known about the real building. Step of mapgen_auto.py (inside "trellis", right after snap_turn, before join);
by hand, from the Automation folder:

    "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b --factory-startup -P trellis\fit_place.py -- 124554357 243530575
    ... -- 124554357 --dry-run          measure only: print, write the check pictures, change no file
    ... -- --all                        every building in buildings\

  With DINO (better, used by mapgen_auto.py): the pictures are made in Blender, compared in TRELLIS' WSL env:
    "C:\...\blender.exe" -b --factory-startup -P trellis\fit_place.py -- 124554357 243530575 --render-only
    wsl: conda activate trellis2 && cd /mnt/c/Users/.../Automation && python trellis/fit_place.py 124554357 243530575
  (a Python without Blender uses the pictures already made, if they belong to the model as it is now; without
  them it can only do the size fit)

1. Turn (needs Blender). snap_turn.py and trellis_lod2's turn search only compare shapes (TRELLIS' rough shape with
   the NRW cut-out, the walls with the OSM outline). On a box that can't tell front from back, and in a closed
   block the cut-out holds pieces of the neighbours, so the checks out-vote each other (Rathaus 2026-11-30: 180 deg
   wrong, "OSM suggested +178.7, the cut-out did not"; Neuer Platz 2: 90 deg; Kamp 9: 180 deg). What is certain:
   the side TRELLIS saw in its photo must face the camera the photo was taken from (view.bearing_deg in
   <name>.json). So the model is rendered from that camera turned 0 / 90 / 180 / 270 deg (about the middle of its
   ground plan) and each picture is compared with the photo: (a) outline of the building, light / dark areas and
   edges after scaling both to the same box (always), (b) DINO image features (DINOv3 of TRELLIS.2 or DINOv2, when
   torch is there: the same kind of "eyes" TRELLIS used to read the photo). A turn is taken only when it is clearly
   better than the current one: with DINO both must agree (--dino-margin and --margin-with-dino), without DINO
   (a) alone needs --margin; and its ground plan must not fit the OSM outline clearly worse (--plan-tol).
   Tested on the Rathaus block (17 buildings, 2026-12-01): DINO +0.14 / +0.79 / +0.27 for the three wrong ones,
   at most +0.03 for the others.
   Pictures: work\fit_place\<name>_check.png (photo + the four turns with their scores).

2. Size. row_join.py only fits row houses with a near-rectangular outline; everything else (free-standing
   buildings like the Rathaus, irregular outlines in the old town) kept the size TRELLIS got from the NRW
   cut-out's box, which holds a 2.5 m margin and parts of the neighbours: 5-35 % too big. Here the model's ground
   plan (seen from above, eaves included) is fitted onto the OSM outline (+ one 0.25 m cell for the eaves): one
   scale along the outline's long side, one across (--scale-range), and a shift (at most --max-shift m), the
   combination with the best overlap (IoU). Its height is set to the NRW mesh's height inside its own outline (1 m
   in from it, so no neighbour counts), within --height-range. Outlines larger than --max-area m2 (school /
   university complexes: one OSM outline for several houses) are not fitted unless --force-fit.

What is changed: the vertices (positions and normals) of <name>.glb and, if there, work\trellis\<name>_before_join.glb
(the TRELLIS original row_join.py starts from), and of <name>_lowpoly.glb for a building without shared walls.
A row building's low poly is cut at its shared walls - it is not touched: make it again with
    python mapgen_auto.py way/<id> --redo join
Every run measures again (a building already right is left as it is). Report: work\fit_place.json, the node's
extras.fit_place, model.fit_place in <name>.json (+ --report FILE for mapgen_auto.py).
"""
import argparse
import json
import math
import os
import sys
import time
import zlib
import struct
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]                         # the Automation folder (this script is in trellis)
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]   # (scripts in procedural\, data\, trellis\)
import snap_turn as st                                                # noqa: E402  (GLB reading / writing)

try:
    import bpy
    from mathutils import Matrix
except ImportError:
    bpy = None

CELL = 0.25            # m: ground-plan grid
PIC = 384              # px: check renders
NORM = int(os.environ.get("FP_NORM", "96"))              # px: pictures are compared at this size (building's box fitted in)


def log(*a):
    print(*a, flush=True)


read_json, write_json = st.read_json, st.write_json


# ----------------------------------------------------------------------------- geometry

def stamp(path):
    """size + md5 of the GLB's JSON part: the same file seen from Windows and from WSL (mtimes differ there)"""
    import hashlib
    with open(path, "rb") as fh:
        head = fh.read(20)
        raw = head + fh.read(struct.unpack_from("<I", head, 12)[0])
    return f"{Path(path).stat().st_size}:{hashlib.md5(raw).hexdigest()}"


def to_enu(P):
    """glTF (x east, y up, -z north) -> (east, north, up)"""
    return np.c_[P[:, 0], -P[:, 2], P[:, 1]]


C_ENU2GL = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])   # (e, n, u) -> (x, y, z)


def sample(V, T, per_m2, cap, rng):
    a, b = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    w = 0.5 * np.linalg.norm(np.cross(a, b), axis=1)
    if w.sum() <= 0:
        return V.copy()
    n = int(np.clip(w.sum() * per_m2, 20_000, cap))
    i = rng.choice(len(T), n, p=w / w.sum())
    r1, r2 = rng.random(n), rng.random(n)
    f = r1 + r2 > 1
    r1[f], r2[f] = 1 - r1[f], 1 - r2[f]
    return V[T[i, 0]] + r1[:, None] * a[i] + r2[:, None] * b[i]


def shift_or(m, dx, dy):
    out = np.zeros_like(m)
    H, W = m.shape
    xs, xd = (slice(0, H - dx), slice(dx, H)) if dx >= 0 else (slice(-dx, H), slice(0, H + dx))
    ys, yd = (slice(0, W - dy), slice(dy, W)) if dy >= 0 else (slice(-dy, W), slice(0, W + dy))
    out[xd, yd] = m[xs, ys]
    return out


def dilate(m, it=1):
    for _ in range(it):
        m = m | shift_or(m, 1, 0) | shift_or(m, -1, 0) | shift_or(m, 0, 1) | shift_or(m, 0, -1) \
            | shift_or(m, 1, 1) | shift_or(m, -1, -1) | shift_or(m, 1, -1) | shift_or(m, -1, 1)
    return m


def erode(m, it=1):
    return ~dilate(~m, it)


def poly_mask(ring, gx, gy):
    """cells whose centre lies inside the ring (even-odd rule)"""
    x, y = gx.ravel(), gy.ravel()
    inside = np.zeros(x.shape, bool)
    for (x0, y0), (x1, y1) in zip(ring[:-1], ring[1:]):
        c = (y0 > y) != (y1 > y)
        xi = x0 + (y - y0) * (x1 - x0) / np.where(y1 == y0, 1e-12, y1 - y0)
        inside ^= c & (x < xi)
    return inside.reshape(gx.shape)


class Plan:
    """the outline on a grid in the outline's own axes (along = long side, across)"""

    def __init__(self, ring, bearing_deg):
        b = math.radians(bearing_deg)
        self.u = np.array([math.sin(b), math.cos(b)])
        self.v = np.array([-self.u[1], self.u[0]])
        self.R = np.stack([self.u, self.v])                          # (e, n) -> (along, across)
        rl = ring @ self.R.T
        self.lo = rl.min(0) - 8.0
        hi = rl.max(0) + 8.0
        self.n = np.ceil((hi - self.lo) / CELL).astype(int)
        gx, gy = np.meshgrid(self.lo[0] + (np.arange(self.n[0]) + 0.5) * CELL,
                             self.lo[1] + (np.arange(self.n[1]) + 0.5) * CELL, indexing="ij")
        self.gx, self.gy = gx, gy
        self.inside = poly_mask(rl, gx, gy)
        self.target = dilate(self.inside, 1)                         # + one cell for the eaves
        self.core = erode(self.inside, 4)                            # 1 m in: only this building
        self.centre = np.array([gx[self.inside].mean(), gy[self.inside].mean()])

    def occ(self, Q):
        k = np.floor((Q - self.lo) / CELL).astype(int)
        ok = (k[:, 0] >= 0) & (k[:, 0] < self.n[0]) & (k[:, 1] >= 0) & (k[:, 1] < self.n[1])
        m = np.zeros(self.n, bool)
        m[k[ok, 0], k[ok, 1]] = True
        return erode(dilate(m, 1), 1)                                # close sampling gaps

    def iou(self, m):
        return float((m & self.target).sum() / max((m | self.target).sum(), 1))

    def top(self, P3):
        """highest point per cell (P3: along, across, up), NaN where nothing"""
        k = np.floor((P3[:, :2] - self.lo) / CELL).astype(int)
        ok = (k[:, 0] >= 0) & (k[:, 0] < self.n[0]) & (k[:, 1] >= 0) & (k[:, 1] < self.n[1])
        z = np.full(self.n, -np.inf)
        np.maximum.at(z, (k[ok, 0], k[ok, 1]), P3[ok, 2])
        z[~np.isfinite(z)] = np.nan
        return z


def fit_plan(Pm, plan, a):
    """best (scale along, scale across, shift along, shift across) of the model's ground plan onto the outline.
    Pm: model points (along, across) above the ground. Returns dict."""
    base = plan.occ(Pm)
    cells = np.c_[plan.gx[base], plan.gy[base]]                      # cell centres: fast to move
    c0 = cells.mean(0)
    iou0 = plan.iou(base)

    def score(su, sv, tu, tv):
        return plan.iou(plan.occ((cells - c0) * (su, sv) + c0 + (tu, tv)))

    lo_s, hi_s = a.scale_range
    best = (iou0, 1.0, 1.0, 0.0, 0.0)
    for su in np.arange(lo_s, hi_s + 1e-9, 0.05):
        for sv in np.arange(lo_s, hi_s + 1e-9, 0.05):
            q = (cells - c0) * (su, sv) + c0
            d = plan.centre - q.mean(0)                              # middle onto the outline's middle, then around it
            for tu in (-1.0, -0.5, 0.0, 0.5, 1.0):
                for tv in (-1.0, -0.5, 0.0, 0.5, 1.0):
                    t = d + (tu, tv)
                    if np.hypot(*t) > a.max_shift:
                        continue
                    s = plan.iou(plan.occ(q + t))
                    if s > best[0]:
                        best = (s, su, sv, t[0], t[1])
    _, su, sv, tu, tv = best
    for su2 in np.arange(su - 0.04, su + 0.041, 0.02):
        for sv2 in np.arange(sv - 0.04, sv + 0.041, 0.02):
            for tu2 in (tu - 0.25, tu, tu + 0.25):
                for tv2 in (tv - 0.25, tv, tv + 0.25):
                    if not (lo_s <= su2 <= hi_s and lo_s <= sv2 <= hi_s) or np.hypot(tu2, tv2) > a.max_shift:
                        continue
                    s = score(su2, sv2, tu2, tv2)
                    if s > best[0]:
                        best = (s, su2, sv2, tu2, tv2)
    s, su, sv, tu, tv = best
    return dict(iou_before=round(iou0, 3), iou=round(s, 3), scale_along=round(float(su), 3),
                scale_across=round(float(sv), 3), shift_m=[round(float(tu), 2), round(float(tv), 2)], centre=c0)


def plan_matrix(plan, fit, kz):
    """4x4 (e, n, u): scale along / across about the plan's c0 (outline axes), shift, height x kz from the ground"""
    R = np.eye(4)
    R[:2, :2] = plan.R                                               # (e, n) -> (along, across)
    S = np.diag([fit["scale_along"], fit["scale_across"], kz, 1.0])
    c0 = np.r_[fit["centre"], 0.0]
    T = np.eye(4)
    T[:3, 3] = c0 + np.r_[fit["shift_m"], 0.0]
    T0 = np.eye(4)
    T0[:3, 3] = -c0
    return np.linalg.inv(R) @ T @ S @ T0 @ R


def turn_matrix(deg, piv):
    """4x4 (e, n, u): counter-clockwise seen from above about piv (e, n)"""
    r = math.radians(deg)
    M = np.eye(4)
    M[:2, :2] = [[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]]
    M[:2, 3] = np.asarray(piv) - M[:2, :2] @ np.asarray(piv)
    return M


def apply_enu(P, M):
    return P @ M[:3, :3].T + M[:3, 3]


# ----------------------------------------------------------------------------- writing a GLB's vertices

def bake(glb, W_gl, record, dry):
    """W_gl (4x4, the building frame in glTF axes) applied to the vertices of every mesh node; normals too"""
    j, rest, binv = st.read_glb(glb)
    buf = bytearray(rest)
    done = set()
    scene = j["scenes"][j.get("scene", 0)]

    def put(acc_i, A):
        a = j["accessors"][acc_i]
        bv = j["bufferViews"][a["bufferView"]]
        off = 8 + bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride") or 12
        A = np.ascontiguousarray(A, np.float32)
        if stride == 12:
            buf[off:off + A.nbytes] = A.tobytes()
        else:
            for i in range(len(A)):
                buf[off + i * stride:off + i * stride + 12] = A[i].tobytes()

    def walk(i, parent):
        n = j["nodes"][i]
        M = parent @ st.node_matrix(n)
        if "mesh" in n:
            L = np.linalg.inv(M) @ W_gl @ M                          # in the node's own frame
            Ln = np.linalg.inv(L[:3, :3]).T
            for p in j["meshes"][n["mesh"]]["primitives"]:
                at = p.get("attributes", {})
                if "POSITION" not in at or at["POSITION"] in done:
                    continue
                if "KHR_draco_mesh_compression" in p.get("extensions", {}):
                    raise ValueError(f"{glb.name}: Draco-compressed")
                P = st.accessor(j, binv, at["POSITION"]).astype(float)
                P2 = P @ L[:3, :3].T + L[:3, 3]
                put(at["POSITION"], P2)
                acc = j["accessors"][at["POSITION"]]
                acc["min"] = [float(v) for v in P2.min(0)]
                acc["max"] = [float(v) for v in P2.max(0)]
                done.add(at["POSITION"])
                if "NORMAL" in at and at["NORMAL"] not in done:
                    N = st.accessor(j, binv, at["NORMAL"]).astype(float) @ Ln.T
                    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
                    put(at["NORMAL"], N)
                    done.add(at["NORMAL"])
            ex = n.setdefault("extras", {})
            ex["fit_place"] = record
        for c in n.get("children", []):
            walk(c, M)

    for r in scene["nodes"]:
        walk(r, np.eye(4))
    if not dry:
        st.write_glb(glb, j, bytes(buf))


# ----------------------------------------------------------------------------- pictures (Blender)

def png_rgba(path, rgba):
    """rgba float (h, w, 4) 0..1, top row first -> PNG"""
    h, w = rgba.shape[:2]
    raw = (np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8)
    data = b"".join(b"\x00" + raw[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(data, 6)) + chunk(b"IEND", b""))


def load_image(path):
    img = bpy.data.images.load(str(path))
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[::-1].astype(float)                   # top row first


def foreground(rgba, has_alpha):
    rgb, al = rgba[..., :3], rgba[..., 3]
    if not has_alpha or al.min() > 0.99:                             # photo on white
        al = (np.abs(rgb - 1).max(-1) > 0.06).astype(float)
    rgb = rgb * al[..., None] + (1 - al[..., None])
    ys, xs = np.nonzero(al > 0.5)
    if not len(ys):
        return None
    return rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1], al[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def resample(img, h, w):
    """bilinear to (h, w)"""
    H, W = img.shape[:2]
    y = np.clip((np.arange(h) + 0.5) * H / h - 0.5, 0, H - 1)
    x = np.clip((np.arange(w) + 0.5) * W / w - 0.5, 0, W - 1)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    y1, x1 = np.minimum(y0 + 1, H - 1), np.minimum(x0 + 1, W - 1)
    fy, fx = (y - y0)[:, None], (x - x0)[None, :]
    if img.ndim == 3:
        fy, fx = fy[..., None], fx[..., None]
    a = img[y0][:, x0] * (1 - fx) + img[y0][:, x1] * fx
    b = img[y1][:, x0] * (1 - fx) + img[y1][:, x1] * fx
    return a * (1 - fy) + b * fy


def normalised(fg):
    """building's box fitted into NORM x NORM, standing on the bottom edge, white around"""
    rgb, al = fg
    h, w = al.shape
    k = NORM / max(h, w)
    hh, ww = max(1, round(h * k)), max(1, round(w * k))
    # area-average first when shrinking a lot (no aliasing of windows)
    f = max(1, int(min(h / hh, w / ww) // 2))
    if f > 1:
        H2, W2 = h // f * f, w // f * f
        rgb = rgb[:H2, :W2].reshape(H2 // f, f, W2 // f, f, 3).mean((1, 3))
        al = al[:H2, :W2].reshape(H2 // f, f, W2 // f, f).mean((1, 3))
    rgb, al = resample(rgb, hh, ww), resample(al, hh, ww)
    C = np.ones((NORM, NORM, 3))
    A = np.zeros((NORM, NORM))
    x0 = (NORM - ww) // 2
    C[NORM - hh:, x0:x0 + ww] = rgb
    A[NORM - hh:, x0:x0 + ww] = al
    return C, A


def blur(g, s=1.5):
    r = int(3 * s)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    g = np.apply_along_axis(lambda x: np.convolve(np.pad(x, r, mode="edge"), k, "valid"), 0, g)
    return np.apply_along_axis(lambda x: np.convolve(np.pad(x, r, mode="edge"), k, "valid"), 1, g)


def ncc(x, y, m):
    x, y = x[m], y[m]
    if len(x) < 30:
        return 0.0
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / max(math.sqrt((x * x).sum() * (y * y).sum()), 1e-9))


def compare(ref, img):
    """photo vs render, both normalised: outline overlap + light/dark + edges; about -1 .. 3"""
    (P, Pa), (M, Ma) = ref, img
    lum = lambda c: c @ np.array([0.2126, 0.7152, 0.0722])
    gP, gM = lum(P), lum(M)

    def grad(g):
        gx, gy = np.zeros_like(g), np.zeros_like(g)
        gx[:, 1:], gy[1:] = np.diff(g, axis=1), np.diff(g, axis=0)
        return np.hypot(gx, gy)
    a, b = Pa > 0.5, Ma > 0.5
    sil = float((a & b).sum() / max((a | b).sum(), 1))
    m = a & b
    return sil + ncc(blur(gP), blur(gM), m) + ncc(blur(grad(gP)), blur(grad(gM)), m), sil


def camera_for(pts, az, elev, fov, fill):
    """render_views.py's camera: at compass bearing az from the building, elev above the horizon, aimed and
    moved so the building fills `fill` of the picture"""
    rb, re_ = math.radians(az), math.radians(elev)
    d = np.array([math.sin(rb) * math.cos(re_), math.cos(rb) * math.cos(re_), math.sin(re_)])
    right = np.cross(-d, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, -d)
    centre = (pts.min(0) + pts.max(0)) / 2
    radius = float(np.linalg.norm(pts - centre, axis=1).max())
    th = math.tan(math.radians(fov) / 2)
    target, dist = centre.copy(), radius / th
    for _ in range(8):
        q = pts - (target + d * dist)
        z = q @ (-d)
        tx, ty = (q @ right) / z, (q @ up) / z
        target = target + (right * (tx.max() + tx.min()) / 2 + up * (ty.max() + ty.min()) / 2) * dist
        half = max(tx.max() - tx.min(), ty.max() - ty.min()) / 2
        dist *= half / (fill * th)
    eye = target + d * dist
    m = Matrix.Identity(4)
    for i in range(3):
        m[i][0], m[i][1], m[i][2], m[i][3] = right[i], up[i], d[i], eye[i]
    return m, radius


def import_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    return [o for o in bpy.data.objects if o not in before]


def scene_points(objs):
    P = []
    for o in objs:
        if o.type != "MESH":
            continue
        v = np.empty(len(o.data.vertices) * 3, np.float32)
        o.data.vertices.foreach_get("co", v)
        m = np.array(o.matrix_world)
        P.append(v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
    return np.concatenate(P).astype(float)


def unlit(objs):
    """the texture as it is (render_views.py does the same for the NRW pictures)"""
    for o in objs:
        for s in getattr(o, "material_slots", []):
            mat = s.material
            if mat is None or mat.get("_unlit") or mat.node_tree is None:
                continue
            nt = mat.node_tree
            image = next((n.image for n in nt.nodes if n.type == "TEX_IMAGE" and n.image), None)
            col = next((tuple(n.inputs["Base Color"].default_value) for n in nt.nodes if n.type == "BSDF_PRINCIPLED"),
                       (0.8, 0.8, 0.8, 1))
            nt.nodes.clear()
            em, out = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
            if image:
                tex = nt.nodes.new("ShaderNodeTexImage")
                tex.image = image
                nt.links.new(tex.outputs["Color"], em.inputs["Color"])
            else:
                em.inputs["Color"].default_value = col
            nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
            mat["_unlit"] = 1


def turn_check(d, name, info, src, piv_en, outdir, a):
    """render src from the photo's camera turned 0/90/180/270 deg about piv; scores vs the photo"""
    view = info.get("view") or {}
    az = view.get("bearing_deg")
    photo = d / "work" / "photo"
    pic = (info.get("files") or {}).get("picture_for_trellis")
    photo = d / pic if pic else next(iter(sorted(photo.glob(f"{name}_az*.png"))), None)
    if az is None or photo is None or not Path(photo).is_file():
        return dict(ok=False, message="no photo / camera bearing - turn not checked")
    vj = read_json(d / "work" / "views" / "views.json", {}) or {}
    elev, fov, fill = float(view.get("elev_deg", vj.get("elev_deg", 30))), float(vj.get("fov_deg", 35)), float(vj.get("fill", 0.86))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 4
    for k, v in (("use_denoising", False), ("use_adaptive_sampling", False), ("max_bounces", 0)):
        try:
            setattr(sc.cycles, k, v)
        except AttributeError:
            pass
    sc.render.film_transparent = True
    sc.render.resolution_x = sc.render.resolution_y = PIC
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"
    guide = d / "work" / "guide" / f"{name}_guide.glb"
    gobjs = import_glb(guide) if guide.is_file() else []
    gpts = scene_points(gobjs) if gobjs else None
    for o in gobjs:
        bpy.data.objects.remove(o, do_unlink=True)
    objs = import_glb(src)
    unlit(objs)
    pts = scene_points(objs)
    if gpts is None:
        gpts = pts
    root = bpy.data.objects.new("turn", None)
    sc.collection.objects.link(root)
    for o in objs:
        if o.parent is None:
            mw = o.matrix_world.copy()
            o.parent = root
            o.matrix_world = mw
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.angle = math.radians(fov)
    cam.matrix_world, radius = camera_for(gpts, az, elev, fov, fill)
    cam.data.clip_start, cam.data.clip_end = max(0.1, radius / 100), radius * 40

    ref = normalised(foreground(load_image(photo), False))
    res, pics = {}, {}
    for c in (0, 90, 180, 270):
        root.matrix_world = Matrix(turn_matrix(c, piv_en).tolist())
        bpy.context.view_layer.update()
        sc.render.filepath = str(outdir / f"{name}_t{c:03d}.png")
        bpy.ops.render.render(write_still=True)
        img = load_image(outdir / f"{name}_t{c:03d}.png")
        pics[c] = img
        fg = foreground(img, True)
        res[c] = compare(ref, normalised(fg)) if fg else (-9.0, 0.0)
    # check picture: photo + the four turns
    ph = load_image(photo)
    ph = np.concatenate([ph[..., :3], np.ones(ph.shape[:2] + (1,))], -1)
    k = PIC / max(ph.shape[:2])
    ph = resample(ph, max(1, round(ph.shape[0] * k)), max(1, round(ph.shape[1] * k)))
    tiles = [np.ones((PIC, PIC, 4))]
    tiles[0][:ph.shape[0], :ph.shape[1]] = ph
    for c in (0, 90, 180, 270):
        im = pics[c]
        al = im[..., 3:4]
        t = np.ones((PIC, PIC, 4))
        t[..., :3] = im[..., :3] * al + (1 - al)
        bar = int(np.clip((res[c][0] + 1) / 4, 0, 1) * (PIC - 20))   # score bar along the bottom
        t[-10:, 10:10 + bar, :3] = [0.1, 0.5, 0.9]
        tiles.append(t)
    gap = np.ones((PIC, 8, 4))
    png_rgba(outdir / f"{name}_check.png", np.concatenate(sum(([t, gap] for t in tiles), [])[:-1], 1))
    return dict(ok=True, scores={str(c): round(s, 3) for c, (s, _) in res.items()},
                outline={str(c): round(o, 3) for c, (_, o) in res.items()}, camera_bearing_deg=az,
                photo=Path(photo).relative_to(d).as_posix(), pivot_en=[round(float(v), 4) for v in piv_en],
                source=Path(src).name, source_stamp=stamp(src),
                when=time.strftime("%Y-%m-%d %H:%M:%S"))


# ----------------------------------------------------------------------------- DINO (Python with torch)

_DINO = {}
DINO_MODELS = (("facebook/dinov2-base", False),                      # DINOv2 from Hugging Face (once, 350 MB): the
               ("torchhub:dinov2_vitb14", False),                    # margins below were set with it; else the same
               ("facebook/dinov3-vitl16-pretrain-lvd1689m", True))   # by torch.hub; else TRELLIS.2's own encoder


def dino():
    """(name, forward(pixels) -> (cls, patches n x n x c)) or None"""
    if "m" in _DINO:
        return _DINO["m"]
    _DINO["m"] = None
    try:
        import torch
    except ImportError:
        return None
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for name, local in DINO_MODELS:
        try:
            if name.startswith("torchhub:"):
                m = torch.hub.load("facebookresearch/dinov2", name.split(":", 1)[1], verbose=False).eval().to(dev)

                def fwd(x, m=m):
                    o = m.forward_features(x)
                    return o["x_norm_clstoken"][0], o["x_norm_patchtokens"][0]
            else:
                from transformers import AutoModel
                m = AutoModel.from_pretrained(name, local_files_only=local).eval().to(dev)

                def fwd(x, m=m):
                    h = m(pixel_values=x).last_hidden_state[0]
                    n = int(round((h.shape[0] - 1) ** 0.5))
                    return h[0], h[-n * n:]
            _DINO["m"] = (name, fwd, dev)
            log(f"  DINO: {name} on {dev}")
            break
        except Exception as ex:                                      # not there / no network: try the next
            log(f"  DINO {name} not available ({type(ex).__name__}: {str(ex)[:120]})")
    return _DINO["m"]


def dino_scores(photo, cands):
    """photo vs each candidate picture: CLS cosine + mean cosine of the patches where both show the building"""
    import torch
    from PIL import Image
    name, fwd, dev = dino()
    S = 448
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

    def prep(p, alpha):
        im = np.asarray(Image.open(p).convert("RGBA")).astype(float) / 255
        fg = foreground(im[::1], alpha)
        rgb, al = fg
        h, w = al.shape
        k = S * 0.92 / max(h, w)
        hh, ww = max(1, round(h * k)), max(1, round(w * k))
        rgb = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8)).resize((ww, hh), Image.BICUBIC)) / 255.0
        al = np.asarray(Image.fromarray((al * 255).astype(np.uint8)).resize((ww, hh), Image.BILINEAR)) / 255.0
        C, A = np.ones((S, S, 3)), np.zeros((S, S))
        y0, x0 = (S - hh) // 2, (S - ww) // 2
        C[y0:y0 + hh, x0:x0 + ww], A[y0:y0 + hh, x0:x0 + ww] = rgb, al
        x = torch.tensor(((C - mean) / std).transpose(2, 0, 1)[None], dtype=torch.float32, device=dev)
        return x, A

    @torch.no_grad()
    def feats(x, A):
        c, p = fwd(x)
        n = int(round(p.shape[0] ** 0.5))
        m = A.reshape(n, S // n, n, S // n).mean((1, 3)) > 0.5 if S % n == 0 else \
            np.asarray(Image.fromarray((A * 255).astype(np.uint8)).resize((n, n))) > 127
        return (torch.nn.functional.normalize(c.float(), dim=0),
                torch.nn.functional.normalize(p.float(), dim=1).reshape(n, n, -1), m)

    cp, pp, mp = feats(*prep(photo, False))
    out = {}
    for c, path in cands.items():
        cm, pm, mm = feats(*prep(path, True))
        both = torch.tensor(mp & mm, device=pp.device)
        out[str(c)] = round(float(cp @ cm) + (float((pp * pm).sum(-1)[both].mean()) if both.any() else 0.0), 4)
    return name, out


def decide_turn(tc, a):
    """(degrees 0/90/180/270, why)"""
    hand = {int(k): v for k, v in tc["scores"].items()}
    dn = {int(k): v for k, v in (tc.get("dino") or {}).items()}
    if dn:
        best = max(dn, key=dn.get)
        gd, gh = dn[best] - dn[0], hand[best] - hand[0]
        if best == 0:
            return 0, "already right"
        if gd >= a.dino_margin and gh >= a.margin_with_dino:
            return best, f"DINO +{gd:.2f}, picture +{gh:.2f}"
        return 0, f"kept: {best} deg only DINO +{gd:.2f} / picture {gh:+.2f} better (needs {a.dino_margin} / {a.margin_with_dino})"
    best = max(hand, key=hand.get)
    g = hand[best] - hand[0]
    if best == 0:
        return 0, "already right"
    if g >= a.margin:
        return best, f"picture +{g:.2f} (no DINO)"
    return 0, f"kept: {best} deg only +{g:.2f} better (< {a.margin}, no DINO)"


# ----------------------------------------------------------------------------- one building

def place_building(bdir, name, a):
    d = bdir / name
    info = read_json(d / f"{name}.json") or read_json(d / "work" / "building.json") or {}
    model = d / f"{name}.glb"
    before = d / "work" / "trellis" / f"{name}_before_join.glb"
    low = d / f"{name}_lowpoly.glb"
    if not model.is_file():
        return dict(ok=False, message="no model")
    bi = read_json(d / "work" / "building.json", {}) or {}
    shared = bool(bi.get("shared_walls"))
    src = before if before.is_file() else model                      # the TRELLIS original (not cut at walls)
    t0 = time.time()
    j, _, binv = st.read_glb(src)
    V, T = st.glb_triangles(j, binv)
    P = to_enu(sample(V, T, 40, 600_000, np.random.default_rng(0)))
    P = P[P[:, 2] > P[:, 2].min() + 0.5]
    out = dict(ok=True, source=src.name)
    outdir = d / "work" / "fit_place"
    outdir.mkdir(parents=True, exist_ok=True)

    rings = st.outline_rings(info)
    plan = Plan(rings[0], float((info.get("outline") or {}).get("long_side_bearing_deg", 0.0))) if rings else None
    if plan is not None:
        occ = plan.occ(P[:, :2] @ plan.R.T)
        piv = (np.c_[plan.gx[occ], plan.gy[occ]].mean(0)) @ plan.R   # middle of the ground plan (e, n)
    else:
        piv = P[:, :2].mean(0)

    # 1. turn
    turn = 0.0
    tc_path = outdir / "turn_check.json"
    tc = read_json(tc_path)
    fresh = bool(tc and tc.get("ok") and tc.get("source") == src.name and tc.get("source_stamp") == stamp(src))
    if a.no_turn:
        out["turn"] = "not checked (--no-turn)"
    else:
        if not fresh and bpy is not None:
            tc = turn_check(d, name, info, src, piv, outdir, a)
            fresh = bool(tc.get("ok"))
            write_json(tc_path, tc)
        if a.render_only:
            out.update(turn_check=tc, turn="pictures made (--render-only)", seconds=round(time.time() - t0, 1))
            return out
        if not fresh:
            out["turn"] = (tc or {}).get("message") or ("not checked: no pictures of this model yet - run in Blender "
                                                        "(it renders the model from the photo's camera)")
        else:
            piv = np.array(tc["pivot_en"])
            if not a.no_dino and not tc.get("dino") and dino() is not None:
                try:
                    dn_name, tc["dino"] = dino_scores(d / tc["photo"].replace("\\", "/"), {c: outdir / f"{name}_t{c:03d}.png"
                                                                         for c in (0, 90, 180, 270)})
                    tc["dino_model"] = dn_name
                    write_json(tc_path, tc)
                except Exception as ex:
                    log(f"  DINO failed ({type(ex).__name__}: {ex}) - picture scores only")
            out["turn_check"] = tc
            best, why = decide_turn(tc, a) if not a.no_dino else decide_turn(dict(tc, dino=None), a)
            if best and plan is not None:                            # ground plan must not fit clearly worse
                i0 = fit_plan(P[:, :2] @ plan.R.T, plan, a)["iou"]
                Pt = apply_enu(P, turn_matrix(best, piv))
                i1 = fit_plan(Pt[:, :2] @ plan.R.T, plan, a)["iou"]
                out["turn_plan_iou"] = {"0": i0, str(best): i1}
                if i1 < i0 - a.plan_tol:
                    why = f"photo says {best} deg ({why}) but the ground plan fits the outline worse ({i0:.2f} -> {i1:.2f}) - kept"
                    best = 0
            if best:
                turn = float(best if best <= 180 else best - 360)
                out["turn"] = f"turned {turn:+.0f} deg: the photo's side now faces its camera ({why})"
            else:
                out["turn"] = why
    M = turn_matrix(turn, piv)
    P = apply_enu(P, M)

    # 2. size
    if plan is None:
        out["fit"] = "no OSM outline - size kept"
    elif a.no_fit:
        out["fit"] = "not fitted (--no-fit)"
    else:
        area = float(plan.inside.sum() * CELL * CELL)
        if area > a.max_area and not a.force_fit:
            out["fit"] = f"not fitted: outline {area:.0f} m2 > {a.max_area:.0f} (a complex of several houses?) - --force-fit"
        else:
            PL = np.c_[P[:, :2] @ plan.R.T, P[:, 2]]
            f = fit_plan(PL[:, :2], plan, a)
            if f["iou"] - f["iou_before"] < a.min_gain:
                out["fit"] = f"already fits (outline overlap {f['iou_before']:.2f}, best {f['iou']:.2f})"
            else:
                F = plan_matrix(plan, f, 1.0)
                # height: NRW mesh inside its own outline vs the model, same measure (highest 2 % of the cells)
                kz, hnote = 1.0, None
                guide = d / "work" / "guide" / f"{name}_guide.glb"
                if guide.is_file():
                    gj, _, gb = st.read_glb(guide)
                    gV, gT = st.glb_triangles(gj, gb)
                    G = to_enu(sample(gV, gT, 60, 400_000, np.random.default_rng(1)))
                    zg = plan.top(np.c_[G[:, :2] @ plan.R.T, G[:, 2]])
                    P2 = apply_enu(P, F)
                    zm = plan.top(np.c_[P2[:, :2] @ plan.R.T, P2[:, 2]])
                    g_in, m_in = zg[plan.core & ~np.isnan(zg)], zm[plan.core & ~np.isnan(zm)]
                    if len(g_in) > 20 and len(m_in) > 20:
                        hg, hm = float(np.percentile(g_in, 98)), float(np.percentile(m_in, 98))
                        k = hg / hm if hm > 1 else 1.0
                        if abs(hg - hm) >= 0.5 and a.height_range[0] <= k <= a.height_range[1]:
                            kz = k
                        hnote = dict(nrw_m=round(hg, 2), model_m=round(hm, 2), factor=round(kz, 3))
                F = plan_matrix(plan, f, kz)
                M = F @ M
                out["fit"] = dict({k: v for k, v in f.items() if k != "centre"}, height=hnote)
    out["seconds"] = round(time.time() - t0, 1)
    changed = not np.allclose(M, np.eye(4), atol=1e-6)
    out["changed"] = bool(changed)
    if changed:
        W = C_ENU2GL @ M @ np.linalg.inv(C_ENU2GL)
        rec = dict(when=time.strftime("%Y-%m-%d %H:%M:%S"), turn_deg=turn,
                   fit={k: v for k, v in out["fit"].items() if k in ("scale_along", "scale_across", "shift_m", "height")}
                   if isinstance(out.get("fit"), dict) else None,
                   matrix_gltf=[round(float(x), 6) for x in W.ravel()])
        files = [model] + ([before] if before.is_file() else []) + ([low] if low.is_file() and not shared else [])
        for f_ in files:
            bake(f_, W, rec, a.dry_run)
        out["files"] = [f_.name for f_ in files]
        if low.is_file() and shared:
            out["next"] = f"row building: make the low poly again - python mapgen_auto.py {info.get('osm', {}).get('type', 'way')}/{info.get('osm', {}).get('id', name)} --redo join"
        if not a.dry_run:
            nj_p = d / f"{name}.json"
            nj = read_json(nj_p)
            if nj and isinstance(nj.get("model"), dict):
                nj["model"]["fit_place"] = rec
                write_json(nj_p, nj)
            stp = d / "work" / "status.json"
            stj = read_json(stp)
            if stj and isinstance(stj.get("trellis", {}).get("result"), dict):
                stj["trellis"]["result"]["fit_place"] = rec
                write_json(stp, stj)
    write_json(outdir / "fit_place.json", out) if not a.dry_run else None
    return out


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="*", help="OSM ids (way/123 or 123) or folder names under buildings\\")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--buildings", default=str(HERE / "buildings"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-turn", action="store_true", help="no photo check of the turn")
    ap.add_argument("--no-fit", action="store_true", help="no size fit onto the OSM outline")
    ap.add_argument("--render-only", action="store_true", help="only make the pictures (Blender), compare later")
    ap.add_argument("--no-dino", action="store_true", help="compare with the picture scores only")
    ap.add_argument("--dino-margin", type=float, default=0.08, help="with DINO: a turn is taken when DINO scores it "
                    "this much better than the current one (Rathaus 180 deg: +0.14, Kamp 9: +0.27; others <= +0.03) ...")
    ap.add_argument("--margin-with-dino", type=float, default=0.15, help="... and the picture score at least this much")
    ap.add_argument("--margin", type=float, default=0.4, help="without DINO: a turn is taken when its picture scores "
                    "this much better (scores about -1..3; Rathaus 180: +0.60, Kamp 9: +0.44..0.67, Kamp 13 0.30 wrong)")
    ap.add_argument("--plan-tol", type=float, default=0.08, help="... and its ground plan's overlap with the outline "
                    "is at most this much lower")
    ap.add_argument("--scale-range", type=float, nargs=2, default=[0.75, 1.25])
    ap.add_argument("--height-range", type=float, nargs=2, default=[0.85, 1.15])
    ap.add_argument("--max-shift", type=float, default=3.0)
    ap.add_argument("--min-gain", type=float, default=0.03, help="fit only when the overlap gets this much better")
    ap.add_argument("--max-area", type=float, default=2500.0)
    ap.add_argument("--force-fit", action="store_true")
    ap.add_argument("--report")
    a = ap.parse_args(argv)
    bdir = Path(a.buildings).resolve()
    names = []
    if a.all:
        names = sorted(p.name for p in bdir.iterdir() if p.is_dir() and (p / f"{p.name}.glb").is_file())
    for it in a.items:
        n = st.resolve(it, bdir)
        if n is None:
            log(f"{it}: no such building in {bdir}")
            continue
        if n not in names:
            names.append(n)
    if not names:
        ap.print_help()
        return 1
    report = {}
    for n in names:
        log(f"{n}:")
        try:
            r = place_building(bdir, n, a)
        except Exception as ex:                                      # one building never stops the others
            r = dict(ok=False, message=f"{type(ex).__name__}: {ex}")
        report[n] = r
        if not r.get("ok"):
            log(f"  {r.get('message')}")
            continue
        tc = r.get("turn_check") or {}
        if tc.get("scores"):
            log("  photo vs model from its camera: " + ", ".join(f"{k} deg {v:.2f}" for k, v in tc["scores"].items())
                + (("; DINO " + ", ".join(f"{k} deg {v:.3f}" for k, v in tc["dino"].items())) if tc.get("dino") else ""))
        log(f"  turn: {r.get('turn')}")
        if a.render_only:
            continue
        f = r.get("fit")
        if isinstance(f, dict):
            h = f.get("height") or {}
            log(f"  size: along x{f['scale_along']:.2f}, across x{f['scale_across']:.2f}, shift {f['shift_m'][0]:+.1f} / "
                f"{f['shift_m'][1]:+.1f} m; outline overlap {f['iou_before']:.2f} -> {f['iou']:.2f}"
                + (f"; height x{h['factor']:.3f} (NRW {h['nrw_m']:.1f} m, model {h['model_m']:.1f} m)" if h else ""))
        else:
            log(f"  size: {f}")
        if r.get("changed"):
            log(f"  {'would change' if a.dry_run else 'changed'}: {', '.join(r.get('files', []))}")
            if r.get("next"):
                log(f"  {r['next']}")
        log(f"  ({r.get('seconds')} s)")
    if a.report:
        write_json(a.report, report)
    return 0


if __name__ == "__main__":
    code = main()
    if bpy is None:
        sys.exit(code)
