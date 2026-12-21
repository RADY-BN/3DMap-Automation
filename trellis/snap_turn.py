r"""snap_turn.py - turn finished buildings about "up" so their walls run like the OSM outline's walls.

TRELLIS decides itself how a building stands in its grid; trellis_lod2.py turns it back by matching it to the NRW
mesh cut-out, which can miss by 20-30 deg when the cut-out is messy (trees, terrace) - Abtsbrede 43 (way/261916732)
came out turned ~25 deg. This script measures the wall direction of the model (area-weighted wall normals) and of
the OSM outline (length-weighted edges), both modulo 90 deg, and turns the model by the difference about its own
centre. Position and size stay as they are. A turn of 90 / 180 / 270 deg more is only taken when it makes the
whole shape clearly fit the NRW mesh cut-out better in 3D (towers, facade, wings); without a cut-out, when the
ground-floor walls clearly fit the OSM outline better. For plain rectangles the smallest turn is kept.

The turn goes into the GLB's top-level node transform (the mesh data is not touched); Blender, blender_lowpoly.py,
place_buildings.py and Unreal apply it. Running it again measures again: an already snapped model stays as it is.
Buildings without clear wall directions (round, many angles) are left alone.

Run from the Automation folder (Windows Python with numpy, or Blender's Python):
    python trellis\snap_turn.py way/261916732 way/205640411 way/261916110     <name>.glb and <name>_lowpoly.glb
    python trellis\snap_turn.py --all                                          every building in buildings\
    python trellis\snap_turn.py 261916732 --dry-run                            only measure and print
    blender -b --factory-startup -P trellis\snap_turn.py -- --all              without numpy in this Python

    --ref osm|guide    what the walls are turned to (default osm; guide = NRW mesh cut-out, used anyway when the
                       building has no OSM outline)
    --model-only       only <name>.glb (mapgen_auto.py: the low poly is made afterwards from the turned model)
    --report FILE      results as JSON (mapgen_auto.py reads it; then status.json / <name>.json are not touched)
    --buildings DIR    default: buildings\ next to this script

mapgen_auto.py runs it on every new TRELLIS model (--no-turn-snap to skip). Frames: GLB X east, Y up, -Z north,
origin = OSM outline centre (as written by nrw_building.py / trellis_lod2.py).
"""
import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]                         # the Automation folder (this script is in trellis)
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]   # (scripts in procedural\, data\, trellis\)
WALL_NZ = 0.3          # a face is a wall if its normal's up part is below this
PEAK_WIN = 5.0         # deg: wall area within this of the peak counts as "on the main direction"
MIN_SHARE_MODEL = 0.35 # model walls on the main direction (mod 90) - else no clear direction, not turned
MIN_SHARE_REF = 0.5    # same for the reference (OSM outline / cut-out)
FLIP_BETTER = 0.75     # a turn of +-90/180 deg more is taken only if the walls' distance to the outline drops below
FLIP_MIN_M = 0.4       # this share of the smallest turn's AND by at least this many metres
FLIP_3D_BETTER = 0.8   # with the NRW cut-out: +-90/180 more only if the model's whole shape (3D, roofs and towers
FLIP_3D_MIN_M = 0.3    # included) lies this much closer to the cut-out. The ground floor alone vs the OSM outline
                       # flipped the Marktkirche 180 deg (way/36071966, 2026-11-23): TRELLIS had added a courtyard
                       # at the back that landed on the outline's attached-building edge.
MIN_TURN = 0.3         # deg: smaller turns are not worth writing


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- GLB

def read_glb(path):
    data = Path(path).read_bytes()
    magic, ver, length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        raise ValueError(f"{path}: not a GLB")
    clen, ctype = struct.unpack_from("<II", data, 12)
    j = json.loads(data[20:20 + clen].decode("utf-8"))
    rest = data[20 + clen:]                       # BIN chunk (and anything after), kept byte for byte
    binv = None
    if len(rest) >= 8:
        blen, btype = struct.unpack_from("<II", rest, 0)
        if btype == 0x004E4942:
            binv = memoryview(rest)[8:8 + blen]
    return j, rest, binv


def write_glb(path, j, rest):
    js = json.dumps(j, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    js += b" " * (-len(js) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + len(rest)) + struct.pack("<II", len(js), 0x4E4F534A)
    tmp = Path(str(path) + ".part")
    tmp.write_bytes(out + js + rest)
    try:
        os.replace(tmp, path)
    except PermissionError:                       # a folder where files can't be replaced: write in place
        Path(path).write_bytes(out + js + rest)
        try:
            tmp.unlink()
        except OSError:
            pass


COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def accessor(j, binv, i):
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    if bv.get("buffer", 0) != 0 or binv is None:
        raise ValueError("only GLBs with one embedded buffer")
    dt = np.dtype(COMP[a["componentType"]])
    n, k = a["count"], NCOMP[a["type"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride") or dt.itemsize * k
    raw = np.frombuffer(binv, dtype=np.uint8, count=stride * (n - 1) + dt.itemsize * k, offset=off)
    if stride == dt.itemsize * k:
        return raw.view(dt).reshape(n, k)
    return np.lib.stride_tricks.as_strided(raw.view(dt), shape=(n, k), strides=(stride, dt.itemsize)).copy()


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


def set_node_matrix(n, M):
    """store M as translation / rotation / scale (no shear here: only turns about up are added)"""
    for k in ("matrix", "translation", "rotation", "scale"):
        n.pop(k, None)
    s = np.linalg.norm(M[:3, :3], axis=0)
    R = M[:3, :3] / s
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        q = [(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w]
    else:                                         # 180 deg: axis from the largest diagonal entry
        i = int(np.argmax(np.diag(R)))
        jj, kk = (i + 1) % 3, (i + 2) % 3
        r = math.sqrt(max(0.0, 1 + R[i, i] - R[jj, jj] - R[kk, kk]))
        q = [0.0, 0.0, 0.0, 0.0]
        q[i] = r / 2
        q[jj] = (R[jj, i] + R[i, jj]) / (2 * r)
        q[kk] = (R[kk, i] + R[i, kk]) / (2 * r)
        q[3] = (R[kk, jj] - R[jj, kk]) / (2 * r)
    q = np.array(q) / np.linalg.norm(q)
    if not np.allclose(M[:3, 3], 0, atol=1e-7):
        n["translation"] = [float(v) for v in M[:3, 3]]
    if not np.allclose(q, [0, 0, 0, 1], atol=1e-9):
        n["rotation"] = [float(v) for v in q]
    if not np.allclose(s, 1, atol=1e-7):
        n["scale"] = [float(v) for v in s]


def glb_triangles(j, binv):
    """all triangles of the default scene in its frame: V (n, 3), T (m, 3)"""
    Vs, Ts, base = [], [], 0
    scene = j["scenes"][j.get("scene", 0)]

    def walk(i, parent):
        nonlocal base
        n = j["nodes"][i]
        M = parent @ node_matrix(n)
        if "mesh" in n:
            for p in j["meshes"][n["mesh"]]["primitives"]:
                if p.get("mode", 4) != 4 or "POSITION" not in p.get("attributes", {}):
                    continue
                if "KHR_draco_mesh_compression" in p.get("extensions", {}):
                    raise ValueError("Draco-compressed GLB")
                P = accessor(j, binv, p["attributes"]["POSITION"]).astype(float)
                idx = (accessor(j, binv, p["indices"]).reshape(-1) if "indices" in p
                       else np.arange(len(P))).astype(np.int64)
                Vs.append(P @ M[:3, :3].T + M[:3, 3])
                Ts.append(idx.reshape(-1, 3) + base)
                base += len(P)
        for c in n.get("children", []):
            walk(c, M)

    for r in scene["nodes"]:
        walk(r, np.eye(4))
    if not Vs:
        raise ValueError("no triangles")
    return np.concatenate(Vs), np.concatenate(Ts)


# ----------------------------------------------------------------------------- directions (mod 90)

def main_direction(ang_deg, weight):
    """peak of a weighted mod-90 angle histogram, refined by a circular mean around it; (deg, share near it)"""
    a = np.mod(ang_deg, 90.0)
    w = np.asarray(weight, float)
    if w.sum() <= 0:
        return None, 0.0
    h, _ = np.histogram(a, bins=180, range=(0, 90), weights=w)          # 0.5 deg bins, circular smoothing +-2 deg
    k = np.ones(9) / 9
    hs = np.convolve(np.r_[h[-4:], h, h[:4]], k, "valid")
    peak = (np.argmax(hs) + 0.5) * 0.5
    d = (a - peak + 45) % 90 - 45
    near = np.abs(d) <= PEAK_WIN
    if not near.any():
        return float(peak), 0.0
    th = np.radians(a[near] * 4)                                        # mod 90 -> full circle
    ang = math.degrees(math.atan2((w[near] * np.sin(th)).sum(), (w[near] * np.cos(th)).sum())) / 4
    return float(ang % 90), float(w[near].sum() / w.sum())


def second_direction(ang_deg, weight, first):
    """the next-strongest mod-90 direction more than PEAK_WIN away from first; (deg, share) or (None, 0)"""
    a = np.mod(ang_deg, 90.0)
    w = np.asarray(weight, float)
    away = np.abs((a - first + 45) % 90 - 45) > PEAK_WIN
    if not away.any() or w[away].sum() <= 0:
        return None, 0.0
    d, sh = main_direction(a[away], w[away])
    return d, sh * w[away].sum() / w.sum()


def wall_faces(V, T):
    """walls: centres (east, north, up), compass-plane normal angle (deg, from east towards north), area"""
    P = V[T]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    n = n / np.maximum(2 * area, 1e-12)[:, None]
    wall = (np.abs(n[:, 1]) < WALL_NZ) & (area > 0)
    c = P[wall].mean(1)
    en = np.c_[c[:, 0], -c[:, 2], c[:, 1]]                               # glTF x east, y up, -z north
    ang = np.degrees(np.arctan2(-n[wall, 2], n[wall, 0]))
    return en, ang, area[wall]


def outline_rings(info):
    o = (info or {}).get("outline") or {}
    rings = o.get("outer_m") or []
    if rings and isinstance(rings[0][0], (int, float)):                 # one ring given as a flat list of points
        rings = [rings]
    return [np.asarray(r, float) for r in rings if len(r) >= 3]


def outline_direction(rings):
    segs = np.concatenate([np.stack([r, np.roll(r, -1, 0)], 1) for r in rings])
    d = segs[:, 1] - segs[:, 0]
    L = np.linalg.norm(d, axis=1)
    ang, share = main_direction(np.degrees(np.arctan2(d[:, 1], d[:, 0])) + 90, L)   # +90: the edge's normal
    return ang, share, segs


def dist_to_segments(p, segs):
    a, b = segs[:, 0], segs[:, 1]
    ab = b - a
    t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None], 0, 1)
    q = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(p[:, None, :] - q, axis=-1).min(1)


def sample_tris(V, T, n, rng):
    """n points spread over the triangles by area"""
    a, b = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    w = 0.5 * np.linalg.norm(np.cross(a, b), axis=1)
    if w.sum() <= 0:
        return V[:1].copy()
    i = rng.choice(len(T), n, p=w / w.sum())
    r1, r2 = rng.random(n), rng.random(n)
    f = r1 + r2 > 1
    r1[f], r2[f] = 1 - r1[f], 1 - r2[f]
    return V[T[i, 0]] + r1[:, None] * a[i] + r2[:, None] * b[i]


def median_nearest(P, Q, chunk=256):
    """median distance from each point of P to its nearest point of Q (both n x 3)"""
    qq = (Q * Q).sum(1)
    out = np.empty(len(P))
    for s in range(0, len(P), chunk):
        p = P[s:s + chunk]
        d2 = (p * p).sum(1)[:, None] + qq[None, :] - 2.0 * (p @ Q.T)
        out[s:s + chunk] = np.sqrt(np.maximum(d2.min(1), 0.0))
    return float(np.median(out))


def rot2(deg):
    r = math.radians(deg)
    return np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])


# ----------------------------------------------------------------------------- one building

def measure(glb, info, ref, guide):
    j, rest, binv = read_glb(glb)
    V, T = glb_triangles(j, binv)
    en, ang, area = wall_faces(V, T)
    if area.sum() <= 0:
        return dict(ok=False, message="no walls found - not turned")
    m_dir, m_share = main_direction(ang, area)
    # pivot: centre of the walls in the lower part (ground floor; roofs / dormers / chimneys would pull it)
    z0 = float(V[:, 1].min())
    low = (en[:, 2] > z0 + 0.5) & (en[:, 2] < z0 + 3.0)
    sel = low if area[low].sum() > 0.2 * area.sum() else np.ones(len(area), bool)
    piv = (en[sel, :2] * area[sel, None]).sum(0) / area[sel].sum()
    rings = outline_rings(info)
    use = ref if rings or ref == "guide" else "guide"
    r_dir = r_share = None
    segs = None
    g_dir = g_share = None
    gV = gT = None
    if guide and Path(guide).is_file():
        gj, _, gb = read_glb(guide)
        gV, gT = glb_triangles(gj, gb)
        gen, gang, garea = wall_faces(gV, gT)
        gz0 = float(gV[:, 1].min())
        keep = gen[:, 2] > gz0 + 1.0                                     # not the ground strip around the house
        g_dir, g_share = main_direction(gang[keep], garea[keep])
    note = None
    if use == "osm":
        r_dir, r_share, segs = outline_direction(rings)
        # an outline with two wall directions (wings at an angle, or drawn sloppily, e.g. Abtsbrede 43: 13 and
        # 22 deg): take the one the NRW mesh cut-out agrees with
        d = segs[:, 1] - segs[:, 0]
        e_ang, e_len = np.degrees(np.arctan2(d[:, 1], d[:, 0])) + 90, np.linalg.norm(d, axis=1)
        r2, s2 = second_direction(e_ang, e_len, r_dir)
        if r2 is not None and s2 >= 0.5 * r_share and g_dir is not None and g_share >= 0.3:
            near = lambda x: abs((x - g_dir + 45) % 90 - 45)
            if near(r2) < near(r_dir):
                note = f"outline has walls at {r_dir:.1f} and {r2:.1f} deg; took {r2:.1f} (NRW mesh: {g_dir:.1f})"
                r_dir, r_share = r2, s2
            else:
                note = f"outline has walls at {r_dir:.1f} and {r2:.1f} deg; took {r_dir:.1f} (NRW mesh: {g_dir:.1f})"
            r_share = max(r_share, MIN_SHARE_REF)                         # two clear directions, one confirmed
    else:
        r_dir, r_share = g_dir, g_share
        if rings:
            segs = outline_direction(rings)[2]
    res = dict(ref=use, model_walls_deg=round(m_dir, 2), model_share=round(m_share, 3),
               **({"note": note} if note else {}),
               ref_walls_deg=None if r_dir is None else round(r_dir, 2),
               ref_share=None if r_share is None else round(r_share, 3), pivot_en=[round(float(v), 3) for v in piv])
    if r_dir is None:
        return dict(res, ok=False, message="no reference (no OSM outline, no cut-out) - not turned")
    if m_share < MIN_SHARE_MODEL:
        return dict(res, ok=False, message=f"model walls have no clear direction ({m_share:.0%}) - not turned")
    if r_share < MIN_SHARE_REF:
        return dict(res, ok=False, message=f"{use} walls have no clear direction ({r_share:.0%}) - not turned")
    base = (r_dir - m_dir + 45) % 90 - 45                                 # smallest turn, -45..45
    cands = [base + 90 * k for k in (0, 1, -1, 2)]
    score = {}
    if segs is not None:                                                 # walls of the ground floor vs the outline
        pts, w = en[sel, :2], area[sel]
        if len(pts) > 4000:
            pick = np.random.default_rng(0).choice(len(pts), 4000, replace=False, p=w / w.sum())
            pts = pts[pick]
        sl = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
        oc = (segs.mean(1) * sl[:, None]).sum(0) / sl.sum()                # centre of the outline's walls
        for c in cands:
            p = (pts - piv) @ rot2(c).T
            p = p - p.mean(0) + oc                                       # shape only, not position
            score[c] = float(np.median(dist_to_segments(p, segs)))
    turn = cands[0]
    score3 = {}
    if gV is not None and len(gT):                                       # the whole shape vs the NRW cut-out (3D):
        rng = np.random.default_rng(1)                                   # decides +-90 / 180 when there is one
        Pm = sample_tris(V, T, 3000, rng)
        Pg = sample_tris(gV, gT, 20000, rng)
        pv = np.array([piv[0], 0.0, -piv[1]])                            # (east, north) -> glTF (x, y, z)
        for c in cands:
            r = math.radians(c)
            Ry = np.array([[math.cos(r), 0, math.sin(r)], [0, 1, 0], [-math.sin(r), 0, math.cos(r)]])
            score3[c] = median_nearest((Pm - pv) @ Ry.T + pv, Pg)       # turned in place (fitted there)
        best = min(score3, key=score3.get)
        if (best != cands[0] and score3[best] < FLIP_3D_BETTER * score3[cands[0]]
                and score3[cands[0]] - score3[best] > FLIP_3D_MIN_M):
            turn = best
        if score:
            ob = min(score, key=score.get)
            if ob != turn and ob != cands[0] and score[ob] < FLIP_BETTER * score[cands[0]]:
                res["note"] = ((res.get("note") + "; ") if res.get("note") else "") + (
                    f"OSM ground floor suggested {ob:+.1f} deg, the NRW cut-out (3D) did not - kept {turn:+.1f}")
    elif score:
        best = min(score, key=score.get)
        if best != cands[0] and score[best] < FLIP_BETTER * score[cands[0]] and score[cands[0]] - score[best] > FLIP_MIN_M:
            turn = best
    res.update(ok=True, turn_deg=round(float(turn), 2),
               fit_m={f"{c:+.1f}": round(s, 2) for c, s in score.items()} if score else None,
               fit3d_m={f"{c:+.1f}": round(s, 2) for c, s in score3.items()} if score3 else None)
    return res


def apply_turn(glb, deg, piv):
    """add a turn of deg (counter-clockwise seen from above) about the point piv (east, north) to the GLB"""
    j, rest, _ = read_glb(glb)
    r = math.radians(deg)
    R = np.eye(4)
    R[0, 0], R[0, 2], R[2, 0], R[2, 2] = math.cos(r), math.sin(r), -math.sin(r), math.cos(r)   # about +Y (up)
    p = np.array([piv[0], 0.0, -piv[1]])                                 # (east, north) -> glTF (x, y, z)
    M = np.eye(4)
    M[:3, :3] = R[:3, :3]
    M[:3, 3] = p - R[:3, :3] @ p
    scene = j["scenes"][j.get("scene", 0)]
    for i in scene["nodes"]:
        n = j["nodes"][i]
        set_node_matrix(n, M @ node_matrix(n))
        ex = n.setdefault("extras", {})
        ex["turn_snap_deg"] = round(float(ex.get("turn_snap_deg", 0.0)) + deg, 3)
    write_glb(glb, j, rest)
    return M


# ----------------------------------------------------------------------------- buildings

def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(p, data):
    tmp = Path(str(p) + ".part")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def resolve(item, bdir):
    index = read_json(bdir / "index.json", {})
    s = item.strip().rstrip("/\\")
    if (bdir / s).is_dir():
        return s
    p = Path(s)
    if p.is_dir() and (p / f"{p.name}.glb").exists():
        return p.name
    keys = [s] if "/" in s else [f"way/{s}", f"relation/{s}"]
    for k in keys:
        if k in index:
            return index[k]
    return None


def snap_building(bdir, name, a):
    d = bdir / name
    model, low = d / f"{name}.glb", d / f"{name}_lowpoly.glb"
    info = read_json(d / "work" / "building.json") or read_json(d / f"{name}.json") or {}
    guide = d / "work" / "guide" / f"{name}_guide.glb"
    if not model.is_file():
        return dict(ok=False, message=f"no model {model.name} - not turned")
    t0 = time.time()
    m = measure(model, info, a.ref, guide)
    out = dict(m, files={})
    if not m.get("ok"):
        return out
    turn = m["turn_deg"]
    msg = (f"walls {m['model_walls_deg']:.1f} deg, {m['ref']} {m['ref_walls_deg']:.1f} deg (mod 90) -> "
           + (f"turned {turn:+.1f} deg" if abs(turn) >= MIN_TURN else "already right"))
    if m.get("note"):
        msg += f"; {m['note']}"
    out["turned_deg"] = round(turn, 2) if abs(turn) >= MIN_TURN else 0.0
    if abs(turn) >= MIN_TURN and not a.dry_run:
        apply_turn(model, turn, m["pivot_en"])
        out["files"]["model"] = model.name
    if low.is_file() and not a.model_only:                               # the low poly measured on its own:
        lm = measure(low, info, a.ref, guide)                            # same 90-deg choice as the model
        if lm.get("ok"):
            lt = lm["turn_deg"] - m["turn_deg"]
            lt = m["turn_deg"] + ((lt + 45) % 90 - 45)
            if abs(lt) >= MIN_TURN and not a.dry_run:
                apply_turn(low, lt, lm["pivot_en"])
                out["files"]["lowpoly"] = low.name
            out["lowpoly_turned_deg"] = round(lt, 2) if abs(lt) >= MIN_TURN else 0.0
    if a.dry_run:
        msg += " (dry run: nothing written)"
    out.update(message=msg, when=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t0, 1))
    if not a.report and not a.dry_run and out["files"]:                  # standalone: keep the building's json
        st_p = d / "work" / "status.json"                                # in step with the files
        st = read_json(st_p)
        rec = {k: out[k] for k in ("turned_deg", "lowpoly_turned_deg", "ref", "model_walls_deg", "ref_walls_deg",
                                   "when") if k in out}
        if st and isinstance(st.get("trellis", {}).get("result"), dict):
            prev = st["trellis"]["result"].get("turn_snap") or {}
            rec["total_deg"] = round(prev.get("total_deg", 0.0) + rec.get("turned_deg", 0.0), 2)
            st["trellis"]["result"]["turn_snap"] = rec
            write_json(st_p, st)
        nj_p = d / f"{name}.json"
        nj = read_json(nj_p)
        if nj and isinstance(nj.get("model"), dict):
            nj["model"]["turn_snap"] = rec
            write_json(nj_p, nj)
    return out


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="*", help="OSM ids (way/123 or 123) or folder names under buildings\\")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--ref", choices=["osm", "guide"], default="osm")
    ap.add_argument("--model-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report")
    ap.add_argument("--buildings", default=str(HERE / "buildings"))
    a = ap.parse_args(argv)
    bdir = Path(a.buildings).resolve()
    names = []
    if a.all:
        names = sorted(p.name for p in bdir.iterdir() if p.is_dir() and (p / f"{p.name}.glb").is_file())
    for it in a.items:
        n = resolve(it, bdir)
        if n:
            names.append(n)
        else:
            log(f"{it}: not found in {bdir}")
    if not names:
        ap.error("give OSM ids / folder names, or --all")
    report, bad = {}, 0
    for n in dict.fromkeys(names):
        try:
            r = snap_building(bdir, n, a)
        except Exception as e:                                           # one broken file must not stop the rest
            r = dict(ok=False, message=f"{type(e).__name__}: {e} - not turned")
        report[n] = r
        bad += 0 if r.get("ok") else 1
        extra = f" | low poly {r['lowpoly_turned_deg']:+.1f} deg" if r.get("lowpoly_turned_deg") else ""
        log(f"{n}: {r['message']}{extra}")
    if a.report:
        write_json(a.report, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
