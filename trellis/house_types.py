r"""
house_types.py - a small library of house TYPES made from finished TRELLIS models, so ordinary buildings can share a
few models and still not all look the same. A type is a recipe: a source model + a slightly different shape (roof
pitch, wall height) + a wall colour + a roof colour. row_join.py --types <library> then gives every house of a run
one of the types at random (stable per OSM id, never the same type as the house next to it, mirrored at random),
fits it onto that house's outline and NRW height, joins the row and recolours the texture.

    python trellis\house_types.py make schiller --from 261526283 261526282 262040471 --count 5
    python trellis\house_types.py make schiller --from 261526283 261526282 262040471 --count 5 --seed 7     another draw
    python trellis\house_types.py show schiller
    python mapgen_auto.py way/261526282 way/261526283 way/262040470 way/262040471 --redo join --join-args "--types schiller"

    -> types\<library>.json   the recipes (edit by hand if one should change: colours as sRGB 0-1)
       types\config.json      palettes and ranges the recipes are drawn from (written with defaults on the first
                              run; edit it, then make the library again)

Sources: OSM ids or folder names under buildings\; the TRELLIS original of each (work\trellis\<name>_before_join.glb,
or <name>.glb if it was never joined). Types are spread over the sources in turn. Shape: the walls (up to the eaves,
found from the sloped roof faces) are scaled by wall_height, the roof above the eaves by roof_pitch; the outline fit
in row_join then sets the whole height to the real one, so these change the proportions (lower walls + steeper roof
...). Flat roofs: roof_pitch is not used. Colour: texels of wall faces (above 0.9 m, up to the eaves) and of roof faces (above the eaves) that have the hue of
the model's own plaster / tiles get the new colour, the texture's light and dark kept (a bit softened); windows,
glass, doors, frames and sills in other colours, dormer cladding and the plinth keep theirs.
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]                         # the Automation folder (this script is in trellis)
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]   # (scripts in procedural\, data\, trellis\)

DEFAULT_CONFIG = {
    "note": "palettes (sRGB 0-1) and ranges house_types.py draws the types from; edit, then run 'make' again",
    "wall_colours": {
        "white": [0.93, 0.92, 0.88], "cream": [0.93, 0.88, 0.76], "sand": [0.85, 0.77, 0.62],
        "pale yellow": [0.93, 0.86, 0.60], "light grey": [0.78, 0.78, 0.76], "pale terracotta": [0.86, 0.69, 0.57],
        "blue grey": [0.75, 0.79, 0.82]},
    "roof_colours": {
        "red": [0.55, 0.20, 0.14], "brown": [0.38, 0.22, 0.16], "anthracite": [0.23, 0.23, 0.25],
        "terracotta": [0.66, 0.33, 0.20], "dark red": [0.42, 0.13, 0.11]},
    "roof_pitch": [0.85, 1.2],
    "wall_height": [0.93, 1.07],
}


def log(*a):
    print(*a, flush=True)


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def stable_random(*keys):
    """a number in [0, 1) that only depends on the keys (same street, same draw, on every run)"""
    h = hashlib.sha256("|".join(str(k) for k in keys).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def types_dir(buildings_root):
    return Path(buildings_root).resolve().parent / "types"


def library_path(name_or_path, buildings_root):
    p = Path(name_or_path)
    if p.suffix == ".json" and p.is_file():
        return p
    return types_dir(buildings_root) / f"{name_or_path}.json"


def source_model(root, name):
    """the TRELLIS original of a finished building: <name>.glb while it was never joined (also right after TRELLIS
    made it again), else the original kept by row_join.py"""
    d = Path(root) / name
    m = d / f"{name}.glb"
    if m.is_file():
        try:
            data = m.read_bytes()[:4_000_000]
            n = struct.unpack_from("<I", data, 12)[0]
            joined = b'"row_join"' in data[20:20 + n]
        except (OSError, struct.error):
            joined = True
        if not joined:
            return m
    b = d / "work" / "trellis" / f"{name}_before_join.glb"
    return b if b.is_file() else None


# ----------------------------------------------------------------------------- shape

def eave_height(V, T, top, cell=0.25):
    """height where the main sloped roof starts (top for a flat roof): the roof seen from above (the topmost
    faces), followed down from the ridge as long as it goes on without a gap - porch roofs, bay roofs and sills
    below a gap do not count"""
    P = V[T]
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    ar = np.linalg.norm(fn, axis=1) / 2
    nz = fn[:, 2] / np.maximum(2 * ar, 1e-12)
    zc = P[:, :, 2].mean(1)
    anz = np.abs(nz)                                                   # some faces are wound backwards
    sl = (anz > 0.3) & (anz < 0.97) & (zc > 0.3 * top)
    if ar[sl].sum() < 0.1 * ar[(anz > 0.3) & (zc > 0.3 * top)].sum() or sl.sum() < 50:
        return top, False
    ij = np.floor(P[:, :, :2].mean(1) / cell).astype(np.int64)
    key = (ij[:, 0] - ij[:, 0].min()) * (ij[:, 1].max() - ij[:, 1].min() + 1) + (ij[:, 1] - ij[:, 1].min())
    topz = np.full(key.max() + 1, -np.inf)
    np.maximum.at(topz, key, zc)
    seen = sl & (zc >= topz[key] - 0.3)                                 # sloped and seen from above
    z, w = zc[seen], ar[seen]
    if w.sum() <= 0:
        return top, False
    bins = np.floor(z / cell).astype(int)
    hist = np.bincount(bins - bins.min(), weights=w)
    filled = hist > 0.002 * w.sum()
    k = len(hist) - 1
    while k >= 0 and not filled[k]:
        k -= 1
    gap = 0
    lowest = k
    while k >= 0 and gap <= int(round(0.5 / cell)):                    # down from the ridge, gaps up to 0.5 m
        if filled[k]:
            lowest, gap = k, 0
        else:
            gap += 1
        k -= 1
    zl = (lowest + bins.min()) * cell
    main = z >= zl
    o = np.argsort(z[main])
    c = np.cumsum(w[main][o]) / w[main].sum()
    return float(z[main][o][np.searchsorted(c, 0.02)]), True        # 2 % of the main roof: stray faces


def apply_shape(model, ground, wall_height, roof_pitch):
    """walls scaled by wall_height, roof above the eaves by roof_pitch (heights from `ground`); returns the eave"""
    V, T = model.triangles()
    top = float(np.percentile(V[:, 2] - ground, 99.5))
    He, pitched = eave_height(V - [0, 0, ground], T, top)
    kr = roof_pitch if pitched else 1.0
    for p in model.prims:
        z = p["V"][:, 2] - ground
        low = z <= He
        nz = np.where(low, z * wall_height, He * wall_height + (z - He) * kr)
        p["V"] = p["V"].copy()
        p["V"][:, 2] = ground + nz
        if p["N"] is not None:
            N = p["N"].copy()
            N[:, 2] /= np.where(low, wall_height, kr)
            p["N"] = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return He, pitched


# ----------------------------------------------------------------------------- colour

def write_png(rgb):
    """(h, w, 3) uint8 -> PNG bytes (no Pillow needed)"""
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgb.reshape(h, w * 3)], 1).tobytes()

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _texel_labels(prim, img_shape, face_label):
    """label map (h, w): 0 none, else the label of the faces whose uv triangles cover the texel"""
    h, w = img_shape
    UV = prim["UV"][prim["T"]]                                         # (t, 3, 2)
    lab = np.zeros((h, w), np.uint8)
    bc = np.array([(i / 4, j / 4, 1 - i / 4 - j / 4) for i in range(5) for j in range(5 - i)])   # 15 points
    for L in np.unique(face_label[face_label > 0]):
        sel = np.flatnonzero(face_label == L)
        for s in range(0, len(sel), 200_000):
            q = UV[sel[s:s + 200_000]]
            pts = np.einsum("pk,tkc->tpc", bc, q).reshape(-1, 2)
            x = np.clip((pts[:, 0] % 1.0) * w, 0, w - 1).astype(np.int64)
            y = np.clip((pts[:, 1] % 1.0) * h, 0, h - 1).astype(np.int64)
            lab[y, x] = L
    for _ in range(2):                                                 # 2 px more: gaps between samples, filtering
        grown = lab.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh = np.roll(np.roll(lab, dy, 0), dx, 1)
            grown = np.where(grown == 0, sh, grown)
        lab = grown
    return lab


def _topmost(P, zc, cell=0.25, tol=0.35):
    """faces that are (within tol) the highest surface where they are - seen from above"""
    ij = np.floor(P[:, :, :2].mean(1) / cell).astype(np.int64)
    key = (ij[:, 0] - ij[:, 0].min()) * (ij[:, 1].max() - ij[:, 1].min() + 1) + (ij[:, 1] - ij[:, 1].min())
    topz = np.full(key.max() + 1, -np.inf)
    np.maximum.at(topz, key, zc)
    return zc >= topz[key] - tol


def _in_wall_plane(V, P, fn, ground, eave, gap=0.25, k=720):
    """faces (P, fn) that stand in the plane of an outer wall (gables) - not set back from it (dormers).
    Outer wall = the outline of the vertices between 1 m and the eaves (its corner points, so exact for any
    direction)."""
    zv = V[:, 2] - ground
    wv = V[(zv > max(1.0, eave - 1.5)) & (zv < eave - 0.2), :2]        # the walls just below the eaves (not
    if len(wv) < 10:                                                    # the porches in front of them)
        wv = V[(zv > 1.0) & (zv < eave - 0.2), :2]
    res = np.zeros(len(P), bool)
    if len(wv) < 10:
        return res
    ang = np.arange(k) * 2 * np.pi / k
    U = np.stack([np.cos(ang), np.sin(ang)], 1)
    hull = wv[np.unique(np.argmax(wv @ U.T, axis=0))]                   # outline corners
    zc = P[:, :, 2].mean(1) - ground
    cand = np.flatnonzero(zc >= eave)
    h = fn[cand, :2] / np.maximum(np.linalg.norm(fn[cand, :2], axis=1, keepdims=True), 1e-12)
    c = P[cand, :, :2].mean(1)
    out = np.empty(len(cand))
    for i in range(0, len(cand), 20000):
        hh, cc = h[i:i + 20000], c[i:i + 20000]
        d = (cc * hh).sum(1)
        pr = hh @ hull.T
        out[i:i + 20000] = np.minimum(np.abs(pr.max(1) - d), np.abs(d - pr.min(1)))   # either winding
    res[cand] = out < gap
    return res


def recolour(model, ground, wall_colour, roof_colour, eave):
    """new wall / roof colour in the base colour texture of the model's biggest primitive (detail kept).
    Returns a note; the new texture is kept in model.image_override."""
    prim = max(model.prims, key=lambda p: len(p["T"]))
    if prim["UV"] is None:
        return "no uv - colour not changed"
    img = model.image(prim)
    if img is None:
        return "texture could not be read (no Pillow / Blender) - colour not changed"
    V, T = prim["V"], prim["T"]
    P = V[T]
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    nz = fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
    zc = P[:, :, 2].mean(1) - ground
    face = np.zeros(len(T), np.uint8)
    vert = np.abs(nz) < 0.35
    face[vert & (zc > 0.9) & (zc < eave + 0.3)] = 1                    # walls (above a plinth)
    face[vert & (zc >= eave + 0.3)] = 3                                # dormer sides, verges ...
    face[vert & (zc >= eave + 0.3) & _in_wall_plane(V, P, fn, ground, eave)] = 4   # gables (not dormers)
    face[(np.abs(nz) > 0.35) & (zc > 1.8) & _topmost(P, zc)] = 2        # roof: seen from above (porch roofs too,
                                                                        # not sills: the roof is above them)
    lab = _texel_labels(prim, img.shape[:2], face)
    out = img.copy()
    W3 = np.array([0.2126, 0.7152, 0.0722], np.float32)
    lum = img @ W3
    chroma = lambda c: c / np.maximum(c.sum(-1, keepdims=True), 1e-3)
    ch = chroma(img)
    notes = []
    own_wall = None
    for L, target, (full, none), what in ((1, wall_colour, (0.03, 0.08), "walls"), (2, roof_colour, (0.06, 0.12), "roof")):
        if target is None:
            continue
        m = (lab == 1) | (lab == 4) if L == 1 else lab == L
        if m.sum() < 100:
            notes.append(f"{what}: no texels found")
            continue
        glass = (lum < 0.12) | ((img[..., 2] > img[..., 0] + 0.05) & (img[..., 2] >= img[..., 1] - 0.02) & (lum < 0.8))
        px = img[m & ~glass] if (m & ~glass).sum() > 100 else img[m]
        if L == 1:                                                     # plaster: the brighter part of the walls
            pl = px @ W3
            own = np.median(px[pl >= np.percentile(pl, 35)], axis=0)
        else:
            own = np.median(px, axis=0)
        own_l = max(float(own @ W3), 1e-3)
        if L == 1:
            own_wall = own
        # same hue as the own plaster / tiles (any brightness): windows, frames in other colours, dormer
        # cladding, glass and plinth keep theirs
        dch = np.linalg.norm(ch - chroma(own[None, None, :]), axis=2)
        base = m & ~glass
        for widen in (1.0, 1.6, 2.5, 4.0):                              # roof tiles vary in hue: widen until
            f_, n_ = full * widen, none * widen                         # most of the roof is taken
            wgt = np.clip((n_ - dch) / (n_ - f_), 0.0, 1.0) * base
            if L == 1 or float((wgt > 0.5).sum()) >= 0.6 * float(base.sum()):
                break
        if L == 1:
            wgt *= np.clip((lum / own_l - 0.45) / 0.15, 0.0, 1.0)      # not the dark parts (glass, shadows)
        detail = np.clip(lum / own_l, 0.4, 1.8) ** 0.75                 # texture light / dark, a bit softer
        if L == 2:                                                      # roof: the whole roof (not glass) gets
            detail = wgt * detail + (1.0 - wgt)                         # the tiles - flashing / patches of other
            wgt = base.astype(np.float32)                               # colours plain, the tiles keep their detail
            up = ((lab == 3) | (lab == 4)) & ~glass                     # tiles on the upright faces above the eaves
            tiles = np.clip((n_ - dch) / (n_ - f_), 0.0, 1.0) * up      # (verges, dormer edges) too - only
            if own_wall is not None:                                    # what is nearer the tiles' hue than the
                dw = np.linalg.norm(ch - chroma(own_wall[None, None, :]), axis=2)   # plaster's
                tiles *= (dch < 0.7 * dw) & (dw > 0.08)
            wgt = np.maximum(wgt, tiles)
            detail = np.where(up, np.clip(lum / own_l, 0.4, 1.8) ** 0.75, detail)
        new = np.clip(np.asarray(target, np.float32)[None, None, :] * detail[..., None], 0.0, 1.0)
        out = out * (1 - wgt[..., None]) + new * wgt[..., None]
        notes.append(f"{what} {' '.join(f'{c:.2f}' for c in own)} -> {' '.join(f'{c:.2f}' for c in target)} "
                     f"({100 * float((wgt > 0.5).sum()) / img.shape[0] / img.shape[1]:.0f} % of the texture)")
    ti = model.j["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    ii = model.j["textures"][ti]["source"]
    model.image_override = getattr(model, "image_override", {})
    model.image_override[ii] = write_png(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8))
    return "; ".join(notes)


# ----------------------------------------------------------------------------- library

def make(a):
    root = Path(a.buildings)
    cfg_path = types_dir(root) / "config.json"
    cfg = read_json(cfg_path)
    if cfg is None:
        cfg = DEFAULT_CONFIG
        write_json(cfg_path, cfg)
        log(f"palettes and ranges: {cfg_path} (written with defaults - edit it to change what is drawn)")
    index = read_json(root / "index.json", {})
    sources = []
    for it in a.sources:
        s = it.strip().rstrip("/\\")
        name = s if (root / s).is_dir() else next((index[k] for k in ([s] if "/" in s else [f"way/{s}", f"relation/{s}"])
                                                    if k in index), None)
        if name is None or source_model(root, name) is None:
            log(f"{it}: no finished model in {root} - left out")
            continue
        if name not in sources:
            sources.append(name)
    if not sources:
        sys.exit("no source model found")
    walls, roofs = list(cfg["wall_colours"].items()), list(cfg["roof_colours"].items())
    rp, wh = cfg["roof_pitch"], cfg["wall_height"]
    rnd = lambda *k: stable_random(a.name, a.seed, *k)
    order = sorted(sources, key=lambda s: rnd("source", s))
    wall_order = sorted(range(len(walls)), key=lambda i: rnd("wall", i))
    roof_order = sorted(range(len(roofs)), key=lambda i: rnd("roof", i))
    types = []
    for i in range(a.count):
        wn, wc = walls[wall_order[i % len(walls)]]
        rn, rc = roofs[roof_order[i % len(roofs)]]
        types.append({"id": f"t{i + 1}", "source": order[i % len(order)],
                      "roof_pitch": round(rp[0] + (rp[1] - rp[0]) * rnd("pitch", i), 3),
                      "wall_height": round(wh[0] + (wh[1] - wh[0]) * rnd("walls", i), 3),
                      "wall_colour_name": wn, "wall_colour": wc, "roof_colour_name": rn, "roof_colour": rc})
    lib = {"name": a.name, "seed": a.seed, "sources": sources, "types": types,
           "note": "made by house_types.py; row_join.py --types " + a.name + " uses it"}
    out = library_path(a.name, root)
    write_json(out, lib)
    show_lib(lib)
    log(f"-> {out}")


def show_lib(lib):
    log(f"type library '{lib['name']}' (seed {lib['seed']}), {len(lib['types'])} types from {len(lib['sources'])} model(s):")
    for t in lib["types"]:
        log(f"  {t['id']}: {t['source']}, roof pitch x{t['roof_pitch']}, walls x{t['wall_height']}, "
            f"walls {t['wall_colour_name']}, roof {t['roof_colour_name']}")


def pick_types(lib, buildings, along):
    """one type per building: random but stable per OSM key, never the same as the one before it along the row;
    mirrored at random. buildings: list of (key, position along the row). -> {key: (type, mirror)}"""
    out, prev = {}, None
    ids = [t["id"] for t in lib["types"]]
    for key, _ in sorted(buildings, key=lambda kv: kv[1]):
        r = stable_random(lib["name"], lib["seed"], "pick", key)
        cand = sorted(ids, key=lambda i: stable_random(lib["name"], lib["seed"], "order", key, i))
        if prev is not None and len(cand) > 1:
            cand = [c for c in cand if c != prev]
        t = cand[int(r * len(cand)) % len(cand)]
        out[key] = (next(x for x in lib["types"] if x["id"] == t),
                    stable_random(lib["name"], lib["seed"], "mirror", key) < 0.5)
        prev = t
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="make a type library")
    m.add_argument("name")
    m.add_argument("--from", dest="sources", nargs="+", required=True, help="OSM ids / folder names of finished buildings")
    m.add_argument("--count", type=int, default=5)
    m.add_argument("--seed", type=int, default=1)
    m.add_argument("--buildings", default=str(HERE / "buildings"))
    s = sub.add_parser("show", help="print a type library")
    s.add_argument("name")
    s.add_argument("--buildings", default=str(HERE / "buildings"))
    a = ap.parse_args()
    if a.cmd == "make":
        make(a)
    else:
        lib = read_json(library_path(a.name, a.buildings))
        if lib is None:
            sys.exit(f"no type library {a.name}")
        show_lib(lib)


if __name__ == "__main__":
    main()
