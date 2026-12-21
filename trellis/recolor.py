r"""
recolor.py - give Qwen's redrawn picture the building's real colours back. Step 2b of mapgen_auto.py, in Blender
(only for its Python with numpy and its picture reader; nothing is rendered):

    blender.exe -b --factory-startup -P trellis\recolor.py -- <rendered.png> <qwen.png> <out.png>

Qwen redraws the building sharp but picks its own colours (the Dom's light sandstone came out dark and greenish,
the light Herz-Jesu-Kirche and the white Arosa tower red brick). The rendered picture of the NRW mesh is blurry
but has the real colours, and both show the same building from the same camera.

local (default when qwen_views.txt next to the Qwen picture gives its "fit crop"): the rendered picture is cut
    and scaled exactly like the picture Qwen got, so both line up pixel for pixel. Qwen's picture is split into
    its materials (6 colour groups: wall, roof, trim, glass ...) and each group is moved onto the real colour the
    rendered picture has under it - one change per material, so the flight day's sun and shade (bluish shaded
    walls, dark roof faces) are not copied in; trees in the rendered picture do not count. Brightness: one gain for
    the whole picture as in global, except for a group whose colour is plainly another (red brick drawn on light
    stone, Herz-Jesu-Kirche): it gets the real brightness too, and its texture's colour swing is toned down.
    (2026-11-30 morning version moved colour and brightness region by region: it copied the scan's sun and
    shade into the picture - textures looked patchy.)
global (no crop known): the average colour cast is moved onto the rendered one's and the brightness scaled so
    the bright (sunlit) parts match (80th percentile, at most +30 % / -20 %) - one change for the whole picture.
--strength 0.5 does half of it, 0 nothing; --mode global forces the old way.
"""
import argparse
import os
import re
import struct
import sys
import zlib

import numpy as np

try:
    import bpy
except ImportError:                                                  # (tests outside Blender)
    bpy = None

sys.dont_write_bytecode = True
INK = 24 / 255                   # a pixel this far from white is building
GROUPS = 6                       # local mode: colour groups (materials) in Qwen's picture
BRIGHT_W = 0.35                  # how much brightness counts next to colour when grouping
SOFT = 0.04                      # soft edges between groups (colour distance)
SWAP_FROM, SWAP_SPAN = 0.03, 0.04  # colour difference (YCbCr chroma, 0-1) from which a group counts as "another
                                   # colour" and gets the real brightness too (red brick vs light stone: ~0.06-0.1)
VEG_GB = 0.12                    # green minus blue above this (and green above red) in the rendered picture: a tree
                                 # (Riemekestr. 5: the tree at its corner turned the wall green)


def read(path):
    if bpy is None:
        from PIL import Image
        a = np.asarray(Image.open(path).convert("RGBA"), np.float32) / 255
        return a[..., :3] * a[..., 3:4] + (1.0 - a[..., 3:4])
    img = bpy.data.images.load(os.path.abspath(path))
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    px = px.reshape(h, w, 4)[::-1]
    return px[..., :3] * px[..., 3:4] + (1.0 - px[..., 3:4])          # onto white


def write_png(path, rgb):
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgb.reshape(h, w * 3)], 1).tobytes()

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    with open(path + ".part", "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    os.replace(path + ".part", path)


def ycc(a):
    y = a @ np.array([0.299, 0.587, 0.114], np.float32)
    return np.stack([y, (a[..., 2] - y) * 0.564, (a[..., 0] - y) * 0.713], -1)


def rgb(c):
    y, cb, cr = c[..., 0], c[..., 1], c[..., 2]
    r, b = y + cr / 0.713, y + cb / 0.564
    return np.clip(np.stack([r, (y - 0.299 * r - 0.114 * b) / 0.587, b], -1), 0, 1)


# ----------------------------------------------------------------------------- local mode

def fit_crop(redrawn):
    """(x, y, w, h, W, H) of the rendered picture that Qwen got, from qwen_views.txt next to the Qwen picture"""
    log = os.path.join(os.path.dirname(os.path.abspath(redrawn)), "qwen_views.txt")
    if not os.path.isfile(log):
        return None
    hit = None
    pat = re.compile(r"fit crop \[(-?\d+), (-?\d+), (\d+), (\d+)\] of \[(\d+), (\d+)\]")
    with open(log, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("## ") and os.path.basename(redrawn) in line:
                m = pat.search(line)
                hit = tuple(int(v) for v in m.groups()) if m else None     # the last run counts
    return hit


def cut(img, x, y, w, h):
    """img[y:y+h, x:x+w], white outside"""
    H, W = img.shape[:2]
    out = np.ones((h, w, 3), np.float32)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 > x0 and y1 > y0:
        out[y0 - y:y1 - y, x0 - x:x1 - x] = img[y0:y1, x0:x1]
    return out


def resize(img, w, h):
    """bilinear, numpy only"""
    H, W = img.shape[:2]
    x = (np.arange(w) + 0.5) * W / w - 0.5
    y = (np.arange(h) + 0.5) * H / h - 0.5
    x0 = np.clip(np.floor(x).astype(int), 0, W - 1)
    y0 = np.clip(np.floor(y).astype(int), 0, H - 1)
    x1, y1 = np.clip(x0 + 1, 0, W - 1), np.clip(y0 + 1, 0, H - 1)
    fx = np.clip(x - x0, 0, 1)[None, :, None]
    fy = np.clip(y - y0, 0, 1)[:, None, None]
    top = img[y0][:, x0] * (1 - fx) + img[y0][:, x1] * fx
    bot = img[y1][:, x0] * (1 - fx) + img[y1][:, x1] * fx
    return top * (1 - fy) + bot * fy


def vegetation(img):
    """yellow-green pixels: trees and bushes in front of the scanned building (copper-green roofs are bluer)"""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return (g - b > VEG_GB) & (g > r)


def kmeans(x, k, iters=15, seed=0):
    """plain k-means (numpy only) -> centres"""
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), 1)]
    for _ in range(1, k):                                            # k-means++ start
        d = ((x[:, None, :] - c[None]) ** 2).sum(-1).min(1)
        c = np.vstack([c, x[rng.choice(len(x), 1, p=d / d.sum())]])
    for _ in range(iters):
        lab = ((x[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        c = np.array([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
    return c


def local(ref, new, k):
    """per material: Qwen's picture is split into its colour groups (k-means on colour + a little brightness: wall,
    roof, trim, glass ...); each group gets the real colour the rendered picture has under it - one shift for the
    whole group, so sunlit and shaded parts of a wall get the same change and the flight day's sun and shade are
    not copied in. Brightness: the old global gain, except for a group whose colour is plainly another one (red
    brick drawn on light stone): that group also gets the real brightness."""
    mr, mn = (1 - ref).max(-1) > INK, (1 - new).max(-1) > INK
    mr &= ~vegetation(ref)                                            # (Qwen took the tree away; its colour is no wall)
    R, N = ycc(ref), ycc(new)
    feat = lambda c: np.concatenate([c[..., 1:], c[..., :1] * BRIGHT_W], -1)
    F = feat(N)
    pix = np.flatnonzero(mn.ravel())
    rng = np.random.default_rng(0)
    smp = F.reshape(-1, 3)[rng.choice(pix, min(len(pix), 30000), replace=False)]
    C = kmeans(smp, GROUPS)
    Fb = F.reshape(-1, 3)[pix]
    d2 = ((Fb[:, None, :] - C[None]) ** 2).sum(-1)
    lab = d2.argmin(1)
    soft = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * SOFT ** 2))
    soft /= soft.sum(1, keepdims=True)
    both = mr.ravel()[pix]
    Rb, Nb = R.reshape(-1, 3)[pix], N.reshape(-1, 3)[pix]
    g_all = float(np.clip(np.percentile(Rb[both, 0], 80) / max(float(np.percentile(Nb[:, 0], 80)), 1e-3), 0.8, 1.3))
    shift, tone, gain, rows = np.zeros((GROUPS, 2)), np.ones(GROUPS), np.full(GROUPS, g_all), []
    for j in range(GROUPS):
        sel = (lab == j) & both
        if sel.sum() < max(200, 0.005 * len(pix)):
            continue
        q, r = np.median(Nb[sel, 1:], 0), np.median(Rb[sel, 1:], 0)
        swap = float(np.clip((np.hypot(*(r - q)) - SWAP_FROM) / SWAP_SPAN, 0, 1))
        shift[j] = (r - q) * k
        tone[j] = 1 + (float(np.clip((np.hypot(*r) + 0.01) / (np.hypot(*q) + 0.01), 0.3, 1.0)) - 1) * k * swap
        gy = float(np.clip(np.median(Rb[sel, 0]) / max(float(np.median(Nb[sel, 0])), 1e-3), 0.7, 1.6))
        gain[j] = 1 + ((swap * gy + (1 - swap) * g_all) - 1) * k
        rows.append(f"{(lab == j).mean() * 100:.0f} % {'MOVED ' if swap > 0.5 else ''}colour {np.hypot(*(r - q)) * 255:.0f} "
                    f"x{gain[j]:.2f}")
    qm = np.array([np.median(Nb[lab == j, 1:], 0) if (lab == j).any() else np.zeros(2) for j in range(GROUPS)])
    out = N.copy().reshape(-1, 3)
    cb = Nb[:, 1:]
    new_c = cb + soft @ shift + ((soft * (tone - 1)[None])[:, :, None] * (cb[:, None, :] - qm[None])).sum(1)
    out[pix, 1:] = new_c
    out[pix, 0] = Nb[:, 0] * (soft @ gain)
    msg = f"per material ({GROUPS} colour groups, overall brightness x{g_all:.2f}): " + "; ".join(rows)
    return out.reshape(N.shape), mn, msg


def globally(ref, new, k):
    mr, mn = (1 - ref).max(-1) > INK, (1 - new).max(-1) > INK
    R, N = ycc(ref)[mr], ycc(new)
    shift = (R[:, 1:].mean(0) - N[mn][:, 1:].mean(0)) * k
    gain = float(np.clip(np.percentile(R[:, 0], 80) / max(float(np.percentile(N[mn][:, 0], 80)), 1e-3), 0.8, 1.3))
    gain = 1 + (gain - 1) * k
    out = N.copy()
    out[..., 1:] += shift
    out[..., 0] *= gain
    return out, mn, (f"global: brightness x{gain:.2f}, colour cast moved by ({shift[0] * 255:+.1f}, "
                     f"{shift[1] * 255:+.1f}) of 255")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:] if bpy is None else []
    p = argparse.ArgumentParser(prog="blender -b -P trellis\\recolor.py --")
    p.add_argument("rendered")
    p.add_argument("redrawn")
    p.add_argument("out")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--mode", choices=["auto", "local", "global"], default="auto")
    a = p.parse_args(argv)
    ref, new = read(a.rendered), read(a.redrawn)
    if ((1 - ref).max(-1) > INK).sum() < 1000 or ((1 - new).max(-1) > INK).sum() < 1000:
        sys.exit("recolor: no building found in one of the pictures")
    k = float(np.clip(a.strength, 0, 1))
    crop = fit_crop(a.redrawn) if a.mode != "global" else None
    if crop and (crop[4], crop[5]) != (ref.shape[1], ref.shape[0]):   # rendered at another size than Qwen saw
        sx, sy = ref.shape[1] / crop[4], ref.shape[0] / crop[5]
        crop = (round(crop[0] * sx), round(crop[1] * sy), round(crop[2] * sx), round(crop[3] * sy)) + crop[4:]
    if crop:
        aligned = resize(cut(ref, *crop[:4]), new.shape[1], new.shape[0])
        out, mn, msg = local(aligned, new, k)
    else:
        if a.mode == "local":
            sys.exit(f"recolor: no 'fit crop' for {os.path.basename(a.redrawn)} in qwen_views.txt - --mode global")
        out, mn, msg = globally(ref, new, k)
    y = out[..., 0]
    over = y > 0.85                                                   # never up to white: white is "background"
    y[over] = 0.85 + (y[over] - 0.85) / (1 + (y[over] - 0.85) / 0.10)
    res = rgb(out)
    res[mn] = np.minimum(res[mn], 1 - INK * 1.5 * (res[mn].min(-1, keepdims=True) > 1 - INK * 1.5))
    res[~mn] = new[~mn]                                              # the background stays as Qwen made it
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_png(os.path.abspath(a.out), np.clip(res * 255 + 0.5, 0, 255).astype(np.uint8))
    print(f"recolor: {msg} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
