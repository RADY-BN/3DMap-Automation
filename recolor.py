r"""
recolor.py - give Qwen's redrawn picture the building's real colours back. Step 2b of mapgen_auto.py, in Blender
(only for its Python with numpy and its picture reader; nothing is rendered):

    blender.exe -b --factory-startup -P recolor.py -- <rendered.png> <qwen.png> <out.png>

Qwen redraws the building sharp but picks its own colours (the Dom's light sandstone came out dark and greenish).
The rendered picture of the NRW mesh is blurry but has the real colours, and both show the same building from the
same camera. So, over the building's pixels of each picture (everything that is not the white background):
    colour       the redrawn picture's average colour cast is moved onto the rendered one's
    brightness   scaled so the bright (sunlit) parts match: 80th percentile, at most +30 % / -20 %
The detail Qwen drew is not touched. --strength 0.5 does half of it, 0 nothing.
"""
import argparse
import os
import struct
import sys
import zlib

import bpy
import numpy as np

sys.dont_write_bytecode = True
INK = 24 / 255                   # a pixel this far from white is building


def read(path):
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


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(prog="blender -b -P recolor.py --")
    p.add_argument("rendered")
    p.add_argument("redrawn")
    p.add_argument("out")
    p.add_argument("--strength", type=float, default=1.0)
    a = p.parse_args(argv)
    ref, new = read(a.rendered), read(a.redrawn)
    mr, mn = (1 - ref).max(-1) > INK, (1 - new).max(-1) > INK
    if mr.sum() < 1000 or mn.sum() < 1000:
        sys.exit("recolor: no building found in one of the pictures")
    R, N = ycc(ref)[mr], ycc(new)
    k = float(np.clip(a.strength, 0, 1))
    shift = (R[:, 1:].mean(0) - N[mn][:, 1:].mean(0)) * k
    gain = float(np.clip(np.percentile(R[:, 0], 80) / max(float(np.percentile(N[mn][:, 0], 80)), 1e-3), 0.8, 1.3))
    gain = 1 + (gain - 1) * k
    out = N.copy()
    out[..., 1:] += shift
    y = out[..., 0] * gain
    over = y > 0.85                                                   # never up to white: white is "background"
    y[over] = 0.85 + (y[over] - 0.85) / (1 + (y[over] - 0.85) / 0.10)
    out[..., 0] = y
    res = rgb(out)
    res[mn] = np.minimum(res[mn], 1 - INK * 1.5 * (res[mn].min(-1, keepdims=True) > 1 - INK * 1.5))
    res[~mn] = new[~mn]                                              # the background stays as Qwen made it
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_png(os.path.abspath(a.out), np.clip(res * 255 + 0.5, 0, 255).astype(np.uint8))
    print(f"recolor: brightness x{gain:.2f}, colour cast moved by ({shift[0] * 255:+.1f}, {shift[1] * 255:+.1f}) of 255 "
          f"-> {a.out}", flush=True)


if __name__ == "__main__":
    main()
