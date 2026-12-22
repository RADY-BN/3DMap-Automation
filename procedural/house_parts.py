r"""
house_parts.py - the parts that make one procedural house differ from the next (used by house.py):

    windows     1-3 casements, with or without a top light (Oberlicht) and glazing bars (Sprossen), white / brown /
                anthracite frames, net curtains or blinds behind the glass; shutters: roller (some down), a roller
                box on the wall (modern), folding shutters (Klappläden) or none
    doors       modern (glass strip, bar handle), wood (raised panels, small windows), glass (aluminium, frosted),
                with a side light, with a top light
    entrance    canopy: flat metal, glass on steel brackets, a small tiled roof, a concrete slab, none; steps in
                concrete or clinker; lamp, letterbox
    terrace     paving (concrete slabs, interlocking pavers, clinker) or wooden decking at the garden door; an
                awning (out or rolled in), a glass terrace roof on posts or a wooden pergola; a privacy screen on
                the party wall line of row houses
    balcony     cantilevered slab or on posts (over the terrace); railings: glass, bars, closed panel, boards
    roof        dormers (shed / gabled) for a used roof storey, solar panels on the slope facing south most
Low poly on purpose: bars, slats, cells and boards are textures (railing bars and boards cut out with alpha:
glTF alphaMode MASK), every part a few boxes / quads.
"""
import math

import bpy
import numpy as np

import garages as g

Z = g.Z
STEPS_MAX = None    # (2026-12-21, set by house.set_steps) steps up to a front door at most: 0, 1, 2 (16 cm each, no
#                     handrail, a 60 cm step); None = as before (3 steps, 4-6 to a raised ground floor, handrails).
#                     A door on a slope whose steps would be over 22 cm gets as many as it takes (STEP_COUNT "slope").
STEP_COUNT = {}     # entrances by their number of steps (house.py / place_area report it)
WN = 256                                        # window / door / shutter texture size (px)
GLASS_C = (0.55, 0.62, 0.66)
STEEL = (0.20, 0.21, 0.23)
ALU = (0.70, 0.71, 0.72)


# ----------------------------------------------------------------------------- textures

def _glass(x, y, W, H, rng, curtain, dark=0.0):
    """glass: the sky reflected over a dark room, a soft streak, sometimes a net curtain or a blind"""
    sky = 0.24 + 0.30 * (y / H) ** 1.3 + 0.04 * g._noise(WN, rng, ((3, 1.0),))
    streak = 0.07 * np.exp(-((x * 0.7 - y * 0.5 - 0.25 * W) / (0.13 * W)) ** 2)
    gl = np.dstack([sky * 0.80 + streak, sky * 0.90 + streak, sky * 1.04 + streak]) * (1 - dark)
    if curtain == "net":
        folds = 0.5 + 0.5 * np.cos(2 * np.pi * x / 0.07 + 0.6 * g._noise1(WN, rng, 30)[None, :])
        a = 0.34 * (0.7 + 0.3 * folds)
        gl = gl * (1 - a[..., None]) + np.array([0.82, 0.81, 0.77])[None, None, :] * a[..., None]
    elif curtain == "blind":                                           # a pleated blind half down
        a = (y > H * 0.55) * (0.55 + 0.1 * ((y * 60) % 1.0 > 0.5))
        gl = gl * (1 - a[..., None]) + np.array([0.78, 0.74, 0.66])[None, None, :] * a[..., None]
    return gl


def window_pattern(W, H, n_cas, transom=False, bars=0, slim=False):
    """W x H m window: frame, n casements (top light over them when transom), glazing bars (1: a cross per
    casement, 2: two rows), handles"""
    def make(rng):
        V, U = g._grid(WN)
        x, y = U * W, V * H
        F, C = (0.05, 0.05) if slim else (0.065, 0.07)
        frame = (x < F) | (x > W - F) | (y < F) | (y > H - F)
        ht = H - F
        if transom and H > 1.2:                                        # the top light
            ht = H - F - min(0.42, 0.3 * H)
            frame |= np.abs(y - ht) < 0.05
        cw = (W - 2 * F) / n_cas
        k = np.clip(((x - F) // cw).astype(int), 0, n_cas - 1)
        lx = x - F - k * cw
        low = y < ht
        cas = ~frame & low & ((lx < C) | (lx > cw - C) | (y < F + C) | (y > ht - C))
        top = ~frame & ~low & ((x < F + C * 0.7) | (x > W - F - C * 0.7) | (y > H - F - C * 0.7) | (y < ht + 0.05 + C * 0.7))
        bar = np.zeros_like(frame)
        if bars:
            gx = np.abs(lx - cw / 2) < 0.014
            rows = 2 if bars == 1 else 3
            hh = (ht - F - 2 * C) / rows
            gy = np.zeros_like(frame)
            for r in range(1, rows):
                gy |= np.abs(y - (F + C + r * hh)) < 0.014
            bar = ~frame & ~cas & low & (gx | gy)
            if transom and H > 1.2:
                bar |= ~frame & ~low & ~top & (np.abs(x - W / 2) < 0.014)
        glass = ~frame & ~cas & ~top & ~bar
        hx = np.where(k % 2 == 0, F + (k + 1) * cw - C / 2, F + k * cw + C / 2)
        handle = (np.abs(x - hx) < 0.012) & (y > ht * 0.48) & (y < ht * 0.48 + 0.13) & low & ~frame
        fine = g._noise(WN, rng, ((60, 1.0),))
        curtain = rng.choice(["net", "net", "none", "blind"])
        gl = _glass(x, y, W, H, rng, curtain)
        h = 0.03 * frame + 0.02 * (cas | top) + 0.008 * bar + 0.0002 * fine

        def alb(c, gl=gl, glass=glass, handle=handle, fine=fine, bar=bar):
            out = np.asarray(c)[None, None, :] * (1 + 0.01 * fine)[..., None]
            out[glass] = gl[glass]
            out[bar] = np.asarray(c) * 0.95
            out[handle] = (0.80, 0.80, 0.78) if np.mean(c) < 0.5 else (0.70, 0.70, 0.68)
            return out
        alb.glass = glass                                              # for the cut-out frame (window_frame)
        return alb, h, (W, H)
    return make


def door_pattern(style, W, H):
    """front door: modern (glass strip, steel bar), wood (raised panels, three small windows), glass (aluminium
    frame, frosted glass, kick plate); the side light / top light opening: the door plus a frosted glass panel"""
    if style in ("slide", "double", "flats", "portal", "gate"):        # (2026-12-22) big buildings' entrances
        return big_door_pattern(style, W, H)

    def make(rng):
        V, U = g._grid(WN)
        x, y = U * W, V * H
        F = 0.07
        out_frame = (x < F) | (x > W - F) | (y > H - F)
        dw, dh = W, H
        side = top = None
        if style.endswith("_side"):                                    # door 1.1 m + side light
            dw = 1.1
            side = (x > dw) & ~out_frame
            out_frame |= np.abs(x - dw) < 0.045
        if style.endswith("_top"):
            dh = 2.1
            top = (y > dh) & ~out_frame
            out_frame |= np.abs(y - dh) < 0.045
        leaf = ~out_frame & (x < dw) & (y < dh)
        base = style.split("_")[0]
        fine = g._noise(WN, rng, ((80, 1.0),))
        grain = g._noise1(WN, rng, 90)[None, :] * (1 + 0.3 * g._noise(WN, rng, ((3, 1.0),)))
        glass = np.zeros_like(leaf)
        bar = np.zeros_like(leaf)
        panel = np.zeros_like(leaf)
        if base == "modern":
            glass = leaf & (np.abs(x - 0.32) < 0.08) & (y > 0.35) & (y < 1.85)
            bar = (np.abs(x - (dw - 0.22)) < 0.014) & (y > 0.75) & (y < 1.55)
        elif base == "wood":
            for (x0, x1, y0, y1) in ((0.18, dw / 2 - 0.06, 0.2, 0.95), (dw / 2 + 0.06, dw - 0.18, 0.2, 0.95),
                                     (0.18, dw / 2 - 0.06, 1.05, 1.55), (dw / 2 + 0.06, dw - 0.18, 1.05, 1.55)):
                p = (x > x0) & (x < x1) & (y > y0) & (y < y1)
                panel |= p & ~((x > x0 + 0.03) & (x < x1 - 0.03) & (y > y0 + 0.03) & (y < y1 - 0.03))
            for k in range(3):
                cx = 0.25 + k * (dw - 0.5) / 2
                glass |= (np.abs(x - cx) < 0.09) & (np.abs(y - 1.78) < 0.09)
            bar = (np.abs(x - (dw - 0.14)) < 0.03) & (np.abs(y - 1.05) < 0.012)
        else:                                                          # glass door
            glass = leaf & (x > 0.16) & (x < dw - 0.16) & (y > 0.45) & (y < dh - 0.16)
            panel = leaf & (y < 0.4) & (y > 0.08)
            bar = (np.abs(x - (dw - 0.11)) < 0.012) & (y > 0.8) & (y < 1.4)
        frosted = 0.62 + 0.05 * g._noise(WN, rng, ((40, 1.0),))
        h = 0.02 * out_frame + 0.006 * panel + 0.012 * bar - 0.004 * glass + 0.0002 * fine
        if base == "wood":
            h = h + 0.0004 * grain

        def alb(c, leaf=leaf, glass=glass, bar=bar, panel=panel, side=side, top=top, fine=fine, grain=grain,
                out_frame=out_frame, frosted=frosted, base=base):
            c = np.asarray(c)
            out = c[None, None, :] * (1 + 0.015 * fine + (0.06 * grain if base == "wood" else 0))[..., None]
            out[out_frame] *= 0.85
            out[panel] *= 0.82
            fg = np.dstack([frosted * 0.95, frosted, frosted * 1.02])
            out[glass] = fg[glass]
            for m in (side, top):
                if m is not None:
                    out[m] = fg[m]
            out[bar] = (0.72, 0.73, 0.74)
            return out
        return alb, h, (W, H)
    return make


def big_door_pattern(style, W, H):
    """the entrances of big buildings (house.big_entrance), W x H m:
    slide    automatic doors: two sliding leaves (1.0-1.3 m each) in the middle, fixed panes beside them, glass over them
    double   two glazed leaves with long handles, glass over them from 2.35 m up
    flats    a block of flats: a glazed door, a side pane with the letterboxes and bells, glass over them
    portal   a church's double door: boards, iron bands
    gate     a hall's sectional door: ribbed panels, one row of windows"""
    def make(rng):
        V, U = g._grid(WN)
        x, y = U * W, V * H
        F = 0.07
        fine = g._noise(WN, rng, ((80, 1.0),))
        frame = (x < F) | (x > W - F) | (y > H - F)
        bar = np.zeros_like(frame)
        dark = np.zeros_like(frame)
        glass = np.zeros_like(frame)
        plate = np.zeros_like(frame)
        yt = 2.25 if H >= 2.55 else H                                  # the top light starts here
        if style in ("slide", "double", "flats"):
            if yt < H:
                frame |= np.abs(y - yt - 0.05) < 0.07
            if style == "slide":
                lw = min(1.3, max(0.95, W * 0.27))                     # a leaf
                for xx in (W / 2 - lw, W / 2, W / 2 + lw):
                    frame |= (np.abs(x - xx) < 0.035) & (y < yt)
                n = max(1, int(round((W / 2 - lw) / 1.2)))
                for k in range(1, n):
                    for sg in (-1, 1):
                        frame |= np.abs(x - W / 2 - sg * (lw + (W / 2 - lw) * k / n)) < 0.03
                bar = (np.abs(np.abs(x - W / 2) - 0.10) < 0.012) & (y > 0.75) & (y < 1.55)
                dark = (np.abs(x - W / 2) < 0.12) & (np.abs(y - yt - 0.05) < 0.05)      # the sensor
                plate = (np.abs(y - 1.15) < 0.03) & (np.abs(x - W / 2) < lw - 0.05) & ((x * 8).astype(int) % 2 == 0)   # stickers
            elif style == "double":
                frame |= (np.abs(x - W / 2) < 0.055) & (y < yt)
                frame |= (y < 0.14)
                bar = (np.abs(np.abs(x - W / 2) - 0.13) < 0.014) & (y > 0.65) & (y < 1.65)
            else:
                xd = 1.12                                              # the door, beside it the pane with letterboxes
                frame |= (np.abs(x - xd) < 0.05) | ((y < 0.16) & (x < xd))
                plate = (x > xd + 0.12) & (x < W - 0.14) & (y > 0.75) & (y < 1.55)
                dark = plate & (((x * 3.2) % 1.0 < 0.05) | ((y * 7.0) % 1.0 < 0.10))
                bar = (np.abs(x - (xd - 0.13)) < 0.014) & (y > 0.75) & (y < 1.55)
            glass = ~frame & ~bar & ~plate & ~dark
            h = 0.03 * frame + 0.012 * bar + 0.006 * plate + 0.0002 * fine
        elif style == "portal":
            boards = ((x * 6.5) % 1.0 < 0.06) & ~frame
            seam = np.abs(x - W / 2) < 0.02
            dark = (boards | seam) & ~frame
            for yy in (0.18 * H, 0.52 * H, 0.86 * H):                  # iron bands
                bar |= (np.abs(y - yy) < 0.045) & (np.abs(x - W / 2) > 0.10) & ~frame
            bar |= np.hypot(np.abs(x - W / 2) - 0.14, y - 1.1) < 0.05
            h = 0.02 * frame - 0.008 * dark + 0.01 * bar + 0.0004 * fine
        else:                                                          # gate
            ph = H / max(4, int(round(H / 0.6)))
            dark = (y % ph) < 0.02
            row = int(1.6 / ph)
            glass = (y > row * ph + 0.12) & (y < (row + 1) * ph - 0.12) & (((x - 0.15) % 0.85) > 0.13) & (x > 0.2) & (x < W - 0.2)
            rib = 0.5 + 0.5 * np.sin(y * 2 * np.pi / 0.12)
            h = 0.002 * rib - 0.004 * dark + 0.02 * frame + 0.0002 * fine
        streak = np.exp(-(((x / W - y / H * 0.5 - rng.uniform(-0.2, 0.6)) / 0.13) ** 2)) * 0.07
        gl = 0.15 + 0.09 * np.clip(y / H, 0, 1) + streak + 0.05 * np.exp(-((y - 0.3) / 0.5) ** 2)

        def alb(c, frame=frame, glass=glass, bar=bar, dark=dark, plate=plate, gl=gl, fine=fine):
            c = np.asarray(c)
            out = c[None, None, :] * (1 + 0.012 * fine)[..., None]
            if style in ("portal", "gate"):
                out[frame] *= 0.8
            out[glass] = np.dstack([gl * 0.92, gl, gl * 1.10])[glass]
            out[plate] = (0.82, 0.83, 0.84)
            out[dark] = c * 0.45 if style in ("portal", "gate") else (0.10, 0.10, 0.11)
            out[bar] = (0.13, 0.13, 0.14) if style == "portal" else (0.75, 0.76, 0.77)
            return out
        return alb, h, (W, H)
    return make


def klapp_pattern(rng):
    """a folding shutter leaf (louvres in a frame), 0..1 over the leaf"""
    W, H = 0.6, 1.4
    V, U = g._grid(WN)
    x, y = U * W, V * H
    fr = (x < 0.06) | (x > W - 0.06) | (y < 0.06) | (y > H - 0.06) | (np.abs(y - H / 2) < 0.04)
    fv = (y * 18) % 1.0
    slat = (0.75 + 0.3 * fv) * np.where(fv < 0.12, 0.55, 1.0)
    fine = g._noise(WN, rng, ((60, 1.0),))
    f = np.where(fr, 1.0, slat) * (1 + 0.02 * fine)
    h = 0.012 * fr + 0.004 * fv * ~fr
    return (lambda c, f=f: np.asarray(c)[None, None, :] * f[..., None]), h, (W, H)


def awning_pattern(style):
    """awning cloth, 2 x 2 m: stripes (style 'stripe') or plain with a woven look"""
    def make(rng):
        V, U = g._grid(512)
        weave = 0.03 * np.sin(U * 2 * np.pi * 400) * np.sin(V * 2 * np.pi * 400) + 0.02 * g._noise(512, rng, ((120, 1.0),))
        stripe = ((U * 2.0 / 0.12) % 2.0) < 1.0 if style == "stripe" else np.zeros_like(U, bool)

        def alb(c, weave=weave, stripe=stripe):
            out = np.asarray(c)[None, None, :] * (1 + weave)[..., None]
            out[stripe] = np.array((0.90, 0.89, 0.85))[None, :] * (1 + weave[stripe])[:, None]
            return out
        return alb, 0.0005 * weave, (2.0, 2.0)
    return make


def pv_pattern(rng):
    """one solar module (upright, 1 : 1.7): 6 x 10 cells, thin silver lines, an aluminium frame"""
    W, H = 1.0, 1.7
    V, U = g._grid(WN)
    x, y = U * W, V * H
    fr = (x < 0.03) | (x > W - 0.03) | (y < 0.03) | (y > H - 0.03)
    cx, cy = ((x - 0.03) / ((W - 0.06) / 6)) % 1.0, ((y - 0.03) / ((H - 0.06) / 10)) % 1.0
    gap = (np.minimum(cx, 1 - cx) < 0.025) | (np.minimum(cy, 1 - cy) < 0.02)
    bus = (np.abs(cx - 0.33) < 0.008) | (np.abs(cx - 0.66) < 0.008)
    sky = 0.10 + 0.10 * V + 0.02 * g._noise(WN, rng, ((4, 1.0),))
    cell = np.dstack([sky * 0.55, sky * 0.65, sky * 1.25])
    h = 0.004 * fr - 0.001 * gap

    def alb(c, fr=fr, gap=gap, bus=bus, cell=cell):
        out = cell.copy()
        out[gap] = (0.30, 0.32, 0.36)
        out[bus & ~gap] = (0.35, 0.37, 0.40)
        out[fr] = c
        return out
    return alb, h, (W, H)


def railing_rgba(style, colour, rng):
    """1 x 1 m railing with alpha: 'bars' (2 cm bars every 11 cm, top and bottom rail) or 'boards'
    (12 cm boards with 3 cm gaps) -> rgba"""
    n = 512
    V, U = g._grid(n)
    c = np.asarray(colour)
    if style == "bars":
        solid = (((U * 1.0) / 0.11) % 1.0 < 0.2) | (V < 0.06) | (V > 0.94)
        f = 1 + 0.03 * g._noise(n, rng, ((40, 1.0),))
    else:
        solid = (((V * 1.0) / 0.15) % 1.0 < 0.8) | (V > 0.96)
        f = 1 + 0.08 * g._noise1(n, rng, 70)[None, :] + 0.04 * g._noise(n, rng, ((6, 1.0),))
    rgba = np.ones((n, n, 4), np.float32)
    rgba[..., :3] = c[None, None, :] * f[..., None]
    rgba[..., 3] = solid.astype(np.float32)
    return rgba


def cellar_pattern(W, H, style):
    """a basement window (Kellerfenster) W x H m: 'hopper' (one sash, tilts in at the top), 'two' (two sashes),
    'wire' (one sash, wired glass, frosted), 'blocks' (glass blocks in mortar, no frame: the colour is the mortar's);
    the glass dark and dusty - an unlit cellar behind it"""
    def make(rng):
        V, U = g._grid(WN)
        x, y = U * W, V * H
        fine = g._noise(WN, rng, ((60, 1.0),))
        dust = np.clip(0.55 * g._sstep(g._noise(WN, rng, ((3, 1.0), (9, 0.5))), -0.8, 1.6) + 0.45 * (1 - y / H), 0, 1)
        if style == "blocks":                                          # 19 cm blocks, 1.2 cm joints
            nx, ny = max(1, int(round(W / 0.19))), max(1, int(round(H / 0.19)))
            px, py = W / nx, H / ny
            lx, ly = x % px, y % py
            j = 0.006
            mortar = (lx < j) | (lx > px - j) | (ly < j) | (ly > py - j)
            cx, cy = np.abs(lx - px / 2) / (px / 2), np.abs(ly - py / 2) / (py / 2)
            rr = np.maximum(cx, cy)
            ripple = 0.5 + 0.5 * np.cos(rr * 15.0 + 0.4 * g._noise(WN, rng, ((20, 1.0),)))
            k = (0.38 + 0.06 * ripple + 0.05 * (1 - rr) + 0.10 * dust)[..., None]
            face = k * np.array([0.98, 1.06, 1.02])[None, None, :]
            h = 0.004 * (~mortar) * (1 - rr ** 4) + 0.0003 * ripple + 0.0002 * fine

            def alb(c, face=face, mortar=mortar, fine=fine):
                out = face.copy()
                out[mortar] = (np.asarray(c)[None, None, :] * (1 + 0.03 * fine)[..., None])[mortar]
                return out
            return alb, h, (W, H)
        F, C = 0.045, 0.040
        n = 2 if style == "two" else 1
        frame = (x < F) | (x > W - F) | (y < F) | (y > H - F)
        cw = (W - 2 * F) / n
        k = np.clip(((x - F) // cw).astype(int), 0, n - 1)
        lx = x - F - k * cw
        sash = ~frame & ((lx < C) | (lx > cw - C) | (y < F + C) | (y > H - F - C))
        glass = ~frame & ~sash
        sky = 0.10 + 0.17 * (y / H) ** 1.2 + 0.03 * g._noise(WN, rng, ((3, 1.0),))
        streak = 0.05 * np.exp(-((x * 0.7 - y * 0.6 - 0.3 * W) / (0.12 * W)) ** 2)
        gl = np.dstack([sky * 0.86 + streak, sky * 0.93 + streak, sky * 1.0 + streak])
        a = 0.08 + 0.28 * dust
        if style == "wire":
            a = a + 0.22
        gl = gl * (1 - a[..., None]) + np.array([0.33, 0.32, 0.30])[None, None, :] * a[..., None]
        if style == "wire":                                            # wired glass: a 2.5 cm mesh in it
            wire = (((x - F) % 0.025) < 0.0035) | (((y - F) % 0.025) < 0.0035)
            gl[wire] *= 0.72
        hx = F + k * cw + cw / 2                                       # the handle: on the sash top (it tilts in)
        handle = ~frame & (np.abs(x - hx) < 0.025) & (y > H - F - C * 0.75) & (y < H - F - C * 0.35)
        h = 0.02 * frame + 0.012 * sash + 0.0002 * fine

        def alb(c, gl=gl, glass=glass, handle=handle, fine=fine):
            out = np.asarray(c)[None, None, :] * (1 + 0.012 * fine)[..., None]
            out[glass] = gl[glass]
            out[handle] = (0.72, 0.72, 0.70) if np.mean(c) < 0.5 else (0.55, 0.55, 0.54)
            return out
        return alb, h, (W, H)
    return make


def grate_pattern(rng):
    """1 x 1 m pressed steel grating (30 x 30 mm mesh) over a dark pit with leaves and dirt in it"""
    V, U = g._grid(WN)
    x, y = U, V
    bar = ((x % 0.031) < 0.008) | ((y % 0.031) < 0.008)
    dirt = g._noise(WN, rng, ((5, 1.0), (18, 0.6)))
    fine = g._noise(WN, rng, ((90, 1.0),))
    pit = np.dstack([0.05 + 0.03 * np.clip(dirt, 0, 2)] * 3) * np.array([1.2, 1.05, 0.85])[None, None, :]
    h = 0.006 * bar + 0.0002 * fine

    def alb(c, bar=bar, pit=pit, dirt=dirt, fine=fine):
        out = pit.copy()
        steel = np.asarray(c)[None, None, :] * (1 + 0.05 * fine + 0.06 * np.clip(-dirt, -1, 1))[..., None]
        out[bar] = steel[bar]
        return out
    return alb, h, (1.0, 1.0)


def register(kind, maker):
    if kind not in g.EXTRA:
        g.EXTRA[kind] = maker
    return kind


def win_kind(W, H, n, transom, bars, slim):
    return register(f"win_{W:.2f}x{H:.2f}_{n}{'t' if transom else ''}{'b%d' % bars if bars else ''}{'s' if slim else ''}",
                    window_pattern(W, H, n, transom, bars, slim))


def door_kind(style, W, H):
    return register(f"fdoor_{style}_{W:.2f}x{H:.2f}", door_pattern(style, W, H))


def cellar_kind(W, H, style):
    return register(f"kwin_{W:.2f}x{H:.2f}_{style}", cellar_pattern(W, H, style))


def shopglass_pattern(W, H, mullions, transom, door=False):
    """W x H m shop front glazing (fixed panes): a slim frame, mullions, a transom bar at transom m (or 0), a door:
    a mid rail, a kick plate and a bar handle"""
    def make(rng):
        V, U = g._grid(WN)
        x, y = U * W, V * H
        F = 0.06
        frame = (x < F) | (x > W - F) | (y < F) | (y > H - F)
        for k in range(1, mullions):
            frame |= np.abs(x - W * k / mullions) < 0.035
        if transom and transom < H - 0.3:
            frame |= np.abs(y - transom) < 0.035
        handle = np.zeros_like(frame)
        if door:
            frame |= (y < 0.16) | (np.abs(y - 1.0) < 0.03)
            if mullions >= 2:                                          # two leaves (or two sliding ones in the middle)
                handle = (np.abs(np.abs(x - W / 2) - 0.12) < 0.015) & (y > 0.75) & (y < 1.55)
            else:
                hx = W - 0.16 if rng.random() < 0.5 else 0.16
                handle = (np.abs(x - hx) < 0.015) & (y > 0.75) & (y < 1.55)
        glass = ~frame & ~handle
        fine = g._noise(WN, rng, ((60, 1.0),))

        def alb(c, glass=glass, handle=handle, fine=fine):
            out = np.asarray(c)[None, None, :] * (1 + 0.01 * fine)[..., None]
            out[glass] = (0.5, 0.55, 0.6)
            out[handle] = (0.78, 0.78, 0.76)
            return out
        alb.glass = glass
        return alb, 0.02 * frame + 0.0002 * fine, (W, H)
    return make


def shop_kind(W, H, mullions, transom, door=False):
    # 10 cm steps: the texture is stretched over the glass anyway, and fewer kinds keep the frame atlas small
    W, H = round(W / 0.1) * 0.1, round(H / 0.1) * 0.1
    return register(f"shopglass_{W:.2f}x{H:.2f}_{mullions}_{transom:.2f}{'d' if door else ''}",
                    shopglass_pattern(W, H, mullions, transom, door))


def sign_pattern(variant, ink_kind=None):
    """a shop sign, 1 x 1 (UV across the sign): background in the sign colour, a row of block 'letters' in white /
    near-black (no real names), sometimes a logo square and a thin border. ink_kind "light" / "dark": the letters'
    colour fixed (the shared material: sign_kind picks it by the sign colour), else by the colour as before"""
    def make(rng):
        rng = np.random.default_rng(g.stable(f"sign_{variant}") % (2 ** 32))   # the same letters for both inks
        V, U = g._grid(WN)
        letters = np.zeros_like(U, bool)
        n = int(rng.integers(4, 11))
        logo = rng.random() < 0.45
        x = 0.22 if logo else float(rng.uniform(0.08, 0.2))
        hgt = float(rng.uniform(0.38, 0.6))
        y0 = 0.5 - hgt / 2
        for k in range(n):
            w = float(rng.uniform(0.035, 0.07))
            if x + w > 0.95:
                break
            low = rng.random() < 0.35                                     # a lower-case letter
            letters |= (U > x) & (U < x + w) & (V > y0) & (V < y0 + hgt * (0.7 if low else 1.0))
            if rng.random() < 0.4:                                      # a counter (hole) in it
                letters &= ~((U > x + w * 0.35) & (U < x + w * 0.65) & (V > y0 + hgt * 0.3) & (V < y0 + hgt * 0.55))
            x += w + float(rng.uniform(0.012, 0.03))
            if rng.random() < 0.12:
                x += 0.05                                               # a space between words
        lg = np.zeros_like(U, bool)
        if logo:
            lg = (U > 0.05) & (U < 0.17) & (V > 0.18) & (V < 0.82)
        border = (rng.random() < 0.4) & ((U < 0.015) | (U > 0.985) | (V < 0.05) | (V > 0.95))

        def alb(c, letters=letters, lg=lg, border=border):
            c = np.asarray(c, float)
            light = (float(c @ (0.2126, 0.7152, 0.0722)) < 0.55) if ink_kind is None else ink_kind == "light"
            ink = np.array((0.95, 0.95, 0.93)) if light else np.array((0.08, 0.08, 0.09))
            out = np.broadcast_to(c, U.shape + (3,)).copy()
            out[letters | border] = ink
            out[lg] = ink * 0.9 + (c * 0.1 if ink_kind is None else 0.05)       # (fixed: a plain multiple of c)
            return out
        return alb, 0.0, (1.0, 1.0)
    return make


SIGN_VARIANTS = 10
for _k in range(SIGN_VARIANTS):
    register(f"sign_{_k}", sign_pattern(_k))
    register(f"sign_{_k}_light", sign_pattern(_k, "light"))
    register(f"sign_{_k}_dark", sign_pattern(_k, "dark"))


def sign_kind(k, colour):
    """the sign texture kind of variant k for a sign colour: light letters on a dark sign, dark ones on a light"""
    if not g.SHARED:
        return f"sign_{k}"
    return f"sign_{k}_{'light' if float(np.asarray(colour, float) @ (0.2126, 0.7152, 0.0722)) < 0.55 else 'dark'}"
register("klapp", klapp_pattern)
register("pv", pv_pattern)
register("grate", grate_pattern)
register("awning_stripe", awning_pattern("stripe"))
register("awning_plain", awning_pattern("plain"))


def _rgba_image(name, rgba):
    img = bpy.data.images.get(name)
    if img is not None:
        return img
    h, w = rgba.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=True)
    img.pixels.foreach_set(np.clip(rgba, 0, 1).astype(np.float32).ravel())
    img.pack()
    return img


def cutout_material(style, colour, rough=0.5, metal=0.0):
    """railing bars / boards: colour texture with alpha, cut out (Math: Round -> glTF alphaMode MASK)"""
    name = f"railing_{style}_{g.hexc(colour)}"
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = _rgba_image(name, railing_rgba(style, colour, np.random.default_rng(g.stable(name) % 2 ** 32)))
    rnd = nt.nodes.new("ShaderNodeMath")
    rnd.operation = 'ROUND'
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], rnd.inputs[0])
    nt.links.new(rnd.outputs[0], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    m.use_backface_culling = False
    for attr, val in (("blend_method", 'CLIP'), ("surface_render_method", 'DITHERED')):
        if hasattr(m, attr):
            try:
                setattr(m, attr, val)
            except (TypeError, ValueError):
                pass
    m.diffuse_color = (*g.lin(colour), 1.0)
    return m


def glass_material(colour=GLASS_C, alpha=0.32, name=None):
    """see-through glass (glTF alphaMode BLEND)"""
    name = name or f"glass_{g.hexc(colour)}_{int(alpha * 100)}"
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs["Base Color"].default_value = (*g.lin(colour), 1.0)
    bsdf.inputs["Roughness"].default_value = 0.06
    bsdf.inputs["Alpha"].default_value = alpha
    m.use_backface_culling = False
    for attr, val in (("blend_method", 'BLEND'), ("surface_render_method", 'BLENDED')):
        if hasattr(m, attr):
            try:
                setattr(m, attr, val)
            except (TypeError, ValueError):
                pass
    m.diffuse_color = (*g.lin(colour), alpha)
    return m


# ----------------------------------------------------------------------------- what is behind the glass
# Every window: its frame as a cut-out (the glass panes transparent) and behind it, 1.5 cm deeper, one tile of a
# shared atlas of NI x NI "views inside" (TI px each): a dark room, net curtains / drapes / roller or venetian blinds
# / a plant / a lamp on, the sky and the houses across the street reflected. The tile is picked (and sometimes
# mirrored) per window, so windows of the same size no longer look alike; one material for all of them.

NI, TI = 8, 128
CURTAINS = [("none", 22), ("net", 26), ("cafe", 7), ("drapes", 12), ("drapes_net", 7), ("roller", 14),
            ("venetian", 8), ("closed", 4)]
DRAPE_C = [((0.80, 0.74, 0.62), 25), ((0.62, 0.62, 0.60), 15), ((0.52, 0.18, 0.15), 12), ((0.18, 0.24, 0.40), 10),
           ((0.32, 0.40, 0.26), 8), ((0.45, 0.32, 0.22), 10), ((0.88, 0.86, 0.80), 20)]


def _wpick(opts, rng):
    w = np.array([o[1] for o in opts], float)
    return opts[int(rng.choice(len(opts), p=w / w.sum()))][0]


def interior_tile(rng):
    """one view inside (TI x TI x 3, row 0 at the bottom): room, curtains, reflection"""
    y, x = np.mgrid[0:TI, 0:TI] / (TI - 1.0)
    nz = lambda f: g._noise(TI, rng, ((f, 1.0),))[:TI, :TI]             # noqa: E731
    tint = np.array([1.06, 0.98, 0.90]) if rng.random() < 0.6 else np.array([0.93, 0.97, 1.05])
    room = (float(rng.uniform(0.035, 0.15)) * (1 + 0.22 * nz(3)))[..., None] * tint
    for _ in range(int(rng.integers(0, 4))):                           # furniture, a doorway, a picture
        x0, w = float(rng.uniform(0, 0.9)), float(rng.uniform(0.08, 0.4))
        y0, h = float(rng.uniform(0, 0.5)), float(rng.uniform(0.1, 0.6))
        m = (x > x0) & (x < x0 + w) & (y > y0) & (y < y0 + h)
        room[m] *= float(rng.uniform(0.5, 1.8))
    if rng.random() < 0.07:                                            # a lamp on
        cx, cy = float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.3, 0.8))
        glow = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 0.06)
        room = room + glow[..., None] * np.array([0.95, 0.72, 0.42]) * float(rng.uniform(0.3, 0.6))
    out = room
    cur = _wpick(CURTAINS, rng)
    if cur in ("net", "cafe", "drapes_net"):                           # net curtain (Gardine): lace with folds
        c = np.array([0.86, 0.85, 0.80]) * float(rng.uniform(0.85, 1.05))
        n1 = g._noise1(TI, rng, 6)[:TI][None, :]                         # straight vertical folds
        folds = 0.5 + 0.5 * np.cos(2 * np.pi * x * float(rng.uniform(8, 16)) + 1.5 * n1)
        a = float(rng.uniform(0.4, 0.7)) * (0.7 + 0.3 * folds)
        if cur == "cafe":
            a = a * (y < float(rng.uniform(0.4, 0.6)))
        else:
            a = a * (y < float(rng.uniform(0.9, 1.0)))
        out = out * (1 - a[..., None]) + c * a[..., None]
    if cur in ("drapes", "drapes_net", "closed"):                      # side drapes (or drawn shut)
        c = np.array(_wpick(DRAPE_C, rng))
        folds = 0.75 + 0.25 * np.cos(2 * np.pi * x * float(rng.uniform(10, 20)))
        if cur == "closed":
            m = np.ones_like(x, bool)
        else:
            wl, wr = float(rng.uniform(0.1, 0.32)), float(rng.uniform(0.1, 0.32))
            m = (x < wl) | (x > 1 - wr)
        out = np.where(m[..., None], c * folds[..., None], out)
    if cur == "roller":                                                # roller blind, part way down
        c = np.array(_wpick([((0.90, 0.88, 0.82), 50), ((0.80, 0.76, 0.66), 30), ((0.55, 0.55, 0.54), 20)], rng))
        hdown = float(rng.uniform(0.1, 0.95))
        m = y > 1 - hdown
        out = np.where(m[..., None], c * (0.95 + 0.05 * nz(20))[..., None], out)
        out[(np.abs(y - (1 - hdown)) < 0.02)] *= 0.6                   # its bottom bar
    if cur == "venetian":                                              # slats, part way down, half open
        hdown = float(rng.uniform(0.3, 1.0))
        per = float(rng.uniform(0.03, 0.05))
        sl = ((y / per) % 1.0) < float(rng.uniform(0.45, 0.8))
        m = (y > 1 - hdown) & sl
        out = np.where(m[..., None], np.array([0.80, 0.79, 0.76]) * float(rng.uniform(0.7, 1.0)), out)
    if rng.random() < 0.06:                                            # a plant on the sill
        cx, w = float(rng.uniform(0.15, 0.85)), float(rng.uniform(0.08, 0.18))
        m = ((x - cx) / w) ** 2 + (y / float(rng.uniform(0.2, 0.35))) ** 2 < 1.0
        out = np.where((m & (nz(25) > -0.3))[..., None], np.array([0.14, 0.24, 0.10]) * (0.8 + 0.4 * nz(30))[..., None], out)
    # the reflection: sky over the houses / trees across the street, stronger towards the top
    sky = np.array([0.56, 0.63, 0.72]) * float(rng.uniform(0.75, 1.1))
    refl = sky[None, None, :] * (0.65 + 0.35 * y)[..., None]
    if rng.random() < 0.6:                                             # houses across the street (gables,
        xs, hl = 0.0, np.zeros(TI)                                     # flat tops) and round tree crowns
        while xs < 1.0:
            w = float(rng.uniform(0.15, 0.45))
            h0 = float(rng.uniform(0.15, 0.45))
            cols_ = (x[0] >= xs) & (x[0] < xs + w)
            if rng.random() < 0.45:                                    # a gable
                hl[cols_] = h0 + (w / 2 - np.abs(x[0][cols_] - xs - w / 2)) * float(rng.uniform(0.4, 0.9))
            else:
                hl[cols_] = h0
            xs += w
        hc = np.array(_wpick([((0.55, 0.45, 0.40), 35), ((0.70, 0.68, 0.64), 45), ((0.45, 0.42, 0.40), 20)], rng))
        refl = np.where((y < hl[None, :])[..., None], hc * 0.7, refl)
        if rng.random() < 0.5:                                         # a tree in front of them
            cx, r_ = float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.12, 0.3))
            cy = float(hl.max()) * 0.8
            m = (x - cx) ** 2 + ((y - cy) * 1.2) ** 2 < r_ ** 2
            refl = np.where(m[..., None], np.array([0.22, 0.28, 0.18]) * (0.85 + 0.3 * nz(12))[..., None], refl)
    for _ in range(int(rng.integers(0, 3))):                           # a bright streak
        off, wdt = float(rng.uniform(-0.5, 1.2)), float(rng.uniform(0.05, 0.18))
        refl = refl + 0.12 * np.exp(-((x * 0.7 - y * 0.6 - off) / wdt) ** 2)[..., None]
    r = float(rng.uniform(0.25, 0.6)) * (0.6 + 0.6 * y)
    out = out * (1 - r[..., None]) + refl * r[..., None]
    return np.clip(out * float(rng.uniform(0.9, 1.1)), 0, 1)


def interior_material():
    """the shared material of the views inside (one atlas image, NI x NI tiles)"""
    name = "window_interiors"
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    rng = np.random.default_rng(g.stable(name) % (2 ** 32))
    atlas = np.ones((NI * TI, NI * TI, 4), np.float32)
    for k in range(NI * NI):
        i, j = k % NI, k // NI
        atlas[j * TI:(j + 1) * TI, i * TI:(i + 1) * TI, :3] = interior_tile(rng)
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = _rgba_image(name, atlas)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.08
    m.diffuse_color = (0.12, 0.14, 0.16, 1.0)
    return m


# ----------------------------------------------------------------------------- window frame atlas (2026-12-08)
# All window / shop window frames in one atlas (cells of FA_CELL px, FA_GRID x FA_GRID per page) and ONE material
# per page; the frame colour comes from the mesh's tint attribute. Alpha codes the cell: 0 glass (cut out), 0.75 a
# pixel that keeps its own colour (handles), 1 frame (x tint). Before: one material + image per kind and colour
# (Westernstrasse test: 1,011 window frame materials).
FA_CELL, FA_GRID = 128, 32
_FA = {"kinds": {}, "pages": []}


def _frame_cell(kind):
    if kind in _FA["kinds"]:
        return _FA["kinds"][kind]
    alb = g._pattern(kind)[0]
    half = np.asarray(alb((0.5, 0.5, 0.5)), float)[:WN, :WN]
    glass = getattr(alb, "glass", None)                                # (basement windows: nothing cut out)
    glass = np.zeros(half.shape[:2], bool) if glass is None else glass[:WN, :WN]
    c1 = np.array((0.8, 0.3, 0.2))
    x1 = np.asarray(alb(c1), float)[:WN, :WN]
    tinted = (np.abs(x1 - half * (c1 / 0.5)).max(-1) < 2e-3) & ~glass
    rgba = np.zeros((WN, WN, 4), np.float32)
    rgba[..., :3] = np.clip(half, 0, 1)
    rgba[..., 3] = np.where(glass, 0.0, np.where(tinted, 1.0, 0.75))
    k = WN // FA_CELL
    if k > 1:
        rgba = rgba.reshape(FA_CELL, k, FA_CELL, k, 4).mean((1, 3))
    n = len(_FA["kinds"])
    page, idx = divmod(n, FA_GRID * FA_GRID)
    col, row = idx % FA_GRID, idx // FA_GRID
    if page == len(_FA["pages"]):
        _FA["pages"].append(np.zeros((FA_GRID * FA_CELL, FA_GRID * FA_CELL, 4), np.uint8))
    _FA["pages"][page][row * FA_CELL:(row + 1) * FA_CELL, col * FA_CELL:(col + 1) * FA_CELL] = \
        np.clip(rgba * 255 + 0.5, 0, 255).astype(np.uint8)
    _FA["kinds"][kind] = (page, col, row)
    return _FA["kinds"][kind]


def frame_atlas_material(page):
    name = f"winframe_atlas_{page}"
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    size = FA_GRID * FA_CELL
    img = bpy.data.images.get(name) or bpy.data.images.new(name, size, size, alpha=True)
    img.alpha_mode = 'CHANNEL_PACKED'
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    m["kind"], m["shared"] = "winframe", 1
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.location = (-1150, 300)
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = 'GREATER_THAN'
    gt.inputs[1].default_value = 0.875
    gt.location = (-900, 150)
    nt.links.new(tex.outputs["Alpha"], gt.inputs[0])
    nt.links.new(g.tint_nodes(nt, tex.outputs["Color"], gt.outputs[0]), bsdf.inputs["Base Color"])
    rnd = nt.nodes.new("ShaderNodeMath")
    rnd.operation = 'ROUND'
    rnd.location = (-400, 0)
    nt.links.new(tex.outputs["Alpha"], rnd.inputs[0])
    nt.links.new(rnd.outputs[0], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = 0.35
    for attr, val in (("blend_method", 'CLIP'), ("surface_render_method", 'DITHERED')):
        if hasattr(m, attr):
            try:
                setattr(m, attr, val)
            except (TypeError, ValueError):
                pass
    m.diffuse_color = (0.8, 0.8, 0.8, 1.0)
    return m


def frame_mat(B, kind, colour):
    """the material index of a window frame of kind in colour: the shared atlas (g.SHARED) or the old material"""
    if not g.SHARED:
        return B.mat("bpy", colour, material_=window_frame(kind, colour))
    page, col, row = _frame_cell(kind)
    e = 0.5 / FA_CELL
    uvx = ((col + e) / FA_GRID, (row + e) / FA_GRID, (1 - 2 * e) / FA_GRID, (1 - 2 * e) / FA_GRID)
    return B.mat("bpy", colour, material_=frame_atlas_material(page), tint=colour, uvx=uvx)


def finish_frames(log=print):
    """write the frame atlas pages into their images (after every house is built) and pack them"""
    for page, arr in enumerate(_FA["pages"]):
        img = bpy.data.images.get(f"winframe_atlas_{page}")
        if img is None:
            continue
        img.pixels.foreach_set((arr.astype(np.float32) / 255.0).ravel())
        img.pack()
    if _FA["pages"]:
        log(f"  window frame atlas: {len(_FA['kinds'])} frame kinds on {len(_FA['pages'])} page(s) of "
            f"{FA_GRID * FA_CELL} px")


def window_frame(kind, colour):
    """the window's frame, casements, bars and handles with the glass cut out (glTF alphaMode MASK)"""
    name = f"winframe_{kind}_{g.hexc(colour)}"
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    alb = g._pattern(kind)[0]
    rgba = np.ones((WN, WN, 4), np.float32)
    rgba[..., :3] = alb(colour)[:WN, :WN]
    rgba[..., 3] = (~alb.glass[:WN, :WN]).astype(np.float32)
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = _rgba_image(name, rgba)
    rnd = nt.nodes.new("ShaderNodeMath")
    rnd.operation = 'ROUND'
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], rnd.inputs[0])
    nt.links.new(rnd.outputs[0], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = 0.35
    for attr, val in (("blend_method", 'CLIP'), ("surface_render_method", 'DITHERED')):
        if hasattr(m, attr):
            try:
                setattr(m, attr, val)
            except (TypeError, ValueError):
                pass
    m.diffuse_color = (*g.lin(colour), 1.0)
    return m


def glazed(B, ed, o, depth, zb, wall_mat, kind, frame_c, sill_mat, key):
    """a window: reveals (+ sill), the cut-out frame at depth, one view inside 1.5 cm behind it (key: what picks
    the tile - the same window gets the same view every run)"""
    fm = frame_mat(B, kind, frame_c)
    g.build_opening(B, ed, o[:4], depth, zb, wall_mat, fm, sill_mat)
    im = B.mat("bpy", (0, 0, 0), material_=interior_material())
    r = np.random.default_rng(g.stable(*key) % (2 ** 32))
    k = int(r.integers(NI * NI))
    e = 0.5 / (NI * TI)
    u0, v0 = (k % NI) / NI + e, (k // NI) / NI + e
    u1, v1 = u0 + 1.0 / NI - 2 * e, v0 + 1.0 / NI - 2 * e
    if r.random() < 0.5:
        u0, u1 = u1, u0                                                # mirrored
    t0, t1, z0, z1 = o[:4]
    d = -ed.nout * (depth + 0.015)
    B.face([ed.P(t0, z0) + d, ed.P(t1, z0) + d, ed.P(t1, z1) + d, ed.P(t0, z1) + d], im, want=ed.nout,
           uv=[(u0, v0), (u1, v0), (u1, v1), (u0, v1)])


def basement_window(B, ed, o, zg, bs, wall_mat, mats, out=0.025):
    """a basement window in the plinth (house.py: basement): reveals in the plinth's material from its face (out in
    front of the wall) in, the window 10 cm behind the wall (cellar_pattern), a concrete sill when it sits above the
    ground, steel bars in front of some; 'well': a light well in front, its grating 6 cm over the ground"""
    t0, t1, z0, z1 = o[:4]
    W, H = (t1 - t0) * ed.L, z1 - z0
    kind = cellar_kind(round(W / 0.05) * 0.05, round(H / 0.05) * 0.05, bs["glass"])
    fc = bs["frame"] if bs["glass"] != "blocks" else (0.70, 0.70, 0.67)
    pm = frame_mat(B, kind, fc) if g.SHARED else B.mat(kind, fc, 0.35)     # (shared: in the frame atlas, opaque)
    well = bs["type"] == "well"
    g.build_opening(B, ed, o[:4], 0.10, zg, wall_mat, pm, None if well else mats["concrete"])
    if bs.get("bars"):                                                 # Kellergitter: bars with a rail top and foot
        bm = B.mat("railing", bs["bars_c"], material_=cutout_material("bars", bs["bars_c"], metal=0.3))
        e = 0.04 / ed.L
        za, zb = z0 - (0.0 if well else 0.03), z1 + 0.03
        Lb = W + 0.08
        B.face([ed.P(t0 - e, za, out + 0.03), ed.P(t1 + e, za, out + 0.03), ed.P(t1 + e, zb, out + 0.03),
                ed.P(t0 - e, zb, out + 0.03)], bm, want=ed.nout, uv=[(0, 0), (Lb, 0), (Lb, 1), (0, 1)])
    if well:                                                           # Lichtschacht: rim + grating
        hw, dep = W / 2 + 0.14, 0.42
        c = ed.P((t0 + t1) / 2, zg - 0.02, out + dep / 2)
        rim = B.mat(bs["well_kind"], bs["well_c"], 0.7, textured=bs["well_kind"] == "concrete")
        B.box(c, ed.u * hw, ed.nout * (dep / 2), Z * 0.08, rim, skip=((1, -1), (2, -1), (2, 1)))
        gm = B.mat("grate", bs["grate_c"], 0.5, 0.6)
        zt = zg + 0.06
        q = [ed.P(t0, zt, out) - ed.u * 0.14, ed.P(t1, zt, out) + ed.u * 0.14,
             ed.P(t1, zt, out + dep) + ed.u * 0.14, ed.P(t0, zt, out + dep) - ed.u * 0.14]
        B.face(q, gm, want=Z, uv=[(0, 0), (2 * hw, 0), (2 * hw, dep), (0, dep)])


# ----------------------------------------------------------------------------- small geometry helpers

def quad(B, a, b, c, d, mat, want, uv=None):
    return B.face([a, b, c, d], mat, want=want, uv=uv)


def slab(B, p0, p1, depth_dir, depth, z_top, thick, top_mat, side_mat, bottom=True, uv_top=None):
    """a horizontal slab: along p0 -> p1 (plan points), out by depth (depth_dir unit), top at z_top"""
    a0, a1 = np.array([*p0[:2], z_top]), np.array([*p1[:2], z_top])
    b0, b1 = a0 + depth_dir * depth, a1 + depth_dir * depth
    dz = Z * thick
    B.face([a0, a1, b1, b0], top_mat, want=Z, uv=uv_top, metric=True if uv_top is not None else None)
    if bottom:
        B.face([a0 - dz, a1 - dz, b1 - dz, b0 - dz], side_mat, want=-Z)
    u = g.unit(a1 - a0)
    B.face([b0, b1, b1 - dz, b0 - dz], side_mat, want=depth_dir)
    B.face([a0, b0, b0 - dz, a0 - dz], side_mat, want=-u)
    B.face([a1, b1, b1 - dz, a1 - dz], side_mat, want=u)


def railing(B, pts, z0, height, panel_mat, rail_mat, kind, outward):
    """a railing along the plan polyline pts (3D points at the slab top z0): panels (quads, two-sided) and a
    top rail; kind 'panel' is a closed 3 cm panel"""
    for a, b in zip(pts[:-1], pts[1:]):
        a = np.array([a[0], a[1], z0])
        b = np.array([b[0], b[1], z0])
        L = float(np.linalg.norm(b - a))
        if L < 0.05:
            continue
        u = (b - a) / L
        nrm = np.array([u[1], -u[0], 0.0])
        if float(nrm @ outward(a, b)) < 0:
            nrm = -nrm
        lo = z0 + (0.05 if kind != "panel" else 0.0)
        hi = z0 + height - 0.05
        if kind == "panel":
            B.box((a + b) / 2 + Z * (height / 2 - 0.02), u * L / 2, nrm * 0.03, Z * (height / 2 - 0.02), panel_mat,
                  skip=((2, -1),))
        else:
            B.face([a + Z * (lo - z0), b + Z * (lo - z0), b + Z * (hi - z0), a + Z * (hi - z0)], panel_mat, want=nrm,
                   uv=[(0, 0), (L, 0), (L, 1), (0, 1)] if kind in ("bars", "boards") else None)
        B.box((a + b) / 2 + Z * (height - 0.02), u * (L / 2 + 0.02), nrm * 0.03, Z * 0.025, rail_mat, skip=((2, -1),))


# ----------------------------------------------------------------------------- entrance

def entrance(B, ed, o, zg, sty, rng, mats):
    """steps up to the door, a canopy of the house's style, a lamp, a letterbox"""
    t0, t1, z0, z1, _ = o
    c = ed.P((t0 + t1) / 2, 0.0)
    wid = (t1 - t0) * ed.L + 0.8
    up = z0 - zg
    if STEPS_MAX is None:
        ns = max(3, int(round(up / 0.17))) if up >= 0.2 else 0        # 3 steps; 4-6 to a raised ground floor;
    else:                                                              # none at street level (shops, offices)
        ns = min(STEPS_MAX, int(round(up / 0.17))) if up >= 0.06 else 0   # (2026-12-21) at most STEPS_MAX
        if (ns and up / ns > 0.22) or (not ns and up > 0.22):          # a slope: as many as it takes
            ns = int(math.ceil(up / 0.20))
            STEP_COUNT["slope"] = STEP_COUNT.get("slope", 0) + 1
    STEP_COUNT[ns] = STEP_COUNT.get(ns, 0) + 1
    rise = up / ns if ns else 0.0
    landing = 1.0 if STEPS_MAX is None else 0.6                        # (few steps: a small step, not a landing)
    step_m = mats["steps"]
    for k in range(ns):                                                # stacked; the top step is the landing
        depth = landing + 0.3 * (ns - 1 - k)
        lo, hi = (zg - 0.1 if k == 0 else zg + rise * k), zg + rise * (k + 1)
        B.box(c + ed.nout * depth / 2 + Z * (lo + hi) / 2, ed.u * wid / 2, ed.nout * depth / 2, Z * (hi - lo) / 2,
              step_m, skip=((1, -1), (2, -1)))
    if sty.get("handrail") and ns and STEPS_MAX is None:               # (--steps 0-2: no handrails)
        stair_rail(B, ed, c, wid, ns, rise, zg, z0, sty["handrail"])
    kind = sty["canopy"]
    zc = z1 + 0.30
    if kind == "portal":                                               # (2026-12-22) a big building: a deep flat roof, two
        w2, out = wid / 2 + 0.5, 2.2                                   # columns in front when it is wide
        B.box(c + ed.nout * (out / 2) + Z * (zc + 0.05), ed.u * w2, ed.nout * (out / 2), Z * 0.11, mats["alu_dark"], skip=((1, -1),))
        if wid > 3.6:
            for sg in (-1, 1):
                p = c + ed.u * (w2 - 0.25) * sg + ed.nout * (out - 0.25)
                B.tube(p + Z * (zg - 0.05), p + Z * (zc - 0.06), g.round_section(0.08, 8), mats["steel"])
    if kind == "flat":
        B.box(c + ed.nout * 0.55 + Z * zc, ed.u * (wid / 2 + 0.1), ed.nout * 0.55, Z * 0.04, mats["zinc"], skip=((1, -1),))
    elif kind == "slab":
        B.box(c + ed.nout * 0.65 + Z * (zc + 0.02), ed.u * (wid / 2 + 0.25), ed.nout * 0.65, Z * 0.08, mats["concrete"],
              skip=((1, -1),))
    elif kind == "glass":                                              # glass on two steel brackets
        w2 = wid / 2 + 0.05
        a0, a1 = c - ed.u * w2 + Z * (zc + 0.06), c + ed.u * w2 + Z * (zc + 0.06)
        d = ed.nout * 1.1 - Z * 0.08
        B.face([a0, a1, a1 + d, a0 + d], mats["glass"], want=Z)
        for sg in (-0.8, 0.8):
            p = c + ed.u * w2 * sg
            B.tube(p + Z * (zc - 0.35), p + ed.nout * 0.9 + Z * (zc + 0.0), g.round_section(0.02, 6), mats["steel"])
            B.tube(p + Z * (zc + 0.06), p + d + Z * (zc + 0.06) - ed.nout * 0.1, g.rect_section(0.04, 0.03), mats["steel"])
    elif kind == "roof":                                               # a small tiled roof with wooden brackets
        w2 = wid / 2 + 0.2
        depth = 1.0
        zr = zc + 0.55
        e0, e1 = c - ed.u * w2 + ed.nout * depth + Z * zc, c + ed.u * w2 + ed.nout * depth + Z * zc
        r1 = c + ed.nout * depth + Z * zr
        ridge_w = c + Z * zr
        tiles = mats["tiles"]
        # two slopes from the ridge (out from the wall) down to the sides
        L0, L1 = c - ed.u * w2 + Z * zc, c + ed.u * w2 + Z * zc
        B.face([ridge_w, r1, e0, L0], tiles, want=-ed.u + Z)
        B.face([r1, ridge_w, L1, e1], tiles, want=ed.u + Z)
        B.face([e0, e1, r1], mats["fascia"], want=ed.nout)            # the gable triangle at the front
        for sg in (-1, 1):
            p = c + ed.u * (w2 - 0.12) * sg
            B.tube(p + Z * (zc - 0.45), p + ed.nout * (depth - 0.1) + Z * zc, g.rect_section(0.07, 0.07), mats["wood"])
    if sty.get("door") in ("slide", "double", "portal", "gate"):       # (no house number lamp, no letterbox)
        return
    lp = ed.P(t1, 0.0) + ed.u * 0.35 + ed.nout * 0.06 + Z * (z0 + 1.85)
    B.box(lp, ed.u * 0.07, ed.nout * 0.06, Z * 0.11, mats["lamp"], skip=((1, -1),))
    if rng.random() < 0.7 and sty.get("door") != "flats":              # letterbox on the other side
        lb = ed.P(t0, 0.0) - ed.u * 0.35 + ed.nout * 0.05 + Z * (z0 + 1.0)
        B.box(lb, ed.u * 0.19, ed.nout * 0.05, Z * 0.2, mats["steel" if rng.random() < 0.6 else "zinc"], skip=((1, -1),))


def stair_rail(B, ed, c, wid, ns, rise, zg, z0, hr, H=0.90):
    """handrails beside the entrance steps (entrance: the landing 1 m deep, steps of 30 cm): a tube H over the step
    noses, from the wall over the landing and down the flight, on posts at the wall, the landing's edge and the
    first step; low steps only when hr["on"] (house.P_RAIL), 4+ steps always; one side (hr["side"]) or both - both when the steps are 4 or more; under the rail hr["infill"]
    ('none', 'mid': a second tube, 'bars': a bar panel), with 4+ steps hr["infill_high"] (never bare)"""
    if ns < 4 and not hr.get("on", True):                              # half the low steps have none
        return
    m = B.mat("alu", hr["c"], 0.35, 0.6 if hr["c"][0] > 0.55 else 0.2, textured=False)
    tube = g.round_section(0.021, 5)                                   # thin: 5 sides are enough (triangles)
    post = g.round_section(0.02, 5) if hr["post"] == "round" else g.rect_section(0.04, 0.04)
    run = 0.3 * (ns - 1)                                               # landing edge (1 m out) to the first nose
    infill = hr["infill"] if ns < 4 else hr.get("infill_high", "mid")
    bars = B.mat("railing", hr["c"], material_=cutout_material("bars", hr["c"], metal=0.3)) if infill == "bars" else None
    sides = (-1, 1) if hr["both"] or ns >= 4 else (hr["side"],)
    zr = lambda x: z0 + H - max(0.0, x - 1.0) * rise / 0.3            # noqa: E731  the rail over x m out
    for sg in sides:
        off = c + ed.u * (wid / 2 - 0.06) * sg
        at = lambda x, z: off + ed.nout * x + Z * z                     # noqa: E731
        xe = 1.0 + run - 0.08                                          # the last post: on the first step
        for xa, xb in ((0.16, 1.0), (1.0, xe)):                        # the rail: over the landing, down the flight
            B.tube(at(xa, zr(xa)), at(xb, zr(xb)), tube, m)
        for x, zb in ((0.16, z0), (0.97, z0), (xe, zg + rise)):        # posts (the first clear of the letterbox)
            B.tube(at(x, zb), at(x, zr(x) - 0.02), post, m)
        if infill == "mid":
            for xa, xb in ((0.16, 0.97), (0.97, xe)):
                B.tube(at(xa, zr(xa) - H / 2), at(xb, zr(xb) - H / 2), tube, m)
        elif infill == "bars":                                         # bars stay upright: u along the run
            for xa, xb in ((0.16, 0.97), (0.97, xe)):
                q = [at(xa, zr(xa) - H + 0.10), at(xb, zr(xb) - H + 0.10), at(xb, zr(xb) - 0.06), at(xa, zr(xa) - 0.06)]
                B.face(q, bars, want=ed.u * sg, uv=[(0, 0), (xb - xa, 0), (xb - xa, 1), (0, 1)])


# ----------------------------------------------------------------------------- terrace, balcony

def terrace(B, ed, o, zg, z_floor, sty, rng, mats, shared_ends, rep, max_w=5.0):
    """paving / decking in front of the garden door, a step up to it, an awning / glass roof / pergola, a privacy
    screen along a party wall (shared_ends: (end at t=0, end at t=1) shared with a neighbour)"""
    t0, t1, _, z1, _ = o
    tc = (t0 + t1) / 2
    full = shared_ends[0] or shared_ends[1]                            # row house: the whole width
    w = min(ed.L - 0.2, max_w) if full else min(max(3.0, (t1 - t0) * ed.L + 1.6), ed.L - 0.2, max_w)
    ta, tb = tc - w / 2 / ed.L, tc + w / 2 / ed.L
    if ta < 0.01:
        ta, tb = 0.01, 0.01 + w / ed.L
    if tb > 0.99:
        ta, tb = 0.99 - w / ed.L, 0.99
    ta = max(ta, 0.01)
    depth = sty["terrace_depth"]
    top = zg + 0.12
    pa, pb = ed.P(ta, 0.0, 0.03), ed.P(tb, 0.0, 0.03)
    kind = sty["terrace"]
    slab(B, pa, pb, ed.nout, depth, top, 0.25, mats[kind], mats["concrete"], bottom=False)
    rep["terraces"] = rep.get("terraces", 0) + 1
    if z_floor - top > 0.12:                                           # steps from the door down to it (one,
        c = ed.P(tc, 0.0)                                              # more from a raised ground floor)
        nr = max(2, int(round((z_floor - top) / 0.17)))
        for k in range(nr - 1):
            hi = top + (z_floor - top) * (k + 1) / nr
            d = 0.2 + 0.15 * (nr - 2 - k)
            B.box(c + ed.nout * d + Z * (top + hi) / 2, ed.u * ((t1 - t0) * ed.L / 2 + 0.2), ed.nout * d,
                  Z * (hi - top) / 2, mats["steps"], skip=((1, -1), (2, -1)))
    cover = sty["terrace_cover"]
    zt = z1 + 0.35
    if cover == "awning":
        ca, cb = ed.P(ta + 0.15 / ed.L, zt, 0.12), ed.P(tb - 0.15 / ed.L, zt, 0.12)
        B.box((ca + cb) / 2, (cb - ca) / 2, ed.nout * 0.11, Z * 0.11, mats["awning_box"], skip=((1, -1),))
        rep["awnings"] = rep.get("awnings", 0) + 1
        if sty["awning_out"]:
            out = min(depth - 0.2, 2.8)
            d = ed.nout * out - Z * out * 0.38
            a0, a1 = ca + ed.nout * 0.1 - Z * 0.05, cb + ed.nout * 0.1 - Z * 0.05
            B.face([a0, a1, a1 + d, a0 + d], mats["awning"], want=Z + ed.nout * 0.1)
            B.face([a0 + d, a1 + d, a1 + d - Z * 0.22, a0 + d - Z * 0.22], mats["awning"], want=ed.nout)
            for p in (a0, a1):                                         # the folding arms
                B.tube(p, p + d * 0.95, g.round_section(0.018, 5), mats["alu"])
    elif cover in ("glassroof", "pergola"):
        zr = min(zt + 0.15, z_floor + 2.75)
        outw = depth - 0.15
        posts = [ed.P(ta + 0.12 / ed.L, 0.0, outw), ed.P(tb - 0.12 / ed.L, 0.0, outw)]
        pm = mats["alu_dark"] if cover == "glassroof" else mats["wood"]
        sec = g.rect_section(0.10, 0.10) if cover == "glassroof" else g.rect_section(0.12, 0.12)
        zf = zr - 0.30                                                 # the front beam is lower: falls away
        for p in posts:
            B.tube(p + Z * (top - 0.02), p + Z * (zf - 0.08), sec, pm, caps=True)
        f0, f1 = posts[0] + Z * zf, posts[1] + Z * zf
        B.tube(f0 - ed.u * 0.12, f1 + ed.u * 0.12, g.rect_section(0.14, 0.12), pm, side=ed.nout)
        w0, w1 = ed.P(ta + 0.05 / ed.L, zr, 0.02), ed.P(tb - 0.05 / ed.L, zr, 0.02)
        B.tube(w0, w1, g.rect_section(0.12, 0.10), pm, side=ed.nout)
        nr = max(2, int((tb - ta) * ed.L / (0.9 if cover == "glassroof" else 0.6)) + 1)
        for k in range(nr):
            s = ta + 0.08 / ed.L + (tb - ta - 0.16 / ed.L) * k / (nr - 1)
            p0 = ed.P(s, zr + 0.04, 0.02)
            p1 = ed.P(s, zf + 0.04, outw + 0.25)
            B.tube(p0, p1, g.rect_section(0.06, 0.10 if cover == "pergola" else 0.06), pm, side=ed.u)
        if cover == "glassroof":
            g0, g1 = w0 + Z * 0.08, w1 + Z * 0.08
            h0, h1 = ed.P(ta + 0.05 / ed.L, zf + 0.08, outw + 0.25), ed.P(tb - 0.05 / ed.L, zf + 0.08, outw + 0.25)
            B.face([g0, g1, h1, h0], mats["glass"], want=Z)
        rep[cover] = rep.get(cover, 0) + 1
    if sty["screen"] and full:                                         # privacy screen on the party wall line
        for end, sh in ((0.0, shared_ends[0]), (1.0, shared_ends[1])):
            if not sh or end == 0.0:                                   # the house at the other end builds it
                continue
            p = ed.P(end, 0.0)
            ins = -ed.u if end == 1.0 else ed.u
            c = p + ed.nout * (min(depth, 3.0) / 2 + 0.05) + ins * 0.03 + Z * (top + 0.9)
            B.box(c, ins * 0.025, ed.nout * min(depth, 3.0) / 2, Z * 0.9, mats["screen"])
            rep["screens"] = rep.get("screens", 0) + 1


def balcony(B, ed, o, sty, mats, rng, rep, posts_to=None, width=None, depth=None, centre=None):
    """a balcony at the upper door o: slab (cantilevered, or on two posts down to posts_to), railing;
    width (m) and centre (0..1 along the wall; a balcony across the door and the living window beside it)"""
    t0, t1, z0, _, _ = o
    w = min(width or max(2.6, (t1 - t0) * ed.L + 1.4), ed.L - 0.4)
    tc = centre if centre is not None else (t0 + t1) / 2
    ta, tb = max(0.02, tc - w / 2 / ed.L), min(0.98, tc + w / 2 / ed.L)
    depth = depth or sty["balcony_depth"]
    pa, pb = ed.P(ta, 0.0, 0.0), ed.P(tb, 0.0, 0.0)
    top = z0 - 0.02
    kind = sty["balcony_slab"]
    slab(B, pa, pb, ed.nout, depth, top, 0.18 if kind == "concrete" else 0.14,
         mats["decking"] if kind == "wood" else mats["concrete"], mats["concrete"] if kind == "concrete" else mats["alu_dark"])
    if posts_to is not None:
        for t in (ta + 0.1 / ed.L, tb - 0.1 / ed.L):
            p = ed.P(t, 0.0, depth - 0.12)
            B.tube(p + Z * (posts_to - 0.02), p + Z * (top - 0.14), g.rect_section(0.10, 0.10) if sty["posts"] == "steel"
                   else g.rect_section(0.12, 0.12), mats["alu_dark"] if sty["posts"] == "steel" else mats["wood"], caps=True)
    pts = [ed.P(ta, 0.0, 0.0), ed.P(ta, 0.0, depth - 0.04), ed.P(tb, 0.0, depth - 0.04), ed.P(tb, 0.0, 0.0)]
    out = lambda a, b, c=(ed.P(tc, 0.0, depth / 2)): np.array([*((a + b) / 2 - c)[:2], 0.0])    # noqa: E731
    railing(B, pts, top, 1.0, mats["railing"], mats["rail"], sty["railing"], out)
    rep["balconies"] = rep.get("balconies", 0) + 1


# ----------------------------------------------------------------------------- roof parts

def roof_frame(P, n):
    """horizontal along the slope (S), up the slope (T), downhill in plan (h)"""
    S = g.unit(np.cross(Z, n))
    T = np.cross(n, S)
    h = g.unit(np.array([n[0], n[1], 0.0]))
    return S, T, h


def interval_at(P, n, d, z):
    """the s-intervals where the horizontal line at height z crosses the roof face"""
    S, T, _ = roof_frame(P, n)
    s = P @ S
    tt = P @ T
    t_line = (z - d * n[2]) / T[2]
    xs = []
    for i in range(len(P)):
        j = (i + 1) % len(P)
        if (tt[i] - t_line) * (tt[j] - t_line) < 0:
            xs.append(s[i] + (s[j] - s[i]) * (t_line - tt[i]) / (tt[j] - tt[i]))
    xs.sort()
    return S, T, t_line, [(xs[k], xs[k + 1]) for k in range(0, len(xs) - 1, 2)]


# (2026-12-22) a module on a house: 30 % smaller than before (1.0 x 1.7), and more of them: they fill the face
PV_W, PV_H = 0.70, 1.19
PV_GAP = 0.02


def pv_array(B, P, n, d, mats, rng, rep, holes=(), fill=None):
    """solar modules (PV_W x PV_H, upright) on a roof face, kept 0.35 m from its edges: as many rows as fit (fill: the
    share of the face's usable width and height they take, else drawn: mostly nearly all of it), left out where a roof
    window, a dormer or the chimney is (holes: (s0, s1, t0, t1) along / up the slope) - so they run round it.
    Modules side by side are one quad (the texture repeats) -> number of modules"""
    S, T, h = roof_frame(P, n)
    s_, t_ = P @ S, P @ T
    t0, t1 = float(t_.min()) + 0.40, float(t_.max()) - 0.40
    pw, ph = PV_W + PV_GAP, PV_H + PV_GAP
    fill = float(rng.choice([1.0, 1.0, 1.0, 0.85])) if fill is None else fill
    rows = int((t1 - t0) / ph)
    if rows < 1:
        return 0
    use = max(1, int(round(rows * fill)))
    t0 += (t1 - t0 - rows * ph) * 0.5 + (rows - use) * ph * float(rng.choice([0.5, 1.0]))   # (upper part of the roof)
    s_lo, s_hi = float(s_.min()), float(s_.max())
    cols = min(int((s_hi - s_lo - 0.7) / pw), 24)                      # (17 m: a whole house's roof, not a 60 m wing)
    if cols < 2:
        return 0
    s0 = (s_lo + s_hi) / 2 - cols * pw / 2
    skip = int(round(cols * (1 - fill) / 2)) if fill < 1 else 0
    ok = np.zeros((use, cols), bool)
    for r in range(use):
        ta, tb = t0 + r * ph, t0 + (r + 1) * ph
        iv = []
        for t in (ta, tb):                                             # the face's width at both ends of the row
            z = T[2] * t + n[2] * d
            q = interval_at(P, n, d, z)[3]
            if not q:
                iv = None
                break
            iv.append(max(q, key=lambda v: v[1] - v[0]))
        if iv is None:
            continue
        a, b = max(iv[0][0], iv[1][0]) + 0.35, min(iv[0][1], iv[1][1]) - 0.35
        for c in range(skip, cols - skip):
            x0, x1 = s0 + c * pw, s0 + (c + 1) * pw
            ok[r, c] = x0 >= a and x1 <= b and not any(x0 < q[1] + 0.10 and x1 > q[0] - 0.10 and ta < q[3] + 0.10 and
                                                        tb > q[2] - 0.10 for q in holes)
    if ok.sum() < 6:
        return 0
    corner = lambda s, t: S * s + T * t + n * (d + 0.10)                # noqa: E731
    left = ok.copy()
    for r in range(use):                                               # rectangles: a run in a row, down as many rows as
        c = 0                                                          # have the same run
        while c < cols:
            if not left[r, c]:
                c += 1
                continue
            e = c
            while e + 1 < cols and left[r, e + 1]:
                e += 1
            r2 = r
            while r2 + 1 < use and left[r2 + 1, c:e + 1].all() and not (c and left[r2 + 1, c - 1]) and \
                    not (e + 1 < cols and left[r2 + 1, e + 1]):
                r2 += 1
            left[r:r2 + 1, c:e + 1] = False
            nc, nr = e - c + 1, r2 - r + 1
            sa, sb, ta, tb = s0 + c * pw, s0 + (e + 1) * pw, t0 + r * ph, t0 + (r2 + 1) * ph
            q = [corner(sa, ta), corner(sb, ta), corner(sb, tb), corner(sa, tb)]
            B.face(q, mats["pv"], want=n, uv=[(0, 0), (nc, 0), (nc, nr), (0, nr)])
            mid = sum(q) / 4
            for i in range(4):
                j = (i + 1) % 4
                B.face([q[i], q[j], q[j] - n * 0.06, q[i] - n * 0.06], mats["alu_dark"], want=(q[i] + q[j]) / 2 - mid)
            c = e + 1
    k = int(ok.sum())
    rep["pv_modules"] = rep.get("pv_modules", 0) + k
    rep["pv_m2"] = rep.get("pv_m2", 0) + int(round(k * PV_W * PV_H))
    rep["pv_roofs"] = rep.get("pv_roofs", 0) + 1
    return k


def dormer(B, P, n, d, s_c, width, z_floor, kind, mats, win_kind_, frame_c, rep, roof_mat, wall_mat, fascia_mat):
    """a dormer on the roof face (P, n, d) centred at s_c: front wall (window(s)) from the roof up, side
    cheeks down to the roof, a shed roof (18 deg) or a gable roof (40 deg) back into the main roof"""
    S, T, h = roof_frame(P, n)
    tan_a = math.sqrt(max(1 - n[2] ** 2, 1e-9)) / n[2]
    w_, h_ = WIN_SIZE(win_kind_)
    zb, zt, zw = dormer_heights(P, z_floor, h_)                        # wall meets roof / wall top / window
    _, _, tl, _ = interval_at(P, n, d, zb)
    base = S * s_c + T * tl + n * d
    base[2] = zb
    a, b = base - S * width / 2, base + S * width / 2
    ed = g.Edge(a[:2], b[:2])
    if float(ed.nout @ h) < 0:
        ed = g.Edge(b[:2], a[:2])
        a, b = b, a
    side = g.unit(np.array([*(a - b)[:2], 0.0]))                       # outward at a (-side at b)
    back = -h
    at = lambda p, z: np.array([p[0], p[1], z])                        # noqa: E731
    on_roof = lambda p, dist: at(p + back * dist, zb + tan_a * dist)   # noqa: E731
    nwin = 2 if width >= 3.2 else 1
    ops = []
    for k in range(nwin):
        tcen = (k + 1) / (nwin + 1)
        ops.append((tcen - w_ / 2 / ed.L, tcen + w_ / 2 / ed.L, zw, min(zw + h_, zt - 0.12)))
    if kind == "gable":
        zr = zt + width / 2 * math.tan(math.radians(40))
        prof = [(0.0, zt), (0.5, zr), (1.0, zt)]
    else:
        prof = [(0.0, zt), (1.0, zt)]
    g.build_wall(B, ed, zb, prof, ops, wall_mat)
    for o in ops:
        glazed(B, ed, o, 0.10, zb, wall_mat, win_kind_, frame_c, None,
               ("dormer", round(float(ed.a[0]), 2), round(float(ed.a[1]), 2), round(o[0], 3)))
        rep["windows"] = rep.get("windows", 0) + 1
    dist_c = (zt - zb) / max(tan_a, 0.3)                               # where the cheeks' top meets the roof
    if kind == "shed":
        tan_b = shed_slope(P, n, zb, zt)
        dist = (zt - zb) / max(tan_a - tan_b, 0.05)
        for p, sg in ((a, 1), (b, -1)):
            B.face([p, at(p, zt), on_roof(p, dist)], wall_mat, want=side * sg)
        ov, sv = 0.25, 0.12
        fa, fb = at(a + h * ov + side * sv, zt - ov * tan_b), at(b + h * ov - side * sv, zt - ov * tan_b)
        ka, kb = at(a + back * dist + side * sv, zt + tan_b * dist), at(b + back * dist - side * sv, zt + tan_b * dist)
        top_n = g.unit(np.cross(fb - fa, ka - fa))
        top_n = top_n if top_n[2] > 0 else -top_n
        th = Z * 0.14
        B.face([fa, fb, kb, ka], roof_mat, want=top_n, metric=True,
               uv=[(float(q @ S) * 0.5, float(q @ back) * 0.5) for q in (fa, fb, kb, ka)])
        B.face([fa - th, fb - th, kb - th, ka - th], fascia_mat, want=-Z)
        B.face([fa, fb, fb - th, fa - th], fascia_mat, want=h)
        B.face([fa, ka, ka - th, fa - th], fascia_mat, want=side)
        B.face([fb, kb, kb - th, fb - th], fascia_mat, want=-side)
    else:
        for p, sg in ((a, 1), (b, -1)):
            B.face([p, at(p, zt), at(p + back * dist_c, zt)], wall_mat, want=side * sg)
        m = (a + b) / 2
        ov, sv = 0.2, 0.15
        ze = zt - sv * math.tan(math.radians(40))
        dist_e = (ze - zb) / max(tan_a, 0.3)
        dist_r = (zr - zb) / max(tan_a, 0.3)
        r_f, r_k = at(m + h * ov, zr), at(m + back * dist_r, zr)
        th = Z * 0.12
        for p, sg in ((a, 1), (b, -1)):
            e_f = at(p + h * ov + side * sg * sv, ze)
            e_k = at(p + back * dist_e + side * sg * sv, ze)
            sn = g.unit(np.cross(e_f - r_f, r_k - r_f))
            sn = sn if sn[2] > 0 else -sn
            B.face([r_f, e_f, e_k, r_k], roof_mat, want=sn, metric=True,
                   uv=[(float(q @ back) * 0.5, float(q @ Z) * 0.5 / 0.77) for q in (r_f, e_f, e_k, r_k)])
            B.face([r_f - th, e_f - th, e_k - th, r_k - th], fascia_mat, want=-sn)
            B.face([r_f, e_f, e_f - th, r_f - th], fascia_mat, want=h)
    rep["dormers"] = rep.get("dormers", 0) + 1
    return a, b


def shed_slope(P, n, zb, zt):
    """a shed dormer's roof slope (tan): 18 deg, flatter when the main roof is shallow, so that the dormer roof
    meets the main roof at least 25 cm below its ridge; None: no shed dormer fits"""
    tan_a = math.sqrt(max(1 - n[2] ** 2, 1e-9)) / n[2]
    D = (float(P[:, 2].max()) - 0.25 - zb) / max(tan_a, 1e-3)          # how far back the roof goes up
    if D <= 0.5:
        return None
    tb = min(math.tan(math.radians(18)), tan_a - (zt - zb) / D)
    return tb if tb >= math.tan(math.radians(4)) else None


def dormer_fits(P, n, z_floor, width, kind, win_h):
    """does a dormer of this kind fit under the main roof's ridge?"""
    zb, zt, _ = dormer_heights(P, z_floor, win_h)
    if kind == "shed":
        return shed_slope(P, n, zb, zt) is not None
    zr = zt + width / 2 * math.tan(math.radians(40))
    return zr <= float(P[:, 2].max()) - 0.3


def dormer_heights(P, z_floor, win_h):
    """a dormer's heights: where its front wall meets the roof (45 cm over the roof storey's floor, at least
    50 cm over the eaves), its window (sill 30 cm over the roof, at least 95 cm over the floor), the wall top"""
    zb = max(z_floor + 0.45, float(P[:, 2].min()) + 0.5)
    zw = max(z_floor + 0.95, zb + 0.30)
    zt = max(z_floor + 2.45, zw + win_h + 0.22)
    return zb, zt, zw


WIN_SIZE = lambda kind: tuple(float(v) for v in kind.split("_")[1].split("x")[:1] +           # noqa: E731
                                                  [kind.split("_")[1].split("x")[1]])


# ----------------------------------------------------------------------------- shop fronts (house.py: use profile)

SHOP_CATS = ("shop", "food", "office", "vacant")                       # atlas rows
SN = 6                                                                 # tiles per row


def shop_tile(rng, cat):
    """one view into a shop / cafe / office / empty shop (TI x TI x 3, row 0 at the bottom): lit, things on shelves
    or tables, posters on the glass, the street reflected weaker than in a flat's window"""
    y, x = np.mgrid[0:TI, 0:TI] / (TI - 1.0)
    nz = lambda f: g._noise(TI, rng, ((f, 1.0),))[:TI, :TI]             # noqa: E731
    warm = cat == "food" or rng.random() < 0.35
    light = np.array([1.05, 0.97, 0.85]) if warm else np.array([0.97, 1.0, 1.04])
    wall = float(rng.uniform(0.45, 0.8)) if cat != "vacant" else float(rng.uniform(0.25, 0.45))
    out = (wall * (1 + 0.08 * nz(3)))[..., None] * light
    out[y < 0.14] *= 0.55                                              # the floor
    out[y > 0.9] *= 0.8                                                # the ceiling
    for k in range(int(rng.integers(2, 5))):                           # ceiling lights
        cx = (k + 0.5) / 4 + float(rng.uniform(-0.05, 0.05))
        out[(np.abs(x - cx) < 0.06) & (y > 0.92) & (y < 0.95)] = (1.0, 0.98, 0.92)
    if cat == "shop":
        kind = _wpick([("shelves", 40), ("clothes", 35), ("display", 25)], rng)
        if kind == "shelves":                                          # shelves with goods in many colours
            for row in np.arange(0.2, 0.85, float(rng.uniform(0.11, 0.16))):
                band = (y > row) & (y < row + 0.08)
                hue = rng.random((1, 12))
                cols = np.stack([0.4 + 0.5 * hue, 0.35 + 0.5 * np.roll(hue, 3), 0.3 + 0.5 * np.roll(hue, 7)], -1)[0]
                k = np.clip((x * 12).astype(int), 0, 11)
                out = np.where(band[..., None], cols[k] * (0.85 + 0.15 * nz(40))[..., None], out)
                out[(y > row - 0.012) & (y < row)] *= 0.5
        elif kind == "clothes":                                        # rails with clothes, a mannequin
            for rr in range(int(rng.integers(1, 3))):
                x0, x1 = sorted(rng.uniform(0.05, 0.95, 2))
                yt = float(rng.uniform(0.55, 0.75))
                cl = np.array(_wpick([((0.15, 0.15, 0.18), 3), ((0.75, 0.72, 0.68), 2), ((0.6, 0.15, 0.15), 1),
                                      ((0.2, 0.3, 0.5), 2), ((0.85, 0.85, 0.82), 2)], rng))
                stripes = 0.8 + 0.2 * np.cos(x * 2 * np.pi * float(rng.uniform(25, 45)))
                m = (x > x0) & (x < x1) & (y < yt) & (y > yt - float(rng.uniform(0.25, 0.4)))
                out = np.where(m[..., None], cl * stripes[..., None], out)
            if rng.random() < 0.6:
                cx = float(rng.uniform(0.2, 0.8))
                m = ((x - cx) / 0.05) ** 2 + ((y - 0.45) / 0.3) ** 2 < 1
                out = np.where(m[..., None], np.array([0.9, 0.88, 0.85]) * 0.9, out)
        else:                                                          # a display table, a few big things
            out[(y > 0.14) & (y < 0.3) & (x > 0.2) & (x < 0.8)] *= 0.6
            for _ in range(int(rng.integers(2, 6))):
                cx, w, h = float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.05, 0.15)), float(rng.uniform(0.08, 0.3))
                c = rng.uniform(0.2, 0.9, 3)
                out[(np.abs(x - cx) < w) & (y > 0.3) & (y < 0.3 + h)] = c
        if rng.random() < 0.45:                                        # a poster / sale sticker on the glass
            cx, cy = float(rng.uniform(0.15, 0.85)), float(rng.uniform(0.35, 0.75))
            c = np.array(_wpick([((0.85, 0.1, 0.1), 3), ((0.95, 0.8, 0.1), 2), ((0.95, 0.95, 0.95), 2)], rng))
            out[(np.abs(x - cx) < 0.12) & (np.abs(y - cy) < 0.08)] = c
    elif cat == "food":                                                # tables, chairs, pendant lamps, a counter
        out[(y > 0.14) & (y < 0.4) & (x > float(rng.uniform(0.55, 0.75)))] *= 0.55
        for _ in range(int(rng.integers(2, 5))):
            cx = float(rng.uniform(0.1, 0.7))
            out[(np.abs(x - cx) < 0.07) & (y > 0.26) & (y < 0.29)] = (0.25, 0.17, 0.12)
            out[(np.abs(x - cx) < 0.01) & (y > 0.14) & (y < 0.26)] = (0.2, 0.2, 0.2)
            for sx in (-0.09, 0.09):
                out[(np.abs(x - cx - sx) < 0.025) & (y > 0.14) & (y < 0.3)] *= 0.45
        for _ in range(int(rng.integers(2, 5))):
            cx, cy = float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.62, 0.8))
            glow = np.exp(-((x - cx) ** 2 + ((y - cy) * 1.5) ** 2) / 0.004)
            out = out + glow[..., None] * np.array([1.0, 0.75, 0.4]) * 0.8
    elif cat == "office":                                              # desks, screens, slatted blinds
        out[(y > 0.25) & (y < 0.29)] *= 0.5
        for _ in range(int(rng.integers(2, 5))):
            cx = float(rng.uniform(0.1, 0.9))
            out[(np.abs(x - cx) < 0.045) & (y > 0.3) & (y < 0.38)] = (0.08, 0.09, 0.12)
        hdown = float(rng.uniform(0.0, 0.7))
        sl = ((y / 0.035) % 1.0) < 0.6
        out = np.where(((y > 1 - hdown) & sl)[..., None], np.array([0.82, 0.82, 0.8]), out)
    else:                                                              # empty: paper on the glass or a bare room
        if rng.random() < 0.5:                                         # sheets of paper, a few gaps
            paper = np.array([0.86, 0.84, 0.76]) * (0.94 + 0.06 * nz(6))[..., None]
            cover = np.ones_like(x, bool)
            for _ in range(int(rng.integers(0, 3))):
                gx, gy = float(rng.uniform(0, 0.9)), float(rng.uniform(0.1, 0.9))
                cover &= ~((x > gx) & (x < gx + float(rng.uniform(0.05, 0.2))) & (y > gy) & (y < gy + float(rng.uniform(0.05, 0.2))))
            for k in range(1, 4):                                      # the sheets' edges
                cover &= ~(np.abs(x - k / 4) < 0.004)
            out = np.where(cover[..., None], paper, out)
        if rng.random() < 0.6:                                         # a 'to let' board
            cx = float(rng.uniform(0.25, 0.75))
            out[(np.abs(x - cx) < 0.14) & (np.abs(y - 0.6) < 0.09)] = (0.9, 0.9, 0.88)
            out[(np.abs(x - cx) < 0.12) & (np.abs(y - 0.63) < 0.025)] = (0.75, 0.1, 0.1)
    sky = np.array([0.56, 0.63, 0.72]) * float(rng.uniform(0.75, 1.05))
    refl = sky[None, None, :] * (0.6 + 0.4 * y)[..., None]
    r = float(rng.uniform(0.12, 0.3)) * (0.5 + 0.7 * y)
    out = out * (1 - r[..., None]) + refl * r[..., None]
    for _ in range(int(rng.integers(0, 2))):
        off, wdt = float(rng.uniform(-0.4, 1.2)), float(rng.uniform(0.05, 0.15))
        out = out + 0.10 * np.exp(-((x * 0.7 - y * 0.6 - off) / wdt) ** 2)[..., None]
    return np.clip(out, 0, 1)


def shop_interior_material():
    """the shared material of the views into shops (atlas: a row per SHOP_CATS, SN tiles each), a bit of emission:
    a lit shop reads brighter than the street"""
    name = "shop_interiors"
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    rng = np.random.default_rng(g.stable(name) % (2 ** 32))
    atlas = np.ones((len(SHOP_CATS) * TI, SN * TI, 4), np.float32)
    for j, cat in enumerate(SHOP_CATS):
        for i in range(SN):
            atlas[j * TI:(j + 1) * TI, i * TI:(i + 1) * TI, :3] = shop_tile(rng, cat)
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = _rgba_image(name, atlas)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.1
    for key in ("Emission Color", "Emission"):
        if key in bsdf.inputs:
            nt.links.new(tex.outputs["Color"], bsdf.inputs[key])
            break
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = 0.25
    m.diffuse_color = (0.5, 0.5, 0.5, 1.0)
    return m


def shop_glazed(B, ed, o, depth, zb, wall_mat, kind, frame_c, cat, key):
    """a shop window / door: reveals, the cut-out frame at depth, a view into the shop (cat) behind it"""
    fm = frame_mat(B, kind, frame_c)
    g.build_opening(B, ed, o[:4], depth, zb, wall_mat, fm, None)
    im = B.mat("bpy", (0, 0, 0), material_=shop_interior_material())
    r = np.random.default_rng(g.stable(*key) % (2 ** 32))
    j = SHOP_CATS.index(cat if cat in SHOP_CATS else "shop")
    i = int(r.integers(SN))
    eu, ev = 0.5 / (SN * TI), 0.5 / (len(SHOP_CATS) * TI)
    u0, u1 = i / SN + eu, (i + 1) / SN - eu
    v0, v1 = j / len(SHOP_CATS) + ev, (j + 1) / len(SHOP_CATS) - ev
    if r.random() < 0.5:
        u0, u1 = u1, u0
    t0, t1, z0, z1 = o[:4]
    d = -ed.nout * (depth + 0.015)
    ns = max(1, int(math.ceil((t1 - t0) * ed.L / 1.7)))                # a tile per 1.7 m at most (no stretched view)
    for k in range(ns):
        a, b = t0 + (t1 - t0) * k / ns, t0 + (t1 - t0) * (k + 1) / ns
        if k:
            i = int(r.integers(SN))
            u0, u1 = i / SN + eu, (i + 1) / SN - eu
            if r.random() < 0.5:
                u0, u1 = u1, u0
        B.face([ed.P(a, z0) + d, ed.P(b, z0) + d, ed.P(b, z1) + d, ed.P(a, z1) + d], im, want=ed.nout,
               uv=[(u0, v0), (u1, v0), (u1, v1), (u0, v1)])


SIGN_C = [((0.08, 0.08, 0.09), 20), ((0.92, 0.92, 0.9), 14), ((0.62, 0.08, 0.1), 10), ((0.1, 0.22, 0.45), 9),
          ((0.12, 0.35, 0.2), 7), ((0.85, 0.62, 0.1), 5), ((0.35, 0.22, 0.14), 6), ((0.45, 0.47, 0.5), 8),
          ((0.8, 0.3, 0.12), 4), ((0.55, 0.1, 0.35), 3)]
FRAME_SHOP = [((0.13, 0.14, 0.15), 40), (ALU, 25), ((0.92, 0.92, 0.9), 15), ((0.3, 0.2, 0.13), 10),
              ((0.35, 0.36, 0.38), 10)]
AWNING_SHOP = [((0.55, 0.1, 0.1), 3), ((0.12, 0.25, 0.18), 3), ((0.18, 0.2, 0.3), 2), ((0.82, 0.78, 0.68), 3),
               ((0.3, 0.3, 0.32), 2), ((0.75, 0.45, 0.12), 1)]


def shop_unit_style(rng, cat):
    """one shop's look: frame colour, sign colour / variant, awning, blade sign"""
    return {"frame": _wpick(FRAME_SHOP, rng), "sign": _wpick(SIGN_C, rng), "sign_k": int(rng.integers(SIGN_VARIANTS)),
            "sign_h": float(rng.uniform(0.42, 0.62)), "awning": _wpick(AWNING_SHOP, rng),
            "awning_style": "stripe" if rng.random() < 0.35 else "plain",
            "awning_p": {"food": 0.75, "shop": 0.2, "office": 0.0, "vacant": 0.0}.get(cat, 0.1),
            "blade_p": {"food": 0.35, "shop": 0.35, "office": 0.1, "vacant": 0.0}.get(cat, 0.2),
            "riser": _wpick([(0.0, 3), (0.25, 3), (0.45, 2)], rng) if cat != "office" else 0.6,
            "transom": rng.random() < 0.45, "cat": cat}


def shop_dress(B, ed, ta, tb, z_glass, z_band, u, zg, mats, rng, rep, seating=0, out_max=2.4, z_awn=None, t_door=None):
    """what hangs on the wall over one shop (ta..tb along the wall): the sign on the band above the glass (at most
    8 m, over the door's side), a blade sign standing out, an awning over the ground floor glass (z_awn); cafe tables
    in front (seating: how many at most)"""
    L = (tb - ta) * ed.L
    if L < 1.2:
        return
    cat = u["cat"]
    if cat != "vacant" and z_band - z_glass >= 0.35:                   # the sign: a light box on the band
        h = min(u["sign_h"], z_band - z_glass - 0.1)
        zc = z_glass + 0.08 + h / 2
        w = min(L - 0.3, max(1.2, L * float(rng.uniform(0.55, 0.95))), float(rng.uniform(4.0, 8.0)))
        tc = (ta + tb) / 2 if t_door is None else min(max(t_door, ta + w / 2 / ed.L + 0.1 / ed.L), tb - w / 2 / ed.L - 0.1 / ed.L)
        c = ed.P(tc, zc, 0.06)
        sm = B.mat(sign_kind(u['sign_k'], u["sign"]), u["sign"], 0.4)
        bm = B.mat("alu", (0.15, 0.15, 0.16), 0.5, 0.3, textured=False)
        B.box(c, ed.u * (w / 2), ed.nout * 0.06, Z * (h / 2), bm, skip=((1, -1), (1, 1)))
        p0, p1 = c - ed.u * w / 2 + ed.nout * 0.06, c + ed.u * w / 2 + ed.nout * 0.06
        B.face([p0 - Z * h / 2, p1 - Z * h / 2, p1 + Z * h / 2, p0 + Z * h / 2], sm, want=ed.nout,
               uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
        rep["signs"] = rep.get("signs", 0) + 1
    if rng.random() < u["blade_p"]:                                    # a blade sign at the shop's edge
        t = ta + 0.25 / ed.L if rng.random() < 0.5 else tb - 0.25 / ed.L
        zc = z_band + 0.6
        base = ed.P(t, zc)
        sm = B.mat(sign_kind((u['sign_k'] + 3) % SIGN_VARIANTS, u["sign"]), u["sign"], 0.4)
        B.tube(base + Z * 0.33, base + ed.nout * 0.75 + Z * 0.33, g.rect_section(0.03, 0.03), mats["steel"])
        c = base + ed.nout * 0.5
        for sg in (1, -1):
            q = [c - ed.nout * 0.25 + ed.u * 0.02 * sg - Z * 0.3, c + ed.nout * 0.25 + ed.u * 0.02 * sg - Z * 0.3,
                 c + ed.nout * 0.25 + ed.u * 0.02 * sg + Z * 0.3, c - ed.nout * 0.25 + ed.u * 0.02 * sg + Z * 0.3]
            B.face(q, sm, want=ed.u * sg, uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
        rep["blade_signs"] = rep.get("blade_signs", 0) + 1
    if rng.random() < u["awning_p"] or (seating and cat == "food"):    # an awning over the glass
        zt = (z_glass if z_awn is None else z_awn) + 0.05
        out = min(out_max, float(rng.uniform(1.3, 2.3)))
        drop = min(out * 0.35, max(0.0, zt - zg - 2.3))
        ca, cb = ed.P(ta + 0.1 / ed.L, zt, 0.1), ed.P(tb - 0.1 / ed.L, zt, 0.1)
        B.box((ca + cb) / 2, (cb - ca) / 2, ed.nout * 0.1, Z * 0.1, mats["alu"], skip=((1, -1),))
        am = B.mat(f"awning_{u['awning_style']}", u["awning"], 0.8)
        d = ed.nout * out - Z * drop
        a0, a1 = ca + ed.nout * 0.1 - Z * 0.05, cb + ed.nout * 0.1 - Z * 0.05
        B.face([a0, a1, a1 + d, a0 + d], am, want=Z + ed.nout * 0.1)
        B.face([a0 + d, a1 + d, a1 + d - Z * 0.25, a0 + d - Z * 0.25], am, want=ed.nout)
        for p in (a0, a1):
            B.tube(p, p + d * 0.95, g.round_section(0.018, 5), mats["alu"])
        rep["shop_awnings"] = rep.get("shop_awnings", 0) + 1
    if seating and cat == "food":                                      # cafe tables on the pavement
        n = max(1, min(int(seating), int(L / 1.9)))
        tm = B.mat("alu", (0.2, 0.2, 0.21), 0.5, 0.4, textured=False)
        cm = B.mat("alu", _wpick([((0.2, 0.2, 0.21), 3), ((0.75, 0.72, 0.66), 2), ((0.35, 0.22, 0.14), 2)], rng),
                   0.6, 0.2, textured=False)
        for k in range(n):
            t = ta + (tb - ta) * (k + 0.5) / n
            c = ed.P(t, 0.0, 1.25) + Z * zg
            B.tube(c, c + Z * 0.72, g.round_section(0.025, 5), tm)
            disc = [c + Z * 0.74 + (ed.u * math.cos(a) + ed.nout * math.sin(a)) * 0.33 for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
            B.face(disc, tm, want=Z)
            for sg in (1, -1):                                         # two chairs
                q = c + ed.u * 0.5 * sg
                B.box(q + Z * 0.45, ed.u * 0.2, ed.nout * 0.2, Z * 0.025, cm, skip=())
                B.box(q + ed.u * 0.19 * sg + Z * 0.68, ed.u * 0.02, ed.nout * 0.2, Z * 0.22, cm, skip=())
                for dx in (-0.17, 0.17):
                    for dy in (-0.17, 0.17):
                        p = q + ed.u * dx + ed.nout * dy
                        B.tube(p, p + Z * 0.43, g.round_section(0.012, 4), cm)
        rep["cafe_tables"] = rep.get("cafe_tables", 0) + n
