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
    """one solar module 1.0 x 1.7 m: 6 x 10 cells, thin silver lines, an aluminium frame"""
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
    fm = B.mat("bpy", frame_c, material_=window_frame(kind, frame_c))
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
    pm = B.mat(kind, bs["frame"] if bs["glass"] != "blocks" else (0.70, 0.70, 0.67), 0.35)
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
    ns = max(3, int(round((z0 - zg) / 0.17)))                         # 3 steps; 4-6 to a raised ground floor
    rise = (z0 - zg) / ns
    step_m = mats["steps"]
    for k in range(ns):                                                # stacked; the top step is the landing
        depth = 1.0 + 0.3 * (ns - 1 - k)
        lo, hi = (zg - 0.1 if k == 0 else zg + rise * k), zg + rise * (k + 1)
        B.box(c + ed.nout * depth / 2 + Z * (lo + hi) / 2, ed.u * wid / 2, ed.nout * depth / 2, Z * (hi - lo) / 2,
              step_m, skip=((1, -1), (2, -1)))
    if sty.get("handrail"):
        stair_rail(B, ed, c, wid, ns, rise, zg, z0, sty["handrail"])
    kind = sty["canopy"]
    zc = z1 + 0.30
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
    lp = ed.P(t1, 0.0) + ed.u * 0.35 + ed.nout * 0.06 + Z * (z0 + 1.85)
    B.box(lp, ed.u * 0.07, ed.nout * 0.06, Z * 0.11, mats["lamp"], skip=((1, -1),))
    if rng.random() < 0.7:                                             # letterbox on the other side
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


def pv_array(B, P, n, d, mats, rng, rep, max_rows=3, max_cols=9):
    """solar modules (portrait 1.0 x 1.7) in one block on a roof face, kept 0.45 m from its edges"""
    zmin, zmax = float(P[:, 2].min()), float(P[:, 2].max())
    S, T, h = roof_frame(P, n)
    tan_a = math.sqrt(max(1 - n[2] ** 2, 1e-9)) / n[2]
    rise = 1.75 / math.sqrt(1 + tan_a ** 2) * tan_a                    # height gained per module row
    z_lo = zmin + 0.5 * tan_a / math.sqrt(1 + tan_a ** 2) + 0.35
    rows = min(max_rows, int((zmax - 0.55 - z_lo) / max(rise, 1e-3)))
    if rows < 1:
        return False
    z_hi = z_lo + rows * rise
    _, _, tl0, iv0 = interval_at(P, n, d, z_lo)
    _, _, tl1, iv1 = interval_at(P, n, d, z_hi)
    if not iv0 or not iv1:
        return False
    a0, b0 = max(iv0, key=lambda v: v[1] - v[0])
    a1, b1 = max(iv1, key=lambda v: v[1] - v[0])
    s0, s1 = max(a0, a1) + 0.45, min(b0, b1) - 0.45
    cols = min(max_cols, int((s1 - s0) / 1.02))
    if cols * rows < 4:
        return False
    if cols < 2:
        return False
    sm = (s0 + s1) / 2 + rng.uniform(-0.2, 0.2) * max(0.0, (s1 - s0) - cols * 1.02)
    W = cols * 1.02
    corner = lambda s, t: S * s + T * t + n * (d + 0.12)                # noqa: E731
    ta, tb = tl0, tl0 + rows * 1.75
    q = [corner(sm - W / 2, ta), corner(sm + W / 2, ta), corner(sm + W / 2, tb), corner(sm - W / 2, tb)]
    B.face(q, mats["pv"], want=n, uv=[(0, 0), (cols, 0), (cols, rows), (0, rows)])
    for i in range(4):
        j = (i + 1) % 4
        B.face([q[i], q[j], q[j] - n * 0.06, q[i] - n * 0.06], mats["alu_dark"], want=(q[i] + q[j]) / 2 - sum(q) / 4)
    rep["pv_modules"] = rep.get("pv_modules", 0) + cols * rows
    return True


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
