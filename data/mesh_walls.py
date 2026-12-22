r"""
mesh_walls.py - what colour every wall really is, read from the whole facade on the NRW 3D mesh (2026-12-22).

    python data\mesh_walls.py InnerRing        -> areas\InnerRing\mesh_walls.json   (about 1-2 min; or with Blender:
    blender -b --factory-startup -P data\mesh_walls.py -- InnerRing)

mesh_colours.py takes ONE colour a house (the lightest side). This one looks at every wall of the OSM outline, every
25 cm, and asks: which colour covers most of it?
  1. light    the photos were taken in the morning: walls facing the sun are over-bright, the others dark and blue. Every
              sample is compared with what a WHITE wall looks like near it, facing the same way, in the same light
              (sun / shade) - so white in the shade is white, not grey-blue, and brick in the sun is brick, not pink
  2. groups   light (white, cream, beige ...), grey, dark, brick (red-brown), yellow, pink, blue, green; windows (dark, no
              colour) count little; leaves are left out
  3. vote     by area over the walls of the house (sun 1, shade 0.6, cast shadow 0.2); the colour is the median of the
              samples of the winning group
  apart: the ground floor ("low": 0.6-2.8 m), every facade direction ("sides"), the share of glass. plan() turns them into
  the colour each house gets (house.style_plan): a brick ground floor or side only where it is really there.
Needs areas\<area>\_mesh_cache (mesh_colours.py downloads it), census.json; numpy and Pillow or Blender.
Data: Geobasis NRW 3D-Mesh, Datenlizenz Deutschland - Zero - 2.0.
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
VERSION = 2
STEP = 0.25                                      # m between samples
DMAX, DMIN, DEND = 1.2, -1.6, 1.8                # a wall's triangles: metres in front of / behind the outline, past its end
WHITE = (0.93, 0.92, 0.89)                       # what "a white wall" is worth (sRGB)
GROUPS = ("light", "grey", "dark", "brick", "yellow", "pink", "blue", "green")


def log(*a):
    print(*a, flush=True)


def lin(c):
    c = np.asarray(c, np.float32)
    return np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)


def srgb(c):
    c = np.clip(np.asarray(c, np.float32), 0, None)
    return np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, c * 12.92)


def lab_of_lin(c):
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    x = np.asarray(c, np.float32) @ M.T / np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(x > 0.008856, np.cbrt(np.maximum(x, 1e-9)), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lum(c):
    return np.asarray(c) @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def jpeg(path):
    """a jpeg as uint8 (rows top-down): Pillow, else Blender"""
    try:
        from PIL import Image
        return np.asarray(Image.open(io.BytesIO(Path(path).read_bytes())).convert("RGB"))
    except ImportError:
        import bpy
        im = bpy.data.images.load(str(path), check_existing=False)
        w, h = im.size
        px = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(px)
        bpy.data.images.remove(im)
        return (px.reshape(h, w, 4)[::-1, :, :3] * 255 + 0.5).astype(np.uint8)


def ring_ccw(R, hole=False):
    P = np.asarray(R, float)[:, :2]
    if np.hypot(*(P[0] - P[-1])) > 1e-6:
        P = np.vstack([P, P[:1]])
    a = np.sum(P[:-1, 0] * P[1:, 1] - P[1:, 0] * P[:-1, 1])
    return P if (a > 0) != hole else P[::-1]


def edges_of(cen):
    """the walls of all buildings: E (n, 10): ax ay bx by nx ny z_ground eaves top azimuth; own (n,) building index"""
    E, own = [], []
    for k, f in enumerate(cen["buildings"]):
        zg = f.get("z_ground")
        if zg is None:
            continue
        for R, hole in [(f["outer"][0], False)] + [(r, True) for r in (f.get("inner") or [])]:
            P = ring_ccw(R, hole)
            for a, b in zip(P[:-1], P[1:]):
                L = float(np.hypot(*(b - a)))
                if L < 0.3:
                    continue
                u = (b - a) / L
                n = (u[1], -u[0])
                E.append([*a, *b, *n, zg, f.get("h_eaves") or 3.0, f.get("h_top") or 6.0,
                          float(np.degrees(np.arctan2(n[0], n[1])) % 360)])
                own.append(k)
    return np.array(E), np.array(own)


def samples(adir, E, log=log):
    """every wall sample of the mesh: (edge index, height over the ground, sRGB 0-255, m2 it stands for, upright)"""
    nodes = json.loads((adir / "_mesh_cache" / "index.json").read_text())["nodes"]
    lo = np.minimum(E[:, :2], E[:, 2:4]) - 2.0
    hi = np.maximum(E[:, :2], E[:, 2:4]) + 2.0
    out, t0, missing = [], time.time(), 0
    rng = np.random.default_rng(1)
    for q, n in enumerate(nodes):
        r = n["mesh"]["geometry"]["resource"]
        gp, tp = adir / "_mesh_cache" / f"{r}.geo", adir / "_mesh_cache" / f"{r}.jpg"
        if not gp.exists() or not tp.exists():
            missing += 1
            continue
        b = gp.read_bytes()
        tot = int(np.frombuffer(b, "<u4", 1)[0])
        nt = tot // 3
        T = np.frombuffer(b, "<f4", nt * 9, 8).reshape(-1, 3, 3).astype(np.float64) + np.array(n["obb"]["center"])
        UV = np.frombuffer(b, "<f4", nt * 6, 8 + tot * 12).reshape(-1, 3, 2)
        N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        A2 = np.linalg.norm(N, axis=1)
        up = np.nonzero((A2 > 1e-6) & (np.abs(N[:, 2]) < 0.5 * A2))[0]
        if not len(up):
            continue
        c = T[up].mean(1)
        nxy = N[up, :2] / np.maximum(np.linalg.norm(N[up, :2], axis=1), 1e-9)[:, None]
        el = np.nonzero((lo[:, 0] < c[:, 0].max()) & (hi[:, 0] > c[:, 0].min()) & (lo[:, 1] < c[:, 1].max()) &
                        (hi[:, 1] > c[:, 1].min()))[0]
        if not len(el):
            continue
        best = np.full(len(up), -1)
        for s in range(0, len(up), 20000):                             # the nearest wall that faces the same way
            cc, nn = c[s:s + 20000], nxy[s:s + 20000]
            e = E[el]
            d = e[:, 2:4] - e[:, :2]
            LL = (d ** 2).sum(1)
            rel = cc[:, None, :2] - e[None, :, :2]
            t = np.clip((rel * d[None]).sum(-1) / LL, 0, 1)
            dist = np.linalg.norm(rel - t[..., None] * d[None], axis=-1)
            sd = (rel * e[None, :, 4:6]).sum(-1)
            dot = nn @ e[:, 4:6].T
            dist[(dot < 0.6) | (sd > DMAX) | (sd < DMIN) | (dist > DEND)] = 1e9
            j = dist.argmin(1)
            ok = dist[np.arange(len(cc)), j] < 1e8
            best[s:s + 20000][ok] = el[j[ok]]
        m = best >= 0
        if not m.any():
            continue
        tri, ed, area = up[m], best[m], A2[up[m]] / 2
        k = np.maximum(1, np.ceil(area / STEP ** 2)).astype(int)
        idx = np.repeat(np.arange(len(tri)), k)
        r1, r2 = np.sqrt(rng.random(len(idx))), rng.random(len(idx))
        w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
        z = (T[tri[idx], :, 2] * w).sum(1)
        uv = (UV[tri[idx]] * w[..., None]).sum(1)
        img = jpeg(tp)
        th, tw = img.shape[:2]
        x = np.minimum(((uv[:, 0] % 1.0) * tw).astype(int), tw - 1)
        y = np.minimum(((uv[:, 1] % 1.0) * th).astype(int), th - 1)
        steep = np.abs(N[tri, 2]) < 0.22 * A2[tri]                     # upright: a wall, not a steep (mansard) roof
        out.append((ed[idx].astype(np.int32), (z - E[ed[idx], 6]).astype(np.float32),
                    img[y, x], (area[idx] / k[idx]).astype(np.float32), steep[idx]))
        if (q + 1) % 100 == 0:
            log(f"  {q + 1}/{len(nodes)} pieces ({time.time() - t0:.0f} s)")
    if missing:
        log(f"  {missing} of {len(nodes)} mesh pieces are not in _mesh_cache (python mesh_colours.py {adir.name})")
    return [np.concatenate(v) for v in zip(*out)]


def sun_azimuth(az, L, w):
    """where the sun stood: the direction whose walls are brightest (degrees), from the wall medians"""
    a = np.radians(az)
    q = w * (L > 0.8)
    return float(np.degrees(np.arctan2((q * np.sin(a)).sum(), (q * np.cos(a)).sum())) % 360)


def angle(a, b):
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def median_w(v, w):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return v[o[min(np.searchsorted(c, c[-1] / 2), len(o) - 1)]]


def group_of(n_lin, sun=False):
    """the group of colours that were brought to white light (linear RGB) -> index into GROUPS; sun: which of them were
    seen in the sun (brick is pale there)"""
    Lb = lab_of_lin(np.clip(n_lin, 0, 1.2))
    L, a, b = Lb[..., 0], Lb[..., 1], Lb[..., 2]
    C, h = np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360
    g = np.where(L >= 76, 0, np.where(L >= 50, 1, 2))
    g = np.where((a >= 7) & (h < 72) & (L < 84) & (L >= 20) & (C >= 9), 3, g)      # red-brown
    g = np.where(np.asarray(sun) & (a >= 4.5) & (h < 62) & (L < 82) & (L >= 30), 3, g)
    g = np.where((C >= 9) & (h >= 72) & (h < 100) & (L < 62) & (L >= 25), 3, g)    # yellow-brown, dark
    g = np.where((C >= 20) & (h >= 72) & (h < 105) & (L >= 62), 4, g)
    g = np.where((a >= 7) & (h < 72) & (L >= 84) & (C >= 9), 5, g)
    g = np.where((C >= 9) & (h >= 215) & (h < 300) & (L >= 40), 6, g)
    g = np.where((C >= 10) & (h >= 110) & (h < 200) & (L >= 45), 7, g)
    return g


def _light(E, S):
    """the samples without leaves, each in the sun / in shade / in a cast shadow (state 0 / 1 / 2), and what a white wall
    looks like at every wall in each of these (ref: walls x 3 x linear RGB)"""
    ed, z, rgb8, w, steep = S
    rgb = rgb8.astype(np.float32) / 255
    Lm = lum(rgb)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    ok = ~((g > r + 0.02) & (g > b + 0.01)) & (z > 0.6)                # no leaves, not the pavement
    ed, z, rgb, w, Lm, steep = ed[ok], z[ok], rgb[ok], w[ok], Lm[ok], steep[ok]
    r, b = rgb[:, 0], rgb[:, 2]
    az = E[:, 9]
    cx = (E[:, 0] + E[:, 2]) / 2
    cy = (E[:, 1] + E[:, 3]) / 2
    nE = len(E)
    # where was the sun?
    bright = np.bincount(ed, w * (Lm > 0.85), nE)
    sa = sun_azimuth(az, np.ones(nE), bright)
    side = angle(az, sa) < 82                                          # walls the sun can reach
    lit = side[ed] & (((b - r < 0.02) & (Lm > 0.42)) | (Lm > 0.74))
    # what white looks like: a wall's light part (80th percentile) in the sun / in shade -> among the walls near it that
    # face the same way (+-30 deg), those between the 55th and 85th percentile (white and cream are the usual colour)
    state = np.where(lit, 0, np.where(side[ed], 2, 1))                 # 0 sun, 1 shade, 2 cast shadow
    key = ed.astype(np.int64) * 3 + state
    o = np.lexsort((Lm, key))
    ks, ws = key[o], w[o]
    st = np.concatenate([[0], np.nonzero(np.diff(ks))[0] + 1, [len(ks)]])
    wk, wc, wa = [], [], []
    for i, j in zip(st[:-1], st[1:]):
        a_ = ws[i:j].sum()
        if a_ < 4.0:
            continue
        cw = np.cumsum(ws[i:j]) / a_
        p, q = np.searchsorted(cw, (0.65, 0.95))
        wk.append(ks[i])
        wc.append(np.median(rgb[o[i + p:i + max(q, p + 1)]], 0))
        wa.append(a_)
    wk, wc, wa = np.array(wk), np.array(wc), np.array(wa)
    we, wstate = wk // 3, wk % 3
    P = np.stack([cx[we], cy[we]], 1)
    wl = lum(wc)
    ref = np.zeros((nE, 3, 3), np.float32)
    need = np.unique(key)
    glob = {s: np.median(lin(wc[wstate == s][wl[wstate == s] >= np.quantile(wl[wstate == s], 0.6)]), 0)
            if (wstate == s).any() else lin(np.array(WHITE)) for s in (0, 1, 2)}
    sel = {s: np.nonzero(wstate == s)[0] for s in (0, 1, 2)}
    for k in need:
        e, s = int(k // 3), int(k % 3)
        c = sel[s]
        if s and len(c):
            c = c[angle(az[we[c]], az[e]) < 30]
        if len(c) < 12:
            ref[e, s] = glob[s]
            continue
        d = np.hypot(P[c, 0] - cx[e], P[c, 1] - cy[e])
        c = c[np.argsort(d)[:60]]
        q1, q2 = np.quantile(wl[c], (0.55, 0.85))
        m = (wl[c] >= q1) & (wl[c] <= q2)
        ref[e, s] = np.median(lin(wc[c[m]]), 0)
    return ed, z, rgb, w, Lm, steep, state, ref, sa, side, wk, wc


def white_refs(E, S):
    """(what white looks like on every wall in the sun / shade / cast shadow, the sun's direction) - for mesh_facades.py"""
    q = _light(E, S)
    return q[7], q[8]


def measure(cen, E, own, S, log=log):
    ed, z, rgb, w, Lm, steep, state, ref, sa, side, wk, wc = _light(E, S)
    az = E[:, 9]
    nE = len(E)
    n = lin(rgb) / np.maximum(ref[ed, state], 1e-3) * lin(np.array(WHITE))
    G = group_of(n, state == 0)
    q_ = (state > 0) & np.isin(G, (6, 7))                              # pale blue / green in the shade: the sky's light
    lb_ = lab_of_lin(np.clip(n[q_], 0, 1.2))
    G[np.nonzero(q_)[0][np.hypot(lb_[:, 1], lb_[:, 2]) < 26]] = 0
    # brick shows in any light (its hue); light - grey - dark only in the sun (shade is not equally deep everywhere)
    red = G == 3
    pink = G == 5
    lum_e = np.zeros((nE, 3), np.float32)                              # a wall's light level (for the share of glass)
    for k_, c_ in zip(wk, wc):
        lum_e[k_ // 3, k_ % 3] = lum(c_)
    near_ = np.where(side[ed], lum_e[ed, 0], lum_e[ed, 1])
    dark = Lm < np.where(side[ed], 0.60, 0.66) * near_
    eaves, top = E[ed, 7], E[ed, 8]
    band = np.where(z < 2.8, 0, np.where(z < np.maximum(eaves - 0.3, 2.8), 1, np.where(z > eaves + 0.3, 2, -1)))
    band = np.where((z > top + 0.8) | ((band == 2) & ~steep), -1, band)
    B = own[ed]
    side45 = np.round(az[ed] / 45).astype(int) % 8
    wv = np.array([1.0, 0.8, 0.35], np.float32)[state] * w
    res = {}

    def med(mm, boost=None):
        return [round(float(x), 3) for x in np.clip(srgb(np.array([median_w(n[mm, i], wv[mm]) for i in range(3)])), 0, 1)]

    def pick(m):
        """what the samples m show -> record: m2 seen, brick (share of brick among what is no window), sun (m2 in the sun)
        and the colours: rgb_brick, rgb_sun (group: light / grey / dark / yellow / pink ... in the sun), rgb_shade"""
        a_ = float(w[m].sum())
        if a_ < 3.0:
            return None
        solid = m[~((G[m] == 2) & (state[m] > 0))]                     # (a window, a dark hole: no colour)
        if w[solid].sum() < 2.0:
            return {"m2": round(a_, 1), "brick": 0.0, "sun": 0.0, "group": None, "solid": round(float(w[solid].sum()), 1)}
        nosun = solid[state[solid] > 0]
        q = float((wv[nosun] * red[nosun]).sum() / max(wv[nosun].sum(), 1e-6)) if len(nosun) else 0.0
        isb = red[solid] | (pink[solid] & (q > 0.45))                  # (brick in full sun is over-bright: pink)
        br = float((wv[solid] * isb).sum() / wv[solid].sum())
        rec = {"m2": round(a_, 1), "solid": round(float(w[solid].sum()), 1), "brick": round(br, 2)}
        mb = solid[isb]
        if br > 0.08 and w[mb].sum() > 2:
            rec["rgb_brick"] = med(mb)
        ms = solid[(state[solid] == 0) & ~isb]
        rec["sun"] = round(float(w[ms].sum()), 1)
        rec["group"] = None
        al = solid[state[solid] == 0]                                  # all of it that is in the sun, brick too
        if w[al].sum() >= 3.0:
            rec["lit"] = round(float(w[al].sum()), 1)
            rec["white"] = round(float((w[al] * (G[al] == 0)).sum() / w[al].sum()), 2)
        if rec["sun"] >= 3.0:
            v = np.bincount(G[ms], w[ms], len(GROUPS))
            light = v[0] + v[4] + v[5]
            best = int(np.argmax([light if i == 0 else (0 if i in (4, 5) else v[i]) for i in range(len(GROUPS))]))
            k = [0, 4, 5] if best == 0 else [best]
            if best == 0 and max(v[4], v[5]) > 0.55 * light:
                best = 4 if v[4] > v[5] else 5
                k = [best]
            rec["group"], rec["share"] = GROUPS[best], round(float(v[k].sum() / v.sum()), 2)
            rec["rgb_sun"] = med(ms[np.isin(G[ms], k)])
        md = solid[(state[solid] > 0) & ~isb]
        if w[md].sum() >= 3.0:                                         # the lighter half: the wall, not what is in front
            Lq = lum(n[md])
            rec["rgb_shade"] = med(md[Lq >= np.median(Lq)])
        return rec

    o = np.argsort(B, kind="stable")
    st = np.concatenate([[0], np.nonzero(np.diff(B[o]))[0] + 1, [len(o)]])
    for i, j in zip(st[:-1], st[1:]):
        m = o[i:j]
        f = cen["buildings"][int(B[m[0]])]
        rec = {}
        body = m[(band[m] == 1) | (band[m] == 2)]                      # (over the eaves too: gables; LoD2 eaves can be low)
        if w[body].sum() < 8.0:                                        # low houses: the ground floor too
            body = m[band[m] >= 0]
        got = pick(body)
        if got is None:
            continue
        rec["wall"] = got
        g_ = pick(m[band[m] == 0])
        if g_:
            rec["low"] = g_
        g_ = pick(m[band[m] == 2])                                     # the gable: clad in slate, wood, brick?
        if g_ and g_["m2"] >= 8:
            rec["top"] = g_
        sides, glass = {}, []
        for s_ in np.unique(side45[body]):
            ms = body[side45[body] == s_]
            g_ = pick(ms)
            if g_ and g_["m2"] >= 8:
                g_["glass"] = round(float((w[ms] * dark[ms]).sum() / w[ms].sum()), 2)
                if g_["m2"] >= 40:                                     # how dark the darkest rows are: a window band runs
                    zb_ = (z[ms] / 0.3).astype(int)                    # through, single windows leave wall between them
                    rw, rd = np.bincount(zb_, w[ms]), np.bincount(zb_, w[ms] * dark[ms])
                    k = rw > 0.35 * np.median(rw[rw > 0])
                    g_["rows"] = round(float(np.quantile(rd[k] / rw[k], 0.85)), 2)
                    glass.append((g_["glass"], g_["rows"], g_["m2"]))
                sides[str(int(s_) * 45)] = g_
        rec["sides"] = sides
        if glass:
            q_ = np.array(glass)
            rec["glass"], rec["rows"] = (round(float(median_w(q_[:, i], q_[:, 2])), 2) for i in (0, 1))
        res[f["osm"]] = rec
    return res, sa


# ----------------------------------------------------------------------------- roofs: grey / warm / green per 0.5 m cell

ROOF_CELL = 0.5
ROOF_KIND = {1: "grey", 2: "warm", 3: "green"}
# the light in the photos (2026-12-22, second version), fitted on 1,279 pitched roofs whose slopes face different ways (the
# same tiles must come out alike): the sun's height, the sky's light against it (r, g, b), the photos' contrast, and what
# brings the mesh to neutral white (the aerial photo of the same roofs)
SUN_ELEV, SKY = 34.3, (0.38, 0.504, 0.86)
CONTRAST, NEUTRAL = 1.355, (1.0, 1.17, 1.66)


def roofs(adir, cen, sun_deg, log=log, elev=38.0):
    """what is on top, seen from above, per 0.5 m cell: npz with x0, y0, cell, kind (uint8: 0 nothing / leaves / not
    clear, 1 grey, 2 red - brown, 3 copper green), light (uint8, 0-255 in white light), rgb (uint8 sRGB: the colour in
    white light, 0 0 0 off the buildings) and up (how level the surface is there: 255 flat, 128 60 deg)"""
    nodes = json.loads((adir / "_mesh_cache" / "index.json").read_text())["nodes"]
    P = np.array([p[:2] for f in cen["buildings"] for p in f["outer"][0]], float)
    x0, y0 = np.floor(P.min(0)) - 5
    nx, ny = (np.ceil((P.max(0) + 5 - (x0, y0)) / ROOF_CELL)).astype(int)
    top = np.full(nx * ny, -1e9, np.float32)
    kind, light = np.zeros(nx * ny, np.uint8), np.zeros(nx * ny, np.uint8)
    white, slope = np.zeros((nx * ny, 3), np.uint8), np.zeros(nx * ny, np.uint8)
    a, e, e2 = np.radians(sun_deg), np.radians(elev), np.radians(SUN_ELEV)
    s = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
    s2 = np.array([np.sin(a) * np.cos(e2), np.cos(a) * np.cos(e2), np.sin(e2)])
    sky, neutral = np.array(SKY, np.float32), np.array(NEUTRAL, np.float32)
    rng = np.random.default_rng(2)
    for n in nodes:
        r = n["mesh"]["geometry"]["resource"]
        gp, tp = adir / "_mesh_cache" / f"{r}.geo", adir / "_mesh_cache" / f"{r}.jpg"
        if not gp.exists() or not tp.exists():
            continue
        b = gp.read_bytes()
        tot = int(np.frombuffer(b, "<u4", 1)[0])
        nt = tot // 3
        T = np.frombuffer(b, "<f4", nt * 9, 8).reshape(-1, 3, 3).astype(np.float64) + np.array(n["obb"]["center"])
        UV = np.frombuffer(b, "<f4", nt * 6, 8 + tot * 12).reshape(-1, 3, 2)
        N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        A2 = np.linalg.norm(N, axis=1)
        t = np.nonzero((A2 > 1e-6) & (N[:, 2] > 0.12 * A2))[0]          # (steep spires too)
        if not len(t):
            continue
        k = np.maximum(1, np.ceil(N[t, 2] / 2 / (ROOF_CELL * 0.5) ** 2)).astype(int)
        idx = np.repeat(t, k)
        r1, r2 = np.sqrt(rng.random(len(idx))), rng.random(len(idx))
        w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
        p = (T[idx] * w[..., None]).sum(1)
        uv = (UV[idx] * w[..., None]).sum(1)
        img = jpeg(tp)
        th, tw = img.shape[:2]
        c = img[np.minimum(((uv[:, 1] % 1.0) * th).astype(int), th - 1),
                np.minimum(((uv[:, 0] % 1.0) * tw).astype(int), tw - 1)].astype(np.float32) / 255
        nn = N[idx] / A2[idx][:, None]
        ins = np.clip(nn @ s, 0, 1)[:, None].astype(np.float32)
        L_ = lum(c)
        cast = L_ < 0.30 + 0.25 * ins[:, 0]                            # darker than a sunny roof can be: shadow, or dark
        ins = np.where(cast[:, None], ins * 0.15, ins)
        ref = ins * np.array([1.0, 0.95, 0.86], np.float32) + np.array([0.20, 0.235, 0.29], np.float32)
        lb = lab_of_lin(np.clip(lin(c) / ref, 0, 1.2))
        C, h = np.hypot(lb[:, 1], lb[:, 2]), np.degrees(np.arctan2(lb[:, 2], lb[:, 1])) % 360
        q = np.where((C >= 8) & ((h < 68) | (h > 340)), 2, np.where((C >= 7) & (h > 150) & (h < 235), 3,
                                                                np.where((C < 7) | ((h >= 235) & (C < 14)), 1, 0)))
        # its colour in white light: full sun - or, where that comes out dark and blue, a cast shadow (sky light only)
        amb = sky * (0.5 + 0.5 * nn[:, 2:3]).astype(np.float32)
        sun_ = np.clip(nn @ s2, 0, 1)[:, None].astype(np.float32)
        cl = lin(c) * neutral
        wl = cl / (sun_ + amb) ** CONTRAST
        lw = lab_of_lin(np.clip(wl, 0, 1.2))
        sh = (lw[:, 0] < 46) & (lw[:, 2] < -7) & (sun_[:, 0] > 0.15)
        wl[sh] = (cl / (0.12 * sun_ + amb) ** CONTRAST)[sh]
        wc = np.clip(srgb(wl) * 255 + 0.5, 1, 255).astype(np.uint8)
        ix, iy = ((p[:, 0] - x0) / ROOF_CELL).astype(int), ((p[:, 1] - y0) / ROOF_CELL).astype(int)
        ok = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
        cell = (iy * nx + ix)[ok]
        z, q, L_, wc, up_ = p[ok, 2], q[ok], lb[ok, 0], wc[ok], (nn[ok, 2] * 255).astype(np.uint8)
        o = np.argsort(z)                                              # the highest sample of a cell wins
        cell, z, q, L_, wc, up_ = cell[o], z[o], q[o], L_[o], wc[o], up_[o]
        m = z > top[cell]
        top[cell[m]], kind[cell[m]], light[cell[m]] = z[m], q[m], np.clip(L_[m] * 2.55, 0, 255)
        white[cell[m]], slope[cell[m]] = wc[m], up_[m]
    on = np.zeros((ny, nx), bool)                                      # (only the buildings: a small file)
    for f in cen["buildings"]:
        R = np.asarray(f["outer"][0], float)[:, :2]
        i0, j0 = ((R.min(0) - (x0, y0)) / ROOF_CELL).astype(int) - 2
        i1, j1 = ((R.max(0) - (x0, y0)) / ROOF_CELL).astype(int) + 3
        yy, xx = np.mgrid[max(j0, 0):min(j1, ny), max(i0, 0):min(i1, nx)]
        ins_, d_ = in_ring(x0 + (xx.ravel() + 0.5) * ROOF_CELL, y0 + (yy.ravel() + 0.5) * ROOF_CELL, R)
        on[yy.ravel()[ins_ | (d_ < 1.0)], xx.ravel()[ins_ | (d_ < 1.0)]] = True
    white = white.reshape(ny, nx, 3)
    slope = slope.reshape(ny, nx)
    white[~on], slope[~on] = 0, 0
    np.savez_compressed(adir / "mesh_roofs.npz", x0=x0, y0=y0, cell=ROOF_CELL, kind=kind.reshape(ny, nx),
                        light=light.reshape(ny, nx), rgb=white, up=slope)


def in_ring(X, Y, R):
    """points in a ring? and their distance to it"""
    R = np.asarray(R, float)[:, :2]
    if np.hypot(*(R[0] - R[-1])) > 1e-6:
        R = np.vstack([R, R[:1]])
    ins, d = np.zeros(X.size, bool), np.full(X.size, 1e9)
    for (ax, ay), (bx, by) in zip(R[:-1], R[1:]):
        cr = (ay > Y) != (by > Y)
        ins ^= cr & (X < (bx - ax) * (Y - ay) / (by - ay if by != ay else 1e-12) + ax)
        LL = (bx - ax) ** 2 + (by - ay) ** 2
        t = np.clip(((X - ax) * (bx - ax) + (Y - ay) * (by - ay)) / max(LL, 1e-9), 0, 1)
        d = np.minimum(d, np.hypot(X - ax - t * (bx - ax), Y - ay - t * (by - ay)))
    return ins, d


class Roofs:
    """mesh_roofs.npz: what colour kind a roof part has, and its real colour (white light)"""

    def __init__(self, path):
        d = np.load(path)
        self.x0, self.y0, self.c = float(d["x0"]), float(d["y0"]), float(d["cell"])
        self.kind, self.light = d["kind"], d["light"]
        self.rgb = d["rgb"] if "rgb" in d.files else None              # (a file of the first version has none)
        self.up = d["up"] if "up" in d.files else None

    def _cells(self, ring):
        R = np.asarray(ring, float)[:, :2]
        lo, hi = R.min(0), R.max(0)
        i0, j0 = max(0, int((lo[0] - self.x0) / self.c)), max(0, int((lo[1] - self.y0) / self.c))
        i1, j1 = int((hi[0] - self.x0) / self.c) + 1, int((hi[1] - self.y0) / self.c) + 1
        sh = self.kind[j0:j1, i0:i1].shape
        if 0 in sh:
            return None
        yy, xx = np.mgrid[j0:j0 + sh[0], i0:i0 + sh[1]]
        X, Y = self.x0 + (xx.ravel() + 0.5) * self.c, self.y0 + (yy.ravel() + 0.5) * self.c
        return (slice(j0, j0 + sh[0]), slice(i0, i0 + sh[1])), X, Y, R

    def _level(self, sl, m, flat):
        """of the cells m those that are roof - not a wall the mesh drapes down the roof's edge (flat: only level ones)"""
        if self.up is None:
            return m
        q = m & (self.up[sl].ravel() > (217 if flat else 97))          # (32 deg / 68 deg)
        return q if q.sum() >= max(24, 0.15 * m.sum()) else m

    def of(self, ring, inset=0.6, flat=False):
        """{"kind", "share" (of its clear cells), "m2", "L", "green" (share), "rgb" (sRGB 0-1, its median colour in white
        light, or None)} of the roof inside a ring (UTM), or None"""
        q = self._cells(ring)
        if q is None:
            return None
        sl, X, Y, R = q
        ins, d = in_ring(X, Y, R)
        m = ins & (d > inset)
        if m.sum() < 24:
            m = ins & (d > 0.25)
        k, L = self.kind[sl].ravel()[m], self.light[sl].ravel()[m]
        n = np.bincount(k, minlength=4)
        rgb = self.median(sl, self._level(sl, m, flat))
        if n[1:4].sum() < 24 or n[1:4].sum() < 0.35 * n.sum():
            return None if rgb is None or m.sum() < 24 else \
                {"green": 0.0, "kind": None, "share": 0.0, "m2": float(m.sum() * self.c ** 2), "L": 50.0, "rgb": rgb}
        b = int(n[1:4].argmax()) + 1
        return {"green": float(n[3] / n[1:4].sum()), "kind": ROOF_KIND[b], "share": float(n[b] / n[1:4].sum()),
                "m2": float(n[b] * self.c ** 2), "L": float(np.median(L[k == b]) / 2.55), "rgb": rgb}

    def median(self, sl, m):
        """the middle colour of the cells m: without the darkest and the brightest fifth (shadows, roof windows)"""
        if self.rgb is None:
            return None
        c = self.rgb[sl].reshape(-1, 3)[m].astype(np.float32) / 255
        c = c[c.max(1) > 0.02]
        if len(c) < 12:
            return None
        b_ = lab_of_lin(lin(c))[:, 2]                                  # solar modules are blue: not the roof's colour
        blue = (b_ < -7.0) & (b_ < np.quantile(b_, 0.85) - 7.0)
        if 0.04 < blue.mean() < 0.80:
            c = c[~blue]
        L = lum(c)
        lo, hi = np.quantile(L, (0.2, 0.85))
        c = c[(L >= lo) & (L <= hi)]
        return tuple(float(v) for v in np.median(c, 0))

    def solar(self, ring):
        """m2 of a pitched roof that look like solar modules: a patch clearly bluer than the roof around it"""
        q = self._cells(ring) if self.rgb is not None else None
        if q is None:
            return 0.0
        sl, X, Y, R = q
        ins, d = in_ring(X, Y, R)
        c = self.rgb[sl].reshape(-1, 3).astype(np.float32) / 255
        m = ins & (d > 0.4) & (c.max(1) > 0.02)
        if m.sum() < 60:
            return 0.0
        lb = lab_of_lin(lin(c))
        ref = float(np.quantile(lb[m, 2], 0.75))
        s = (m & (lb[:, 0] < 70) & (lb[:, 2] < min(-4.5, ref - 7.0)) & (lb[:, 1] < 13)).reshape(self.kind[sl].shape)
        P = np.pad(s.astype(int), 1)                                   # (single cells do not count: 6 of 9 around)
        near = sum(P[1 + j:P.shape[0] - 1 + j, 1 + i:P.shape[1] - 1 + i] for j in (-1, 0, 1) for i in (-1, 0, 1))
        return float((s & (near >= 6)).sum()) * self.c ** 2

    def things(self, ring):
        """{"pv": share of a flat roof that is dark blue (solar modules), "bright": much lighter than the rest (skylights,
        plant)} or None"""
        q = self._cells(ring) if self.rgb is not None else None
        if q is None:
            return None
        sl, X, Y, R = q
        ins, d = in_ring(X, Y, R)
        c = self.rgb[sl].reshape(-1, 3).astype(np.float32) / 255
        m = self._level(sl, ins & (d > 1.0) & (c.max(1) > 0.02), True)
        if m.sum() < 200:
            return None
        lb = lab_of_lin(lin(c[m]))
        return {"pv": float(((lb[:, 0] < 50) & (lb[:, 2] < -7) & (lb[:, 1] > -3)).mean()),
                "bright": float((lb[:, 0] > np.median(lb[:, 0]) + 18).mean())}

    def patches(self, ring, size=4.0):
        """a flat roof's own pattern: f(x, y in UTM) -> sRGB, the middle colour of squares of size m (blended between
        them), shadows and small things left out - or None"""
        q = self._cells(ring) if self.rgb is not None else None
        if q is None:
            return None
        sl, X, Y, R = q
        ins, d = in_ring(X, Y, R)
        c = self.rgb[sl].reshape(-1, 3).astype(np.float32) / 255
        m = self._level(sl, ins & (d > 0.7) & (c.max(1) > 0.02), True)
        if m.sum() < 40:
            return None
        lb = lab_of_lin(lin(c))
        Lm = float(np.median(lb[m, 0]))
        m &= ~((lb[:, 0] < Lm - 16) & (lb[:, 2] < np.median(lb[m, 2]) - 2))   # (a shadow: darker and bluer)
        gx, gy = ((X - X.min()) / size).astype(int), ((Y - Y.min()) / size).astype(int)
        nx, ny = int(gx.max()) + 1, int(gy.max()) + 1
        G = np.full((ny, nx, 3), np.nan)
        key = (gy * nx + gx)[m]
        o = np.argsort(key, kind="stable")
        kk, cc = key[o], lb[m][o]
        st = np.concatenate([[0], np.nonzero(np.diff(kk))[0] + 1, [len(kk)]])
        for i, j in zip(st[:-1], st[1:]):
            if j - i >= 8:
                G[kk[i] // nx, kk[i] % nx] = np.median(cc[i:j], 0)
        for _ in range(max(nx, ny)):                                   # empty squares: from their neighbours
            bad = np.isnan(G[..., 0])
            if not bad.any() or bad.all():
                break
            Q = np.pad(G, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
            nb = np.stack([Q[:-2, 1:-1], Q[2:, 1:-1], Q[1:-1, :-2], Q[1:-1, 2:]])
            ok = ~np.isnan(nb[..., 0])
            v = np.where(ok[..., None], nb, 0).sum(0) / np.maximum(ok.sum(0), 1)[..., None]
            G = np.where((bad & ok.any(0))[..., None], v, G)
        if np.isnan(G).any():
            return None
        X0, Y0 = X.min(), Y.min()

        def f(x, y):
            u, v = min(max((x - X0) / size - 0.5, 0.0), nx - 1.0), min(max((y - Y0) / size - 0.5, 0.0), ny - 1.0)
            i, j = min(int(u), max(nx - 2, 0)), min(int(v), max(ny - 2, 0))
            i2, j2 = min(i + 1, nx - 1), min(j + 1, ny - 1)
            a_, b_ = u - i, v - j
            q_ = (G[j, i] * (1 - a_) + G[j, i2] * a_) * (1 - b_) + (G[j2, i] * (1 - a_) + G[j2, i2] * a_) * b_
            return q_                                                  # (Lab: house.py turns it into the built colour)
        return f


# ----------------------------------------------------------------------------- the colour each house gets (house.style_plan)

BRICK_USUAL = (0.60, 0.43, 0.37)                 # (the middle of the bricks measured)
BLEACH = 1.9                                    # how much colour the sun takes from a light wall in the photos
NEED = {"brick": 0.20, "plaster": 0.62, None: 0.48}                    # share of brick a wall needs to be brick, by OSM's
#                                                                        building:material


def lab(c):
    return lab_of_lin(lin(np.asarray(c, np.float32)))


def _rgb(L, a, b):
    """Lab -> sRGB 0-1 (inside the gamut), rounded to 1/255"""
    fy = (L + 16) / 116
    f = np.array([fy + a / 500, fy, fy - b / 200])
    x = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883])
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    return tuple(round(float(v), 3) for v in np.clip(srgb(np.clip(M @ x, 0, 1)), 0.02, 0.97))


def far(c, d):
    return float(np.linalg.norm(lab(c) - lab(d)))


def tidy(ab):
    """a light wall's hue (a, b over white) without what trees, the sky and noise put into it: nearly white is white, a
    breath of green, blue or violet too; cream, yellow, apricot stay, clearly green / blue / pink ones as well"""
    a, b = (float(v) for v in ab)
    C = float(np.hypot(a, b))
    if C < 2.0:
        return np.array([a, b]) * 0.45
    if b < 0:                                                          # (really blue walls: strong())
        b = max(0.35 * b, -2.5)
    if C < 11.0:
        if a < 0:
            a *= 0.3
        if a > 0 and b < 0.9 * a:                                      # (pinkish: half of it, warmer)
            a *= 0.5
            b = max(b, 0.9 * a)
    return np.array([a, b])


def render_of(r):
    """(second version: no palette any more - a colour of its own for every house) the render as it is seen: the hue from
    the walls in the sun (they are over-bright there: the photo keeps about half of the colour, BLEACH gives it back) and,
    less, from those in the shade; the lightness from the sun"""
    W = lab(WHITE)
    sun = float(r["sun"]) if r.get("rgb_sun") else 0.0
    sha = max(0.0, r["solid"] - r["sun"]) if r.get("rgb_shade") else 0.0
    ab, w_, L = np.zeros(2), 0.0, None
    if sun >= 5.0:
        q = lab(r["rgb_sun"])
        ab += min(sun, 80.0) * ((q[1:] - W[1:]) * BLEACH)
        w_ += min(sun, 80.0)
        L = 92.6 - 1.5 * max(0.0, 91.5 - float(q[0]))
    if sha >= 5.0:
        q = lab(r["rgb_shade"])
        d = (q[1:] - W[1:]) * 1.15
        if (d[1] < 0 or d[0] < -2) and np.hypot(*d) < 22:               # bluish / greenish in the shade: the sky, trees
            d = d * 0.15
        k = 0.3 * min(sha, 80.0)
        ab += k * d
        w_ += k
        if L is None or sun < 10.0:
            Ls = 92.0 - 0.45 * max(0.0, 90.0 - float(q[0]))
            L = Ls if L is None else (L + Ls) / 2
    ab = ab / max(w_, 1e-6)
    ab = tidy(ab)
    ab = ab * min(1.0, 24.0 / max(float(np.hypot(*ab)), 1e-6))
    return _rgb(min(L, 93.5), float(ab[0]) - 0.6, float(ab[1]) + 2.6)


def grey_of(r):
    """a grey / dark wall seen in the sun"""
    L, a, b = (float(v) for v in lab(r["rgb_sun"]))
    return _rgb(max(18.0, L - 5.0), a * 0.8, (b - 2.0) * 0.8)


def brick_of(rgb):
    """brick as it is seen: a little darker and stronger than in the photos (haze, blue sky light)"""
    L, a, b = (float(v) for v in lab(rgb))
    L = min(max(L - 9.0, 34.0), 72.0)
    k = 1.35 if np.hypot(a, b) < 16 else 1.2
    a, b = a * k, b * k + 2.0
    return _rgb(L, a, max(b, 0.85 * a))                                # (not violet: the sky's light on it)


def strong(rgb):
    """a strongly coloured wall (blue, green, yellow cladding ...): its own colour, a little duller; else None"""
    L, a, b = (float(v) for v in lab(rgb))
    if np.hypot(a, b) < 26 or L < 25:
        return None
    return tuple(round(float(v) * 0.94 * 32) / 32 for v in rgb)


def decide(r, mat=None):
    """one wall record -> (kind "brick" | "render" | None, colour, how sure 0-1, what)"""
    if r is None or r.get("solid", 0) < 5.0:
        return None, None, 0.0, "not seen"
    need = NEED.get(mat, NEED[None])
    white = r.get("white") if r.get("lit", 0) >= 8.0 else None         # share of what is in the sun that is clearly white
    if mat == "brick":                                                 # OSM knows: masonry - shown, or white over it?
        need = 0.10 if white is None or white < 0.41 else (0.35 if white > 0.60 else need)
    elif mat is None and white is not None:
        need = 0.30 if white < 0.36 else (0.75 if white > 0.60 else need)
    if r["brick"] >= need and r.get("rgb_brick"):
        return "brick", brick_of(r["rgb_brick"]), min(1.0, 0.6 + (r["brick"] - need)), "brick"
    g_, share, sun = r.get("group"), r.get("share", 0), r["sun"] if r.get("rgb_sun") else 0.0
    shade_ = (r["solid"] - r["sun"]) if r.get("rgb_shade") else 0.0
    if sun >= 5.0 and g_ in ("grey", "dark") and share >= 0.6 and sun >= 10.0:
        return "render", grey_of(r), 0.7, "grey"
    if sun >= 5.0 and g_ not in ("grey", "dark") and not (sun < 0.12 * shade_ and shade_ > 80):
        return "render", strong(r["rgb_sun"]) or render_of(r), 0.95, "light"
    if shade_ >= 5.0 and mat == "brick" and (white is None or white < 0.41):
        return "brick", BRICK_USUAL, 0.5, "brick"                      # OSM says brick, nothing white was seen
    if shade_ >= 5.0:                                                  # (how light it is cannot be told in shade)
        return "render", strong(r["rgb_shade"]) or render_of(r), 0.6 if shade_ > 80 else 0.45, "shade"
    if sun >= 5.0:
        return "render", render_of(r), 0.4, "light"
    return None, None, 0.0, "not seen"


def plan(data, buildings, pick):
    """osm -> {"kind", "wall", "sure", "how", "base" (clinker ground floor) or None, "low_seen", "sides" {45 deg direction:
    (kind, colour)} where a side is another material, "glass" (share of the facade)}
    pick(osm, n) -> a stable number 0..n-1. Walls nobody saw take the colour of a measured house near them."""
    H = data.get("houses", {})
    out, seen = {}, []
    for f in buildings:
        o = f["osm"]
        r = H.get(o) or {}
        tg = f.get("tags") if isinstance(f.get("tags"), dict) else {}
        mat = tg.get("building:material")
        mat = "plaster" if mat in ("plaster", "timber_framing", "stone", "sandstone", "concrete") else mat
        kind, wall, sure, how = decide(r.get("wall"), mat)
        if kind == "render" and how in ("shade", "light") and sure < 0.9:   # one side well seen in the sun is worth more
            sun_ = [(q["sun"], decide(q, mat)) for q in (r.get("sides") or {}).values() if q.get("sun", 0) >= 20]
            sun_ = [q for q in sun_ if q[1][0] == "render" and q[1][3] == "light" and q[1][2] > 0.9]
            if sun_:
                kind, wall, sure, how = max(sun_, key=lambda q: q[0])[1]
        rec = {"kind": kind, "wall": wall, "sure": sure, "how": how, "base": None, "gable": None, "low_seen": False, "sides": {},
               "glass": r.get("glass"), "rows": r.get("rows")}
        lo = r.get("low")
        if kind == "render" and lo and lo.get("solid", 0) >= 8:
            rec["low_seen"] = True
            if lo["brick"] >= 0.6 and lo.get("rgb_brick") and lo["solid"] >= 12:
                rec["base"] = ("brick", brick_of(lo["rgb_brick"]))
            elif lo.get("sun", 0) >= 12 and lo.get("share", 0) >= 0.65 and lo["brick"] < 0.25 and sure > 0.9:
                q_ = decide(lo, None)                                  # a ground floor of another colour
                if q_[0] == "render" and q_[3] in ("grey", "light") and 14 < far(q_[1], wall):
                    rec["base"] = ("plaster_smooth", q_[1])
        up = r.get("top")
        if kind == "render" and sure > 0.9 and up and up["solid"] >= 10 and up.get("lit", 0) >= 8:
            q_ = decide(up, None)
            if q_[0] == "brick" and up["brick"] >= 0.55:
                rec["gable"] = ("brick", q_[1])
            elif q_[3] == "grey" and up.get("share", 0) >= 0.7 and far(q_[1], wall) > 22:
                L_, a_, b_ = lab(q_[1])
                rec["gable"] = ("siding" if b_ > 7 else ("slate" if L_ < 50 else "plaster_smooth"), q_[1])
        sd = {d: decide(q, mat) for d, q in (r.get("sides") or {}).items() if q.get("solid", 0) >= 14}
        if kind:                                                       # a side of brick on a rendered house (or the other
            R_ = r.get("sides") or {}                                  # way round), a side with strong coloured cladding
            for d, q in sd.items():
                w_ = R_[d].get("white") or 0.0
                if (q[0] == "brick" and kind == "render" and R_[d]["brick"] >= 0.48) or \
                        (q[0] == "render" and kind == "brick" and q[2] > 0.9 and w_ >= 0.6 and R_[d]["brick"] < 0.35) or \
                        (q[0] == kind == "render" and R_[d].get("sun", 0) >= 20 and R_[d].get("share", 0) >= 0.7 and
                         far(q[1], wall) > 15) or (q[0] == kind == "render" and strong(R_[d].get("rgb_sun") or
                                                                                      R_[d].get("rgb_shade") or wall)):
                    rec["sides"][d] = (q[0], q[1])
        out[o] = rec
        if kind == "render" and how == "light" and sure > 0.9:
            seen.append((f["cx"], f["cy"], wall))
    if seen:
        P = np.array([(x, y) for x, y, _ in seen])
        for f in buildings:
            rec = out[f["osm"]]
            if rec["kind"] is None:
                near = np.argsort(np.hypot(P[:, 0] - f["cx"], P[:, 1] - f["cy"]))[:10]
                rec["guess"] = seen[int(near[pick(f["osm"], len(near))])][2]
    return out


def main(argv):
    area = argv[0]
    adir = HERE / "areas" / area
    cen = json.loads((adir / "census.json").read_text(encoding="utf-8"))
    if not (adir / "_mesh_cache" / "index.json").exists():
        sys.exit(f"no mesh pieces for {area} - first: python mesh_colours.py {area}")
    t0 = time.time()
    E, own = edges_of(cen)
    log(f"{area}: {len(cen['buildings'])} buildings, {len(E)} walls; reading the 3D mesh ...")
    S = samples(adir, E)
    res, sa = measure(cen, E, own, S)
    n = {}
    for r in res.values():
        k = "brick" if r["wall"]["brick"] >= 0.5 else (r["wall"]["group"] or "only in shade")
        n[k] = n.get(k, 0) + 1
    (adir / "mesh_walls.json").write_text(json.dumps(
        {"area": area, "version": VERSION, "made": time.strftime("%Y-%m-%d %H:%M"), "sun_deg": round(sa),
         "source": "Geobasis NRW 3D-Mesh, Datenlizenz Deutschland - Zero - 2.0",
         "note": "wall colours in white light (sRGB), by facade area", "houses": res}, separators=(",", ":")), encoding="utf-8")
    log(f"walls measured: {len(res)} houses, {S[3].sum():,.0f} m2; sun from {sa:.0f} deg; " +
        ", ".join(f"{k} {v}" for k, v in sorted(n.items(), key=lambda t: -t[1])) + f"; {time.time() - t0:.0f} s")
    roofs(adir, cen, sa)
    log(f"roofs measured: mesh_roofs.npz (grey / red-brown / copper green, {ROOF_CELL} m cells); {time.time() - t0:.0f} s")


if __name__ == "__main__":
    a_ = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if not a_:
        sys.exit(__doc__)
    main(a_)
