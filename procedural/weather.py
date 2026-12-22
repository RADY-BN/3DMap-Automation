r"""
weather.py - houses that have stood in the rain for years: dirt splashed up from the ground, dark streaks running
down from window sills, balconies and parapets, uneven patches, colour washed out by the sun (more on the south and
west), green algae on north walls, moss and lichen on north roof slopes, dark streaks down the roof.

How: every wall piece and roof face of a house gets a chart in the area's weathering atlas (walls 20 cm, roofs
50 cm a pixel: dirt and streaks are soft anyway, and the atlas is the biggest texture of the scene); the atlas is cut into pages of 8192 x 8192 px (a house's charts all on one page), saved as
weathering.1001.png, weathering.1002.png ... and used in Blender as ONE tiled (UDIM) image: page k = UV tile k
(u from k to k + 1). Before (one image, height growing with the area) the inner ring needed one 8192 x 44,864 px
image (367 Mpx), more than a graphics card holds in one texture. house.py registers the charts with what it knows (openings, ground, wall top, roof
plane), the atlas is painted in numpy (3D value noise in scene coordinates, so it runs on across corners and from
house to house) and every face of the house gets a second UV map "grime" into it. Materials of walls, roofs, plinth,
sills, steps ... multiply their colour by it (Blender: node group "Weathering"):
    G fade -> paler, less saturated, then R dirt -> x warm grey (up to x ~0.4), then B algae / moss -> green
Unreal: the page PNGs + UV channel 1 in the master material (texture coordinate index 1; u - floor(u) within a
page, the page = floor(u)), see the project doc.
Per house (profile): years since the facade / roof were last built, renovated or repainted (by era; 12 % just done
up), the wall material (brick hides streaks and fades little, smooth render shows streaks most, rough render holds
dirt, wood greys), the sills (aluminium with a drip edge: fewer streaks), its own character; west / south-west walls
(the weather side) get more streaks. 10 % are neglected: strong streaks under every sill, not done up for 18-40 years.
"""
import math

import numpy as np

RES_WALL, RES_ROOF = 0.20, 0.50          # metres a pixel (2026-12-08 13:50: 4x fewer pixels; was 0.10 / 0.25, before 0.09 / 0.2)
PAGE = 8192                                                            # atlas page (UDIM tile) size, px
# years since the facade was built, last renovated or repainted - by the era of the street (uniform in the range);
# some houses were just done up. Weathering grows with the years (YEARS_FULL: "fully" weathered, age 1).
YEARS = {"modern": (1, 14), "late": (4, 32), "postwar": (6, 40), "rebuilt": (6, 40), "oldtown": (8, 45), "de": (5, 35)}
P_FRESH, FRESH, YEARS_FULL = 0.12, (0.5, 4.0), 25.0
# how a wall material shows it: streaks, patches, grey film, fading, ground splash, algae (render x 1)
MATERIAL = {"plaster_smooth": (1.0, 0.8, 0.9, 1.0, 1.0, 1.0), "plaster": (0.85, 1.0, 1.0, 1.0, 1.0, 1.0),
            "plaster_rough": (0.65, 1.25, 1.15, 0.9, 1.1, 1.15), "brick": (0.35, 0.6, 0.7, 0.45, 0.85, 0.7),
            "siding": (0.5, 0.8, 0.8, 1.5, 0.9, 1.1), "stone": (0.6, 1.15, 1.0, 0.5, 1.0, 1.25)}
SILL = {"alu": 0.6, "brick": 1.0}                                      # alu sills (drip edge): fewer streaks
STREAK = 0.45                                                          # streaks under windows overall
# (2026-12-22) the colours are measured on the 3D model now - they already have the even part of the dirt and the fading in
# them: only a little of it on top (a white house stays white), the marks (splash at the ground, streaks) stay
FILM, PATCH, FADED = 0.25, 0.35, 0.40
P_HEAVY, HEAVY_YEARS = 0.05, (18, 40)    # neglected houses: the strong streaks of the first version, not done up
CLEAN = (1.0, 1.0)                                                     # an always-clean pixel (atlas corner)
WEATHER_KINDS = ("plaster", "plaster_rough", "plaster_smooth", "brick", "stone", "tiles", "tiles_pan", "slate", "siding",
                 "concrete", "plinth", "gravel", "bitumen", "sill", "ridge", "cap", "steps", "bigfacade")
# per kind: (dirt, fade, moss) strength in the material
STRENGTH = {"tiles": (0.8, 0.8, 1.0), "tiles_pan": (0.8, 0.8, 1.0), "slate": (0.65, 0.5, 0.9), "gravel": (0.7, 0.4, 0.6),
            "bitumen": (0.5, 0.6, 0.4), "brick": (0.75, 0.55, 0.8), "plinth": (0.95, 0.4, 0.9), "concrete": (0.9, 0.5, 0.8),
            "sill": (0.6, 0.3, 0.2), "cap": (0.6, 0.3, 0.3), "ridge": (0.7, 0.6, 0.8), "steps": (0.85, 0.3, 0.6),
            "plaster": (0.9, 0.9, 0.8), "plaster_rough": (0.95, 0.9, 0.85), "plaster_smooth": (0.85, 0.9, 0.8),
            "siding": (0.7, 0.9, 0.6), "stone": (0.8, 0.5, 1.0), "bigfacade": (0.7, 0.6, 0.25)}


def profile(era, wall_kind, sill_kind, rng, heavy=False):
    """how weathered this house is and how its material shows it: years since the facade / the roof were last done,
    age (0 clean .. 1.4), and multipliers for streaks, patches, film, fade, ground splash, algae. The house also has
    its own character (trees, care, exposure): 0.5-1.6 x on the streaks. heavy: a neglected house (P_HEAVY of them,
    drawn by the caller): strong streaks under every sill, facade not done for HEAVY_YEARS."""
    def years():
        if rng.random() < P_FRESH:
            return float(rng.uniform(*FRESH))
        return float(rng.uniform(*YEARS.get(era, (5, 35))))
    y, yr = years(), years()
    if heavy:
        y = float(np.interp(y, YEARS.get(era, (5, 35)), HEAVY_YEARS))   # the same draw, moved into the old years
    m = MATERIAL.get(wall_kind, (0.8, 1.0, 1.0, 1.0, 1.0, 1.0))
    char = float(np.clip(rng.lognormal(0.0, 0.35), 0.5, 1.6))
    return {"years": round(y, 1), "roof_years": round(yr, 1), "age": float(np.clip(y / YEARS_FULL, 0.03, 1.4)),
            "roof_age": float(np.clip(yr / YEARS_FULL, 0.05, 1.4)),
            "streak": m[0] * SILL.get(sill_kind, 0.8) * char, "patch": m[1] * PATCH, "film": m[2] * FILM, "fade": m[3] * FADED,
            "ground": m[4], "moss": m[5], "heavy": bool(heavy)}


# ----------------------------------------------------------------------------- noise (numpy, any shape)

def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + iz.astype(np.int64) * 1442695041
         + seed * 2654435761) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / float(0xFFFFFF)


def vnoise(x, y, z, seed=0):
    """3D value noise 0..1 (smooth, lattice 1)"""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    ix, iy, iz = np.floor(x), np.floor(y), np.floor(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    fx, fy, fz = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy), fz * fz * (3 - 2 * fz)
    ix, iy, iz = ix.astype(np.int64), iy.astype(np.int64), iz.astype(np.int64)
    out = 0.0
    for dx in (0, 1):
        wx = fx if dx else 1 - fx
        for dy in (0, 1):
            wy = fy if dy else 1 - fy
            for dz in (0, 1):
                wz = fz if dz else 1 - fz
                out = out + wx * wy * wz * _hash(ix + dx, iy + dy, iz + dz, seed)
    return out


def fbm(x, y, z, base, seed=0, octaves=3):
    """fractal noise 0..1, largest feature ~base metres"""
    tot, amp, norm, f = 0.0, 1.0, 0.0, 1.0 / base
    for k in range(octaves):
        tot = tot + amp * vnoise(x * f, y * f, z * f, seed + 17 * k)
        norm += amp
        amp *= 0.5
        f *= 2.03
    return tot / norm


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# ----------------------------------------------------------------------------- atlas

class Atlas:
    """the weathering atlas of an area: pages of PAGE x PAGE px, charts packed in shelves; all charts of one house
    go onto one page (place), a new page starts when they do not fit"""

    def __init__(self, width=PAGE, pad=2):
        self.W, self.pad = width, pad
        self.charts = []
        self.page, self.x, self.y, self.shelf = 0, 8, 0, 0             # page 0 (0..7, 0..7): the clean corner
        self.H = [8]                                                   # used height per page

    def place(self, charts):
        """put the charts of one house onto the current page (shelf packing), else onto a new one"""
        p = self.pad
        for attempt in range(2):
            x, y, shelf, pos = self.x, self.y, self.shelf, []
            for c in charts:
                w, h = min(c.w + 2 * p, self.W), c.h + 2 * p
                if x + w > self.W:
                    x, y, shelf = 0, y + shelf, 0
                pos.append((x, y))
                x += w
                shelf = max(shelf, h)
            if y + shelf <= self.W or (attempt and not self.charts_on_page()):
                for c, (cx, cy) in zip(charts, pos):
                    c.page, c.x, c.y = self.page, cx + p, cy + p
                    c.w = min(c.w, self.W - 2 * p)                     # (a chart wider than a page: cut)
                self.x, self.y, self.shelf = x, y, shelf
                self.H[self.page] = max(self.H[self.page], min(y + shelf, self.W))
                self.charts += charts
                return
            self.page += 1                                             # a new page
            self.x, self.y, self.shelf = 0, 0, 0
            self.H.append(0)

    def charts_on_page(self):
        return any(c.page == self.page for c in self.charts[-50:])

    def page_size(self, k):
        return self.W, int(min(self.W, math.ceil(max(self.H[k], 8) / 64.0) * 64))

    def paint_pages(self, log=print):
        """-> [(page, uint8 image (H, W, 3), row 0 at the bottom)], one page at a time (generator)"""
        for k in range(len(self.H)):
            W, H = self.page_size(k)
            img = np.zeros((H, W, 3), np.uint8)
            p = self.pad
            for c in self.charts:
                if c.page != k:
                    continue
                v = c.render()                                         # (h, w, 3) 0..1
                ve = np.pad(v, ((p, p), (p, p), (0, 0)), mode="edge")   # bleed into the padding
                ve = np.clip(ve * 255 + 0.5, 0, 255).astype(np.uint8)
                y0, x0 = c.y - p, c.x - p
                hh, ww = min(ve.shape[0], H - y0), min(ve.shape[1], W - x0)
                img[y0:y0 + hh, x0:x0 + ww] = ve[:hh, :ww]
            if k == 0:
                img[:8, :8] = 0
            yield k, img
        log(f"  weathering atlas: {len(self.H)} page(s) of {self.W} px "
            f"({sum(self.page_size(k)[1] for k in range(len(self.H))) * self.W / 1e6:.0f} Mpx), {len(self.charts)} charts")


class House:
    """the charts of one house (B.weather): its place in the scene (noise runs on from house to house), its age"""

    def __init__(self, atlas, offset, prof, seed):
        self.atlas, self.off, self.p, self.seed = atlas, np.asarray(offset, float), prof, seed
        self.age, self.roof_age = prof["age"], prof["roof_age"]
        self.walls, self.roofs = [], []

    def wall(self, ed, zg, prof, openings, flat_top=False):
        c = WallChart(self, ed, zg, prof, openings, flat_top)
        self.walls.append(c)
        return c

    def roof(self, P, n, flat=False):
        c = RoofChart(self, P, n, flat)
        if c.w > 0:
            self.roofs.append(c)
        return c


class WallChart:
    def __init__(self, house, ed, zg, prof, openings, flat_top):
        self.h_ = house
        self.a = np.asarray(ed.a, float)[:2]
        self.u = np.asarray(ed.u, float)[:2]
        self.n = np.asarray(ed.nout, float)[:2]
        self.L = float(ed.L)
        self.zg = float(zg)
        self.prof = [(float(t) * self.L, float(z)) for t, z in prof]
        self.top = max(z for _, z in self.prof)
        self.ops = [(o[0] * self.L, o[1] * self.L, o[2], o[3], o[4]) for o in openings]
        self.flat_top = flat_top
        self.s_lo, self.s_hi = -0.15, self.L + 0.15
        self.z_lo, self.z_hi = self.zg - 0.3, self.top + 0.15
        self.res = RES_WALL
        self.w = max(1, int(math.ceil((self.s_hi - self.s_lo) / self.res)))
        self.h = max(1, int(math.ceil((self.z_hi - self.z_lo) / self.res)))
        self.page, self.x, self.y = 0, 0, 0                            # (Atlas.place, when the house is done)

    def dist(self, c):
        """(distance from the wall plane, s along it) of the point c (house frame)"""
        d = np.asarray(c[:2], float) - self.a
        return float(d @ self.n), float(d @ self.u)

    def uv(self, p):
        """pixel coordinates in the atlas of the point p (house frame), clamped into the chart"""
        s = float((np.asarray(p[:2], float) - self.a) @ self.u)
        s = min(max(s, self.s_lo), self.s_hi)
        z = min(max(float(p[2]), self.z_lo), self.z_hi)
        s = min(s, self.s_lo + self.w * self.res)
        return (self.page * PAGE + self.x + (s - self.s_lo) / self.res, self.y + (z - self.z_lo) / self.res)

    def render(self):
        H = self.h_
        age, seed = H.age, H.seed
        s1 = self.s_lo + (np.arange(self.w) + 0.5) * self.res
        Zl = self.z_lo + (np.arange(self.h) + 0.5) * self.res
        S, Zl = np.meshgrid(s1, Zl)
        X = self.a[0] + self.u[0] * S + H.off[0]
        Y = self.a[1] + self.u[1] * S + H.off[1]
        Z = Zl + H.off[2]
        hz = Zl - self.zg
        rng = np.random.default_rng(seed + int(abs(self.a[0] * 97 + self.a[1] * 31)) % 100000)
        heavy = H.p.get("heavy", False)
        # splashed up from the ground: a band 0.4-1.1 m, ragged top
        band = 0.4 + 0.7 * fbm(X, Y, 0.0 * Z, 3.0, seed + 1, octaves=2)
        ground = smooth(1.0 - hz / band) * (0.6 + 0.4 * fbm(X, Y, Z, 0.25, seed + 2))
        # uneven patches over the wall, a general grey film
        patch = np.clip((fbm(X, Y, Z, 2.2, seed + 3) - 0.42) * 2.0, 0, 1) * 0.5
        film = 0.18 + 0.12 * vnoise(X / 6.0, Y / 6.0, Z / 6.0, seed + 7)
        # streaks: down from the ends of window sills, under balconies, from the wall top
        srcs = []
        for s0, s1_, z0, z1, kind in self.ops:
            if kind in ("DOOR", "SHOP", "K") or (z0 < self.zg + 0.6 and kind in ("T2", "TG")):
                continue
            w = s1_ - s0
            if heavy:                                                  # neglected: every sill, both ends, long
                amp = float(rng.uniform(0.7, 1.0))
                srcs += [(s0 + 0.06, z0 - 0.03, amp, 0.10, (1.0, 3.5)),
                         (s1_ - 0.06, z0 - 0.03, amp * float(rng.uniform(0.6, 1.0)), 0.10, (1.0, 3.5))]
                if w > 1.0 and rng.random() < 0.6:
                    srcs.append((float(rng.uniform(s0 + 0.25, s1_ - 0.25)), z0 - 0.03, amp * 0.7, 0.15, (1.0, 3.5)))
                if kind == "T2" and z0 > self.zg + 1.5:
                    for sb in (s0 - 0.6, s1_ + 0.6):
                        srcs.append((sb, z0 - 0.1, amp, 0.14, (1.0, 3.5)))
                continue
            if rng.random() < 0.25:                                    # some sills leave no streak
                continue
            amp = float(rng.uniform(0.35, 0.8))
            for se in (s0 + 0.06, s1_ - 0.06):
                if rng.random() < 0.8:
                    srcs.append((se, z0 - 0.03, amp * float(rng.uniform(0.6, 1.0)), 0.10, (0.6, 2.2)))
            if w > 1.0 and rng.random() < 0.4:
                srcs.append((float(rng.uniform(s0 + 0.25, s1_ - 0.25)), z0 - 0.03, amp * 0.6, 0.15, (0.6, 2.2)))
            if kind == "T2" and z0 > self.zg + 1.5:                    # a balcony slab over it
                for sb in (s0 - 0.6, s1_ + 0.6):
                    srcs.append((sb, z0 - 0.1, amp, 0.14, (0.8, 2.5)))
        step = float(rng.uniform(1.0, 2.8))                            # from the wall top (gutters, coping)
        keep = 0.9 if self.flat_top else 0.45
        ss = float(rng.uniform(0.2, step))
        xs, zs = [p[0] for p in self.prof], [p[1] for p in self.prof]
        while ss < self.L - 0.2:
            if rng.random() < keep:
                zt = float(np.interp(ss, xs, zs))
                srcs.append((ss, zt - 0.02, float(rng.uniform(0.4, 1.0)) * (1.2 if self.flat_top else 0.7),
                             float(rng.uniform(0.1, 0.35)), (1.0, 3.5)))
            ss += float(rng.uniform(0.5, 1.5)) * step
        streak = np.zeros_like(S)
        mod = 0.5 + 0.5 * fbm(X * 4, Y * 4, Z * 0.7, 1.0, seed + 4, octaves=2)
        for sx, sz, amp, w0, lsr in srcs:
            i0 = max(0, int((sx - 1.2 - self.s_lo) / self.res))
            i1 = min(self.w, int((sx + 1.2 - self.s_lo) / self.res) + 1)
            j1 = min(self.h, int((sz - self.z_lo) / self.res) + 1)
            if i1 <= i0 or j1 <= 0:
                continue
            Sb, Zb = S[:j1, i0:i1], Zl[:j1, i0:i1]
            dz = np.maximum(sz - Zb, 0.0)
            Ls = float(rng.uniform(*lsr))
            wig = 0.05 * np.sin(dz * float(rng.uniform(2.0, 5.0)) + float(rng.uniform(0, 6.3)))
            wdt = np.maximum(w0 + 0.07 * dz, 0.6 * self.res)          # (never thinner than the pixels)
            v = np.exp(-0.5 * ((Sb - sx - wig) / wdt) ** 2) * (1 - np.exp(-dz / 0.05)) * np.exp(-dz / Ls)
            streak[:j1, i0:i1] = np.maximum(streak[:j1, i0:i1], v * amp * mod[:j1, i0:i1])
        corner = 0.2 * np.exp(-np.minimum(S, self.L - S).clip(0) / 0.4)
        P = H.p
        rain = 0.75 + 0.5 * float(np.clip(-0.8 * self.n[0] - 0.6 * self.n[1], 0, 1))   # the west / south-west
        streak = streak * (1.1 if heavy else STREAK * P["streak"] * rain)              # (weather) side most
        dirt = np.clip(age * (P["film"] * film + P["ground"] * ground + P["patch"] * patch + streak + corner), 0, 1)
        sun = np.clip(0.45 - 0.55 * self.n[1] + 0.2 * (-self.n[0]), 0, 1)   # south / west walls fade most
        fade = np.clip(age * P["fade"] * (0.3 + 0.6 * sun) * (0.5 + fbm(X, Y, Z, 3.5, seed + 5, octaves=2)), 0, 1) * \
            (1 - 0.7 * ground)
        north = float(np.clip(self.n[1], 0, 1))
        moss = np.clip(age * P["moss"] * (0.3 + north) * (0.8 * ground * fbm(X, Y, Z, 0.6, seed + 6, octaves=2) +
                                                          0.6 * streak), 0, 1)
        return np.stack([dirt, fade, moss], -1)


class RoofChart:
    def __init__(self, house, P, n, flat):
        self.h_ = house
        P = np.asarray(P, float)
        n = np.asarray(n, float)
        self.n = n / np.linalg.norm(n)
        self.d = float(self.n @ P[0])
        self.flat = flat or self.n[2] > 0.985
        if self.flat:
            self.S, self.T = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        else:
            self.S = np.cross([0, 0, 1.0], self.n)
            self.S /= np.linalg.norm(self.S)
            self.T = np.cross(self.n, self.S)                          # up the slope
        self.O = P[0]
        s = (P - self.O) @ self.S
        t = (P - self.O) @ self.T
        self.s_lo, self.s_hi = float(s.min()) - 0.6, float(s.max()) + 0.6
        self.t_lo, self.t_hi = float(t.min()) - 0.6, float(t.max()) + 0.4
        self.t_eave = float(t.min())
        self.P = P
        self.res = RES_ROOF
        self.w = max(1, int(math.ceil((self.s_hi - self.s_lo) / self.res)))
        self.h = max(1, int(math.ceil((self.t_hi - self.t_lo) / self.res)))
        self.page, self.x, self.y = 0, 0, 0                            # (Atlas.place, when the house is done)

    def uv(self, p):
        q = np.asarray(p, float) - self.O
        s = min(max(float(q @ self.S), self.s_lo), self.s_hi)
        t = min(max(float(q @ self.T), self.t_lo), self.t_hi)
        s = min(s, self.s_lo + self.w * self.res)
        return (self.page * PAGE + self.x + (s - self.s_lo) / self.res, self.y + (t - self.t_lo) / self.res)

    def render(self):
        H = self.h_
        age, seed = H.roof_age, H.seed
        S = self.s_lo + (np.arange(self.w) + 0.5) * self.res
        T = self.t_lo + (np.arange(self.h) + 0.5) * self.res
        S, T = np.meshgrid(S, T)
        W = self.O[None, None, :] + S[..., None] * self.S + T[..., None] * self.T + H.off
        X, Y, Z = W[..., 0], W[..., 1], W[..., 2]
        up = T - self.t_eave                                           # metres up from the eaves
        if self.flat:
            dirt = np.clip(age * (0.05 + 0.6 * np.clip(fbm(X, Y, Z, 2.0, seed + 11) - 0.35, 0, 1)), 0, 1)
            fade = np.clip(age * 0.4 * FADED * fbm(X, Y, Z, 4.0, seed + 12), 0, 1)
            moss = np.clip(age * np.clip((fbm(X, Y, Z, 1.2, seed + 13) - 0.55) * 3, 0, 1), 0, 1)
            return np.stack([dirt, fade, moss], -1)
        nh = self.n[:2] / max(np.linalg.norm(self.n[:2]), 1e-9)
        north = float(np.clip(nh[1], 0, 1))                            # the slope faces north
        # dark streaks running down the slope (rain), stronger towards the eaves
        st = fbm(S / 0.45 + X * 0.0, T / 6.0, Z * 0.0, 1.0, seed + 14, octaves=2)
        streaks = np.clip((st - 0.45) * 2.5, 0, 1) * (0.4 + 0.6 * np.exp(-up / 3.0))
        patch = np.clip((fbm(X, Y, Z, 2.5, seed + 15, octaves=2) - 0.5) * 2.0, 0, 1) * 0.35
        eave = 0.3 * np.exp(-up / 0.8)
        dirt = np.clip(age * (0.03 + 0.40 * streaks + 0.6 * patch + 0.8 * eave), 0, 1)
        # moss and lichen: north slopes, near the eaves, in patches; lichen dots everywhere
        mp = np.clip((fbm(X, Y, Z, 1.4, seed + 16) - (0.62 - 0.22 * north)) * 3.5, 0, 1)
        dots = np.clip((fbm(X, Y, Z, 0.18, seed + 17, octaves=2) - 0.72) * 5, 0, 1) * 0.5
        moss = np.clip(age * ((0.35 + 0.65 * north) * mp * (0.5 + 0.5 * np.exp(-up / 2.5)) + dots), 0, 1)
        sun = 1.0 - north
        fade = np.clip(age * FADED * (0.2 + 0.5 * sun) * (0.4 + fbm(X, Y, Z, 5.0, seed + 18, octaves=2)), 0, 1)
        return np.stack([dirt, fade, moss], -1)


# ----------------------------------------------------------------------------- faces -> charts (UV "grime")

def assign(B, house):
    """every face of the house's mesh gets UVs into its chart: walls (and what sits in / on them: reveals, sills,
    plinth, steps) by the nearest wall plane, roof faces by their plane; anything else the clean pixel.
    UVs are in atlas pixels here; normalize() turns them into 0..1 once the atlas size is known."""
    bm = B.bm
    bm.normal_update()                  # faces made with faces.new have no normal yet: roofs were found only on houses
    #                                     whose flat roof went through bmesh's triangulate (2026-12-08)
    lay = bm.loops.layers.uv.get("grime") or bm.loops.layers.uv.new("grime")
    walls, roofs = house.walls, house.roofs
    house.atlas.place(walls + roofs)                                   # the house's charts onto one page
    if walls:
        A = np.array([c.a for c in walls])
        U = np.array([c.u for c in walls])
        N = np.array([c.n for c in walls])
        L = np.array([c.L for c in walls])
        ZL = np.array([c.z_lo for c in walls])
        ZH = np.array([c.z_hi for c in walls])
    if roofs:
        RN = np.array([c.n for c in roofs])
        RD = np.array([c.d for c in roofs])
    for f in bm.faces:
        c = np.array(f.calc_center_median())
        n = np.array(f.normal)
        chart = None
        if roofs and n[2] > 0.3:
            pd = np.abs(RN @ c - RD)
            al = RN @ n
            k = int(np.argmin(pd + (al < 0.9) * 99))
            if pd[k] < 0.4 and al[k] >= 0.9:
                chart = roofs[k]
        if chart is None and walls:
            d = c[:2] - A
            dn = (d * N).sum(1)
            ds = (d * U).sum(1)
            face = N @ n[:2]
            ok = (ds > -0.4) & (ds < L + 0.4) & (np.abs(dn) < (0.65 if abs(n[2]) > 0.7 else 0.45)) & \
                 (c[2] > ZL - 0.3) & (c[2] < ZH + 0.4) & ((face > 0.5) | (np.abs(face) < 0.35) | (abs(n[2]) > 0.7))
            if ok.any():
                k = int(np.argmin(np.where(ok, np.abs(dn), 9e9)))
                chart = walls[k]
        for lp in f.loops:
            lp[lay].uv = chart.uv(lp.vert.co) if chart is not None else CLEAN


def normalize(objs, atlas):
    """atlas pixels -> UDIM UVs on the meshes' "grime" UV maps: page k -> u in k..k+1, v 0..1 over the page"""
    Hs = np.array([atlas.page_size(k)[1] for k in range(len(atlas.H))], np.float64)
    for ob in objs:
        me = ob.data
        uvl = me.uv_layers.get("grime")
        if uvl is None:
            continue
        a = np.empty(len(me.loops) * 2, np.float32)
        uvl.data.foreach_get("uv", a)
        u, v = a[0::2].astype(np.float64), a[1::2].astype(np.float64)
        page = np.clip(np.floor(u / atlas.W), 0, len(Hs) - 1)
        x = u - page * atlas.W
        a[0::2] = page + x / atlas.W
        a[1::2] = v / Hs[page.astype(int)]
        uvl.data.foreach_set("uv", a)


# ----------------------------------------------------------------------------- Blender: image + node group

def write_png(path, rgb):
    """an RGB uint8 image (row 0 at the bottom) as a PNG file (zlib; no Pillow in Blender's Python)"""
    import struct
    import zlib
    rgb = np.ascontiguousarray(rgb[::-1])
    h, w = rgb.shape[:2]
    raw = np.zeros((h, w * 3 + 1), np.uint8)                           # filter byte 0 per row
    raw[:, 1:] = rgb.reshape(h, w * 3)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
                chunk(b"IDAT", zlib.compress(raw.tobytes(), 6)) + chunk(b"IEND", b""))


def save_pages(atlas, folder, name="weathering", log=print):
    """paint the atlas page by page into folder/<name>.1001.png, .1002.png ... -> the paths"""
    from pathlib import Path
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, img in atlas.paint_pages(log):
        pth = folder / f"{name}.{1001 + k}.png"
        write_png(pth, img)
        paths.append(pth)
        del img
    return paths


def image(paths, name="weathering", pack=True):
    """the pages as ONE tiled (UDIM) Blender image, packed into the .blend"""
    import bpy
    img = bpy.data.images.get(name)
    if img is not None:
        bpy.data.images.remove(img)
    first = str(paths[0])
    img = bpy.data.images.load(first, check_existing=False)
    img.name = name
    img.source = 'TILED'                                               # (also with one page: the UVs are UDIM)
    img.filepath = first.replace(".1001.png", ".<UDIM>.png")
    img.reload()
    img.colorspace_settings.name = "Non-Color"
    if pack:
        img.pack()
    return img


def node_group(img):
    """Weathering(Color, Dirt, Fade, Moss strengths) -> Color, Rough: samples the atlas through UV map "grime" """
    import bpy
    ng = bpy.data.node_groups.get("Weathering")
    if ng is not None:
        bpy.data.node_groups.remove(ng)
    ng = bpy.data.node_groups.new("Weathering", "ShaderNodeTree")
    io = ng.interface
    io.new_socket("Color", in_out="INPUT", socket_type="NodeSocketColor")
    for nm_, dv in (("Dirt", 1.0), ("Fade", 1.0), ("Moss", 1.0)):
        s = io.new_socket(nm_, in_out="INPUT", socket_type="NodeSocketFloat")
        s.default_value = dv
    io.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    io.new_socket("Roughness add", in_out="OUTPUT", socket_type="NodeSocketFloat")
    N, Lk = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    uvm = N.new("ShaderNodeUVMap")
    uvm.uv_map = "grime"
    tex = N.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Linear"
    tex.extension = "EXTEND"
    Lk.new(uvm.outputs["UV"], tex.inputs["Vector"])
    sep = N.new("ShaderNodeSeparateColor")
    Lk.new(tex.outputs["Color"], sep.inputs["Color"])

    def mul(a, b):
        m = N.new("ShaderNodeMath")
        m.operation = "MULTIPLY"
        Lk.new(a, m.inputs[0])
        Lk.new(b, m.inputs[1])
        return m.outputs[0]

    def mix(fac, A, Bv, blend):
        m = N.new("ShaderNodeMix")
        m.data_type = "RGBA"
        m.blend_type = blend
        m.clamp_factor = True
        Lk.new(fac, m.inputs[0])
        if isinstance(A, tuple):
            m.inputs[6].default_value = A
        else:
            Lk.new(A, m.inputs[6])
        if isinstance(Bv, tuple):
            m.inputs[7].default_value = Bv
        else:
            Lk.new(Bv, m.inputs[7])
        return m.outputs[2]
    dirt = mul(sep.outputs[0], gi.outputs["Dirt"])
    fade = mul(sep.outputs[1], gi.outputs["Fade"])
    moss = mul(sep.outputs[2], gi.outputs["Moss"])
    hsv = N.new("ShaderNodeHueSaturation")                                       # washed out first: paler,
    hsv.inputs["Saturation"].default_value = 0.55                                # less colour (a white wall
    hsv.inputs["Value"].default_value = 1.1                                      # stays white) ...
    Lk.new(gi.outputs["Color"], hsv.inputs["Color"])
    c1 = mix(fade, gi.outputs["Color"], hsv.outputs["Color"], "MIX")
    c2 = mix(dirt, c1, (0.36, 0.33, 0.27, 1.0), "MULTIPLY")                      # ... then the grime on it
    c3 = mix(moss, c2, (0.42, 0.50, 0.22, 1.0), "MULTIPLY")                      # algae / moss
    Lk.new(c3, go.inputs["Color"])
    Lk.new(mul(dirt, sep.outputs[0]), go.inputs["Roughness add"])
    return ng


def kind_of(mat):
    """the texture kind of a house material (shared materials carry it as "kind"; older names: cc0_<kind>_<hex>,
    garage_<kind>_<hex>[_plain])"""
    if mat.get("kind"):
        return str(mat["kind"]).partition(".")[0]
    nm = mat.name
    for pre in ("cc0_", "garage_"):
        if nm.startswith(pre):
            rest = nm[len(pre):]
            if rest.endswith("_plain"):
                rest = rest[:-6]
            return rest.rsplit("_", 1)[0].partition(".")[0]          # (brick.Bricks082A -> brick)
    return None


def hook(materials, ng):
    """put the Weathering group between each weatherable material's colour and its Principled BSDF"""
    done = 0
    for m in materials:
        k = kind_of(m)
        if k not in WEATHER_KINDS or not m.node_tree or m.get("weathered"):
            continue
        nt = m.node_tree
        bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf is None:
            continue
        gn = nt.nodes.new("ShaderNodeGroup")
        gn.node_tree = ng
        gn.location = (-250, 450)
        dv, fv, mv = STRENGTH.get(k, (0.6, 0.7, 0.6))
        gn.inputs["Dirt"].default_value, gn.inputs["Fade"].default_value, gn.inputs["Moss"].default_value = dv, fv, mv
        bc = bsdf.inputs["Base Color"]
        if bc.links:
            src = bc.links[0].from_socket
            nt.links.remove(bc.links[0])
            nt.links.new(src, gn.inputs["Color"])
        else:
            gn.inputs["Color"].default_value = bc.default_value
        nt.links.new(gn.outputs["Color"], bc)
        rg = bsdf.inputs["Roughness"]                                  # a bit rougher where dirty
        add = nt.nodes.new("ShaderNodeMath")
        add.operation = "ADD"
        add.use_clamp = True
        add.location = (-120, 0)
        if rg.links:
            nt.links.new(rg.links[0].from_socket, add.inputs[0])
            nt.links.remove(rg.links[0])
        else:
            add.inputs[0].default_value = rg.default_value
        nt.links.new(gn.outputs["Roughness add"], add.inputs[1])
        nt.links.new(add.outputs[0], rg)
        m["weathered"] = 1
        done += 1
    return done
