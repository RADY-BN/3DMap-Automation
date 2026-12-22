r"""
mesh_facades.py - how the big buildings' facades are made, read from the NRW 3D mesh (2026-12-22): window bands, single
windows, closed walls, balconies, glass - wall by wall - and their colours.

    python data\mesh_facades.py UniversityPaderborn     -> areas\UniversityPaderborn\mesh_facades.npz   (1-2 min; needs
                                                           census.json, _mesh_cache; run after mesh_walls.py)
    python data\mesh_facades.py UniversityPaderborn --list     prints what it reads on every side of every big building

mesh_walls.py asks what COLOUR covers a house. A big building needs more: is that wall glass in long bands (offices, the
university), single windows, or closed (a shop's upper floors, a hall, a stair tower)? The file keeps the wall samples of
every big building (every ~30 cm: place, facing, colour in white light - "white light" as in mesh_walls.py); house.py asks
for the walls it is building (Facades.wall: also of a part standing on another one, which has no wall in OSM) and
bigfacade.py picks the way of building from the answer.
What a wall says (Facades.wall):
    seen    share of it the mesh shows (trees and neighbours hide walls)
    glass   share that is much darker than its light parts: windows (and deep shadows under balconies)
    rows    how dark its darkest rows are (0.9: a band runs through), swing: how much darker than its lightest rows
    cont    how even a dark row is along the wall: 1 = a band of windows, 0.5 = windows with wall between them
    relief  metres the light rows stand out in front of the dark ones: parapets, balconies running along
    storey  the distance between two bands (m), where it is clear
    rgb     the colour of its solid parts; m2 what of it was seen; sun: the share seen in the sun
numpy and Pillow (or Blender). Data: Geobasis NRW 3D-Mesh, Datenlizenz Deutschland - Zero - 2.0.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data")) if p not in sys.path]
import mesh_walls as mw                                                # noqa: E402

BIG_USES = ("office", "retail", "department_store", "hotel", "public", "parking")
BIG_M2, BIG_H = 240.0, 13.0                      # a building this big, or this high (and 120 m2), is kept
STEP = 0.32                                      # m between samples
CELL = 0.3                                       # m, a wall is read in cells of this size
FRONT, BACK = 1.4, -1.7                          # m in front of / behind the wall's line that still belong to it


def log(*a):
    print(*a, flush=True)


def wanted(cen):
    out = []
    for f in cen["buildings"]:
        if f.get("type") == "G" or f.get("z_ground") is None:
            continue
        h = float(f.get("h_top") or 6.0)
        if (f.get("use") or {}).get("kind") not in BIG_USES:           # (bigfacade.py: only these get such a facade)
            continue
        if f["area"] >= BIG_M2 or (h >= BIG_H and f["area"] >= 120.0):
            out.append(f)
    return out


def make(area):
    adir = HERE / "areas" / area
    cen = json.loads((adir / "census.json").read_text(encoding="utf-8"))
    nodes = json.loads((adir / "_mesh_cache" / "index.json").read_text())["nodes"]
    t0 = time.time()
    E, own = mw.edges_of(cen)
    S = mw.samples(adir, E, log=lambda *a: None)
    ref, sa = mw.white_refs(E, S)                                      # what white looks like on every wall (sun / shade)
    known = [ref[:, s_].sum(1) > 0 for s_ in range(3)]
    big = wanted(cen)
    idx = {f["osm"]: k for k, f in enumerate(cen["buildings"])}
    ed_of = {k: np.nonzero(own == idx[f["osm"]])[0] for k, f in enumerate(big)}
    rings = [mw.ring_ccw(f["outer"][0]) for f in big]
    lo = np.array([r.min(0) - 2.0 for r in rings])
    hi = np.array([r.max(0) + 2.0 for r in rings])
    out = [[] for _ in big]
    rng = np.random.default_rng(3)
    for n in nodes:
        r = n["mesh"]["geometry"]["resource"]
        gp, tp = adir / "_mesh_cache" / f"{r}.geo", adir / "_mesh_cache" / f"{r}.jpg"
        if not gp.exists() or not tp.exists():
            continue
        b = gp.read_bytes()
        tot = int(np.frombuffer(b, "<u4", 1)[0])
        nt = tot // 3
        T = np.frombuffer(b, "<f4", nt * 9, 8).reshape(-1, 3, 3).astype(np.float64) + np.array(n["obb"]["center"])
        p0, p1 = T[..., :2].reshape(-1, 2).min(0), T[..., :2].reshape(-1, 2).max(0)
        near = np.nonzero((lo[:, 0] < p1[0]) & (hi[:, 0] > p0[0]) & (lo[:, 1] < p1[1]) & (hi[:, 1] > p0[1]))[0]
        if not len(near):
            continue
        UV = np.frombuffer(b, "<f4", nt * 6, 8 + tot * 12).reshape(-1, 3, 2)
        N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        A2 = np.linalg.norm(N, axis=1)
        up = np.nonzero((A2 > 1e-6) & (np.abs(N[:, 2]) < 0.6 * A2))[0]
        if not len(up):
            continue
        k = np.maximum(1, np.ceil(A2[up] / 2 / STEP ** 2)).astype(int)
        i = np.repeat(up, k)
        r1, r2 = np.sqrt(rng.random(len(i))), rng.random(len(i))
        w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
        P = (T[i] * w[..., None]).sum(1)
        uv = (UV[i] * w[..., None]).sum(1)
        nn = N[i, :2] / np.maximum(np.linalg.norm(N[i, :2], axis=1), 1e-9)[:, None]
        img = mw.jpeg(tp)
        th, tw = img.shape[:2]
        c = img[np.minimum(((uv[:, 1] % 1.0) * th).astype(int), th - 1), np.minimum(((uv[:, 0] % 1.0) * tw).astype(int), tw - 1)]
        for q in near:
            m = np.nonzero((P[:, 0] > lo[q, 0]) & (P[:, 0] < hi[q, 0]) & (P[:, 1] > lo[q, 1]) & (P[:, 1] < hi[q, 1]))[0]
            if not len(m):
                continue
            ins, d = mw.in_ring(P[m, 0], P[m, 1], rings[q])
            m = m[ins | (d < FRONT)]
            if len(m):
                out[q].append((P[m].astype(np.float64), nn[m].astype(np.float32), c[m]))
    names, off, X, D, C, G, RF = [], [0], [], [], [], [], []
    for q, f in enumerate(big):
        if not out[q]:
            continue
        P, nn, c = (np.concatenate(v) for v in zip(*out[q]))
        rgb = c.astype(np.float32) / 255
        L = mw.lum(rgb)
        green = (rgb[:, 1] > rgb[:, 0] + 0.02) & (rgb[:, 1] > rgb[:, 2] + 0.01)    # leaves
        e = ed_of[q]
        j = e[(nn @ E[e, 4:6].T.astype(np.float32)).argmax(1)]         # the building's wall that faces the same way
        az = np.degrees(np.arctan2(nn[:, 0], nn[:, 1])) % 360
        side = mw.angle(az, sa) < 82
        lit = side & (((rgb[:, 2] - rgb[:, 0] < 0.02) & (L > 0.42)) | (L > 0.74))
        st = np.where(lit, 0, np.where(side, 2, 1))
        wc = np.maximum(c, 1)
        wc[green] = 0                                                  # (0 0 0: not known)
        near = np.hypot((E[:, 0] + E[:, 2]) / 2 - f["cx"], (E[:, 1] + E[:, 3]) / 2 - f["cy"])
        RF.append([[ref[np.where(known[s_] & (mw.angle(E[:, 9], k_ * 45.0) < 30), near, 1e9).argmin(), s_] if s_ or
                    (known[0] & (mw.angle(E[:, 9], k_ * 45.0) < 30)).any() else ref[known[0]].mean(0)[0]
                    for s_ in range(3)] for k_ in range(8)])           # white in the sun / shade / cast shadow, by direction
        o = np.array([f["cx"], f["cy"], f["z_ground"]])
        X.append(np.clip(np.round((P - o) * 50), -32767, 32767).astype(np.int16))   # 2 cm steps
        D.append(np.round(az / 360 * 256).astype(int).astype(np.uint8))
        C.append(wc)
        G.append(st.astype(np.uint8))
        names.append(f["osm"])
        off.append(off[-1] + len(P))
    np.savez_compressed(adir / "mesh_facades.npz", osm=np.array(names), off=np.array(off), xyz=np.concatenate(X),
                        az=np.concatenate(D), rgb=np.concatenate(C), state=np.concatenate(G), ref=np.array(RF, np.float32),
                        origin=np.array([[f["cx"], f["cy"], f["z_ground"]] for f in big if f["osm"] in set(names)]))
    log(f"facades of big buildings: {len(names)} buildings, {off[-1]:,} samples -> mesh_facades.npz "
        f"({(adir / 'mesh_facades.npz').stat().st_size / 1e6:.1f} MB); {time.time() - t0:.0f} s")


class Facades:
    def __init__(self, path):
        d = np.load(path)
        self.k = {str(o): i for i, o in enumerate(d["osm"])}
        self.off, self.xyz, self.az, self.rgb, self.state, self.o, self.ref = \
            (d[n] for n in ("off", "xyz", "az", "rgb", "state", "origin", "ref"))
        self._last = (None, None)

    def _of(self, osm):
        if self._last[0] != osm:
            i = self.k[osm]
            s = slice(int(self.off[i]), int(self.off[i + 1]))
            a = self.az[s].astype(np.float32) / 256 * 2 * np.pi
            P = self.xyz[s].astype(np.float64) / 50 + self.o[i]
            self._last = (osm, (P, np.stack([np.sin(a), np.cos(a)], 1), self.rgb[s], self.state[s]))
        return self._last[1]

    def grid(self, osm, a, b, z0, z1):
        """the wall a -> b (UTM, outside on its right) from z0 to z1 as an image: L (rows from the bottom), Lab, depth,
        sun, seen - or None"""
        if osm not in self.k:
            return None
        P, nn, rgb, state = self._of(osm)
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        L = float(np.hypot(*(b - a)))
        if L < 1.2 or z1 - z0 < 1.2:
            return None
        u = (b - a) / L
        n = np.array([u[1], -u[0]])
        rel = P[:, :2] - a
        s, d = rel @ u, rel @ n
        m = (nn @ n > 0.6) & (s > 0) & (s < L) & (d > BACK) & (d < FRONT) & (P[:, 2] > z0) & (P[:, 2] < z1) & (rgb.max(1) > 0)
        if m.sum() < 30:
            return None
        W, H = max(1, int(L / CELL)), max(1, int((z1 - z0) / CELL))
        i = np.minimum((s[m] / L * W).astype(int), W - 1)
        j = np.minimum(((P[m, 2] - z0) / (z1 - z0) * H).astype(int), H - 1)
        c = j * W + i
        st, lin_ = state[m], mw.lin(rgb[m].astype(np.float32) / 255)
        cnt = np.bincount(c, minlength=W * H).astype(np.float64)

        def cells(v):
            return np.bincount(c, v, W * H) / np.maximum(cnt, 1)
        ref = self.ref[self.k[osm], int(round(np.degrees(np.arctan2(n[0], n[1])) / 45.0)) % 8]
        white = mw.lin(np.array(mw.WHITE))
        cast = cells(st == 2).reshape(H, W)
        ok = (cnt > 0).reshape(H, W)
        # a wall in the sun: what is dark on it is a window - or the shadow of another building (then nearly everything
        # within ~6 m is in shadow, and is compared with white in the shadow)
        r = 10
        pad = lambda v: np.pad(v, ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)   # noqa: E731
        box = lambda I: I[2 * r + 1:, 2 * r + 1:] - I[:-2 * r - 1, 2 * r + 1:] - I[2 * r + 1:, :-2 * r - 1] + I[:-2 * r - 1, :-2 * r - 1]   # noqa: E731
        near = box(pad(np.where(ok, cast, 0.0))) / np.maximum(box(pad(ok.astype(float))), 1)
        # (a shadow is blue: the sky's light alone; a dark wall in the sun is not)
        blue = box(pad(np.where(ok, cells(rgb[m][:, 2].astype(float)).reshape(H, W), 0.0))) / \
            np.maximum(box(pad(np.where(ok, cells(rgb[m][:, 0].astype(float)).reshape(H, W), 0.0))), 1.0)
        shadow = (near > 0.72) & (blue > 1.13)
        use = np.where(st == 1, 1, np.where(shadow.ravel()[c], 2, 0))
        w_ = lin_ / np.maximum(ref[use], 1e-3) * white
        mean = np.stack([cells(w_[:, k_]) for k_ in range(3)], 1).reshape(H, W, 3)
        return {"lin": mean, "dep": cells(d[m]).reshape(H, W), "sun": cells((st != 1) & (use == 0)).reshape(H, W), "ok": ok,
                "shadow": shadow & ok, "L": L, "H": z1 - z0, "az": float(np.degrees(np.arctan2(n[0], n[1])) % 360)}

    def wall(self, osm, a, b, z0, z1):
        """what the wall says (see above) or None"""
        q = self.grid(osm, a, b, z0, z1)
        return None if q is None else read(q)


def smooth_rows(v, k=3):
    return np.convolve(np.pad(v, k // 2, mode="edge"), np.ones(k) / k, mode="valid")


def read(q):
    ok, lin_ = q["ok"], q["lin"]
    seen = float(ok.mean())
    if ok.sum() < 40:
        return None
    lum = np.where(ok, mw.lum(lin_.astype(np.float32)), np.nan)
    ref = float(np.nanquantile(lum, 0.80))
    dark = np.where(ok, lum < 0.55 * ref, False)
    out = {"seen": round(seen, 2), "m2": round(float(ok.sum()) * CELL ** 2, 1), "sun": round(float(q["sun"][ok].mean()), 2), "shadow": round(float(q["shadow"][ok].mean()), 2),
           "glass": round(float(dark[ok].mean()), 2)}
    solid = ok & (lum > 0.62 * ref) & (lum < 1.25 * ref)
    if (solid & ~q["shadow"]).sum() >= 12:                             # (colours in a cast shadow are not reliable)
        solid &= ~q["shadow"]
    if solid.sum() >= 12:
        su = q["sun"][solid] > 0.5
        c = lin_[solid]
        c = c[su] if su.mean() > 0.4 else c
        out["rgb"] = [round(float(v), 3) for v in np.clip(mw.srgb(np.median(c, 0)), 0, 1)]
    # rows, taken in pieces of ~6 m along the wall (the mesh's rows wave up and down: a long row would blur)
    H, W = ok.shape
    pw = max(6, int(6.0 / CELL))
    rows, conts, rel, per, wt = [], [], [], [], []
    for x0 in range(0, max(1, W - pw // 2), pw):
        o_, d_, z_ = ok[:, x0:x0 + pw], dark[:, x0:x0 + pw], q["dep"][:, x0:x0 + pw]
        n_ = o_.sum(1)
        k = n_ >= 0.5 * o_.shape[1]
        if k.sum() < 6:
            continue
        r = np.where(k, d_.sum(1) / np.maximum(n_, 1), np.nan)
        hi_, lo_ = np.nanquantile(r, 0.85), np.nanquantile(r, 0.15)
        rows.append((hi_, hi_ - lo_))
        wt.append(float(n_[k].sum()))
        th = (hi_ + lo_) / 2
        dr, lr = k & (r >= th), k & (r < th)
        if hi_ - lo_ > 0.25 and dr.any() and lr.any():
            cs = np.where(o_[dr].sum(0) > 0, d_[dr].sum(0) / np.maximum(o_[dr].sum(0), 1), np.nan)
            conts.append((float(np.nanmean(cs)) - 0.5 * float(np.nanstd(cs)), wt[-1]))
            rel.append((float(np.median(z_[lr][o_[lr]]) - np.median(z_[dr][o_[dr]])), wt[-1]))
            v = np.where(np.isnan(r), np.nanmean(r), r) - np.nanmean(r)
            if len(v) * CELL > 7.0:
                ac = np.correlate(v, v, "full")[len(v) - 1:]
                ac = ac / max(ac[0], 1e-9) * len(v) / np.arange(len(v), 0, -1)
                a_, b_ = int(2.6 / CELL), min(int(5.4 / CELL), len(v) - 5)
                if b_ > a_ + 1:
                    j = a_ + int(np.argmax(ac[a_:b_]))
                    per.append((j * CELL, max(0.0, float(ac[j]))))
    if rows:
        w = np.array(wt)
        R = np.array(rows)
        out["rows"], out["swing"] = (round(float((R[:, i] * w).sum() / w.sum()), 2) for i in (0, 1))
    if conts:
        c_, w_ = np.array(conts).T
        out["cont"] = round(float((c_ * w_).sum() / w_.sum()), 2)
        r_, w_ = np.array(rel).T
        out["relief"] = round(float((r_ * w_).sum() / w_.sum()), 2)
    good = [p for p, a_ in per if a_ > 0.45]
    if good:
        out["storey"] = round(float(np.median(good)), 2)
    return out


def main(argv):
    area = argv[0]
    if not (HERE / "areas" / area / "_mesh_cache" / "index.json").exists():
        sys.exit(f"no mesh pieces for {area} - first: python mesh_colours.py {area}")
    if "--list" not in argv:
        return make(area)
    F = Facades(HERE / "areas" / area / "mesh_facades.npz")
    cen = json.loads((HERE / "areas" / area / "census.json").read_text(encoding="utf-8"))
    for f in sorted(wanted(cen), key=lambda f: -f["area"]):
        print(f["osm"], (f.get("tags") or {}).get("name", ""), f"{f['area']:.0f} m2")
        R = mw.ring_ccw(f["outer"][0])
        for a, b in zip(R[:-1], R[1:]):
            if np.hypot(*(b - a)) < 8:
                continue
            q = F.wall(f["osm"], a, b, f["z_ground"] + 0.8, f["z_ground"] + (f.get("h_eaves") or 6.0))
            if q and q["m2"] > 20:
                n = (b - a)[1], -(b - a)[0]
                print(f"   {np.degrees(np.arctan2(*n)) % 360:4.0f} deg {np.hypot(*(b - a)):5.1f} m ", q)


if __name__ == "__main__":
    a_ = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if not a_:
        sys.exit(__doc__)
    main(a_)
