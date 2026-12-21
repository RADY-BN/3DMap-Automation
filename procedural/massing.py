r"""
massing.py - a house is not a box (used by house.py; plain numpy, no Blender):

    relief     parts of a wall stand back or out, full height: the stairwell bay of a block of flats, the
               entrance bay of a house, the middle of a long wall. The jogs go between the window columns of the
               wall's plan (facade.py), never through a window, door, balcony or terrace. Pitched roofs: only on
               eaves walls (the wall top is level), out at most 0.25 m (it stays under the eaves).
    corners    flat roofs: corners between two free walls rounded (radius 1.2-3 m, an arc of short walls).
    top storey flat roofs with 2+ storeys: the top storey set back on the street / garden side (Staffelgeschoss),
               a roof terrace in front of it (paving, railing on the parapet, glass doors). Rows: the same set-back
               for every house of the row (the party walls stay in line).

Everything stays inside the real outline (LoD2 / OSM) except stand-outs of at most 0.3 m. Choices are weighted by the
era of the street (house.style_plan: modern, late, postwar ...) and drawn from their own generator (seeded by the
row), so a house's other random details do not change when its massing does.
"""
import math

import numpy as np

# probabilities by era ("de" / "rebuilt" / "oldtown": the postwar values)
P_STAIRS = {"modern": 0.70, "late": 0.60, "postwar": 0.45}            # flats: the stairwell bay stands out / back
P_ENTRY = {"modern": 0.60, "late": 0.50, "postwar": 0.30}             # houses: the entrance bay
P_MIDDLE = {"modern": 0.50, "late": 0.35, "postwar": 0.20}            # a long wall (>= 11 m): its middle part
P_ROUND = {"modern": 0.45, "late": 0.20, "postwar": 0.08}             # flat roofs: rounded corners
P_TOP = {"modern": 0.70, "late": 0.45, "postwar": 0.20}               # flat roofs, 2+ storeys: top storey set back
OUT_PITCHED, OUT_FLAT = 0.25, 0.30                                     # stand out at most
JOG_CLEAR = 0.18                                                       # a jog keeps this far from an opening


def era_of(style):
    return style if style in ("modern", "late") else "postwar"


def unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


# ----------------------------------------------------------------------------- what the plan occupies on a wall

def occupied(lay, WIN, dw, role, klapp=False):
    """intervals (m along the wall) a jog must not cut: openings (+ folding shutters), the entrance with its canopy
    and steps, balconies, the terrace in front of a garden door"""
    out = []
    for q in lay:
        k = q["kind"]
        if k == "DOOR":
            w = dw + 1.1
        elif k in ("T2", "TG") and q["fl"] == 0 and role == "back":
            w = 5.8                                                    # terrace (awning, glass roof) up to 5.5 m
        elif k == "T2" and q["fl"] >= 1:
            w = max(2.8, WIN[k][0] + 1.6)                              # a balcony in front of it
        else:
            w = WIN[k][0] * (2.0 if klapp and k in ("W2", "W1") else 1.0) + 0.3
        out.append((q["x"] - w / 2, q["x"] + w / 2))
        if q.get("balc_w"):
            out.append((q["balc_c"] - q["balc_w"] / 2 - 0.1, q["balc_c"] + q["balc_w"] / 2 + 0.1))
    out.sort()
    merged = []
    for a, b in out:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def free_at(x, occ, lo, hi):
    return lo <= x <= hi and all(x < a - JOG_CLEAR or x > b + JOG_CLEAR for a, b in occ)


def span_around(c0, c1, occ, lo, hi, rng, extra=(0.25, 0.9), grow=2):
    """a span [s0, s1] holding [c0, c1] with its jogs in free wall (between the columns), or None. When the bay
    alone has no room for a jog next to it, the bay takes in its neighbour columns (up to grow on each side)."""
    k = [j for j, (a, b) in enumerate(occ) if a <= (c0 + c1) / 2 <= b]
    j0 = k[0] if k else None
    options = []
    for kl in range(grow + 1):
        for kr in range(grow + 1):
            if j0 is None and (kl or kr):
                continue
            a_lo = c0 if j0 is None else min(c0, occ[max(j0 - kl, 0)][0])
            b_hi = c1 if j0 is None else max(c1, occ[min(j0 + kr, len(occ) - 1)][1])
            if j0 is not None and (j0 - kl < 0 or j0 + kr >= len(occ)):
                continue
            prev_hi = lo if j0 is None or j0 - kl - 1 < 0 else occ[j0 - kl - 1][1] + JOG_CLEAR
            next_lo = hi if j0 is None or j0 + kr + 1 >= len(occ) else occ[j0 + kr + 1][0] - JOG_CLEAR
            prev_hi, next_lo = max(prev_hi, lo), min(next_lo, hi)
            l_max, r_min = a_lo - JOG_CLEAR, b_hi + JOG_CLEAR           # the jogs: in the gaps beside the group
            if l_max < prev_hi or r_min > next_lo:
                continue
            options.append((kl + kr, prev_hi, l_max, r_min, next_lo))
    if not options:
        return None
    options.sort(key=lambda o: o[0])
    _, p0, p1, q0, q1 = options[0]
    s0 = max(p0, p1 - float(rng.uniform(*extra)))
    s1 = min(q1, q0 + float(rng.uniform(*extra)))
    if s1 - s0 < 1.6:
        return None
    return float(s0), float(s1)


def decide(era, rng):
    """what a row / building does (drawn in a fixed order: every house of a row the same)"""
    return {"stairs": rng.random() < P_STAIRS[era], "stairs_out": rng.random() < 0.55,
            "stairs_d": float(rng.uniform(0.35, 0.7)),
            "entry": rng.random() < P_ENTRY[era], "entry_out": rng.random() < 0.3, "entry_d": float(rng.uniform(0.45, 0.9)),
            "middle": rng.random() < P_MIDDLE[era], "middle_out": rng.random() < 0.5,
            "middle_d": float(rng.uniform(0.3, 0.6)),
            "accent": rng.random() < 0.4, "accent_brick": rng.random() < 0.5,
            "top_clad": ["same", "white", "wood", "dark"][int(rng.choice(4, p=[0.4, 0.25, 0.2, 0.15]))]}


def relief(L, role, htype, lay, WIN, dw, dec, rng, pitched, level_top, klapp=False, s_lo=0.0, s_hi=None,
           open_lo=False, open_hi=False):
    """the wall's stand-out / set-back parts: [(s0, s1, depth)] (m along the wall; depth > 0 out, < 0 back)
    dec: decide(); rng: where the jogs go (this house); level_top: the wall top is level (an eaves wall) - needed
    under a pitched roof; open_lo / open_hi: that end meets a party wall - a bay may reach it (row houses: the
    entrance niches of two houses side by side)"""
    if pitched and not level_top:
        return []
    s_hi = L if s_hi is None else s_hi
    lo, hi = s_lo + (0.0 if open_lo else 0.6), s_hi - (0.0 if open_hi else 0.6)
    if hi - lo < 3.0 or not lay:
        return []
    occ = occupied(lay, WIN, dw, role, klapp)
    out_max = OUT_PITCHED if pitched else OUT_FLAT
    doors = sorted({round(q["x"], 2) for q in lay if q["kind"] == "DOOR"})
    spans = []
    if doors and htype == "flats":                                     # stairwell bays (every section alike)
        if dec["stairs"]:
            d = out_max if dec["stairs_out"] else -dec["stairs_d"]
            for x in doors:
                sp = span_around(x - (dw + 1.1) / 2, x + (dw + 1.1) / 2, occ, lo, hi, rng, (0.35, 1.0))
                if sp:
                    spans.append((sp[0], sp[1], d))
    elif doors and L >= (4.8 if htype == "row" else 6.5):              # a house: the entrance bay
        if dec["entry"]:
            x = doors[0]
            keep = 0.3 if htype == "row" else 0.8                      # wall left on both sides (or the bay
            sp = span_around(x - (dw + 1.1) / 2, x + (dw + 1.1) / 2, occ, lo, hi, rng, (0.2, 0.8))   # reaches
            if sp and open_lo and sp[0] < lo + 0.45:                   # the party wall)
                sp = (lo, sp[1])
            if sp and open_hi and sp[1] > hi - 0.45:
                sp = (sp[0], hi)
            if sp and (sp[0] > lo + keep or (open_lo and sp[0] == lo)) and \
                    (sp[1] < hi - keep or (open_hi and sp[1] == hi)):
                spans.append((sp[0], sp[1], out_max if dec["entry_out"] else -dec["entry_d"]))
    if not spans and L >= 11.0 and role != "side" and dec["middle"]:
        m = (lo + hi) / 2                                              # the middle part of a long wall
        half = (hi - lo) * float(rng.uniform(0.18, 0.28))
        for _ in range(12):
            a = next((float(x) for x in np.arange(m - half, lo, -0.1) if free_at(x, occ, lo, hi)), None)
            b = next((float(x) for x in np.arange(m + half, hi, 0.1) if free_at(x, occ, lo, hi)), None)
            if a is not None and b is not None and 2.5 <= b - a <= 0.6 * (hi - lo) and a > lo + 1.5 and b < hi - 1.5:
                spans.append((a, b, out_max if dec["middle_out"] else -dec["middle_d"]))
                break
            half *= 0.85
    spans.sort()
    clean = []
    for sp in spans:                                                   # no overlaps, 1 m of plain wall between
        if not clean or sp[0] > clean[-1][1] + 1.0:
            clean.append(sp)
    return clean


# ----------------------------------------------------------------------------- rounded corners

def turn_deg(Q, k):
    """left turn at corner k (ccw ring: > 0 convex)"""
    n = len(Q)
    a, b = Q[k] - Q[(k - 1) % n], Q[(k + 1) % n] - Q[k]
    return math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b))


def round_corners(Q, shared, score, era, rng):
    """flat roofs: {corner k: (radius, trim along both walls)}"""
    if rng.random() >= P_ROUND[era]:
        return {}
    n = len(Q)
    L = [float(np.hypot(*(Q[(i + 1) % n] - Q[i]))) for i in range(n)]
    cand = []
    for k in range(n):
        i0, i1 = (k - 1) % n, k
        th = turn_deg(Q, k)
        if shared[i0] or shared[i1] or not 60 <= th <= 120:
            continue
        cand.append((max(score[i0], score[i1]), k))
    if not cand:
        return {}
    cand.sort(reverse=True)
    every = rng.random() < 0.35                                        # all corners, else the street corners
    pick = [k for s, k in cand] if every else [k for s, k in cand if s >= cand[0][0] - 0.05][:2]
    r0 = float(rng.uniform(1.2, 3.0))
    out = {}
    for k in pick:
        th = math.radians(turn_deg(Q, k))
        i0, i1 = (k - 1) % n, k
        r = min(r0, 0.25 * min(L[i0], L[i1]) / math.tan(th / 2))
        if r >= 0.9:
            out[k] = (r, r * math.tan(th / 2))
    for k in list(out):                                                # two arcs on one wall must not meet
        k2 = (k + 1) % n
        if k2 in out and out[k][1] + out[k2][1] > L[k] - 1.0:
            del out[k2]
    return out


# ----------------------------------------------------------------------------- the ring of wall pieces

def pieces(Q, spans, corners, arc_deg=15.0):
    """the outline as wall pieces, per original wall i: [{"a", "b", "kind": main / jog / arc, "s0", "s1", "d"}]
    (main: s0..s1 m along wall i, moved out by d); spans: {i: [(s0, s1, d)]}; corners: {k: (r, trim)}
    -> (per wall [pieces], flat list in ring order)"""
    n = len(Q)
    per = []
    for i in range(n):
        A, Bp = np.asarray(Q[i], float), np.asarray(Q[(i + 1) % n], float)
        e = Bp - A
        L = float(np.hypot(*e))
        u = e / L
        nout = np.array([u[1], -u[0]])
        P = lambda s, d: A + u * s + nout * d                          # noqa: E731
        st = corners[i][1] if i in corners else 0.0
        en = L - corners[(i + 1) % n][1] if (i + 1) % n in corners else L
        out, cur = [], st
        for s0, s1, d in sorted(spans.get(i, [])):
            if s0 < cur - 1e-6 or (cur + 1e-6 < s0 < cur + 0.3) or (en - 0.3 < s1 < en - 1e-6) or s1 > en + 1e-6:
                continue
            if s0 > cur + 1e-6:
                out.append({"a": P(cur, 0), "b": P(s0, 0), "kind": "main", "s0": cur, "s1": s0, "d": 0.0})
            sp = (s0, s1)
            out.append({"a": P(s0, 0), "b": P(s0, d), "kind": "jog", "d": d, "span": sp})
            out.append({"a": P(s0, d), "b": P(s1, d), "kind": "main", "s0": s0, "s1": s1, "d": d, "span": sp})
            out.append({"a": P(s1, d), "b": P(s1, 0), "kind": "jog", "d": d, "span": sp})
            cur = s1
        if en > cur + 1e-6:
            out.append({"a": P(cur, 0), "b": P(en, 0), "kind": "main", "s0": cur, "s1": en, "d": 0.0})
        k = (i + 1) % n
        if k in corners:                                               # the arc round corner k
            r, _ = corners[k]
            A2, B2 = np.asarray(Q[k], float), np.asarray(Q[(k + 1) % n], float)
            u2 = unit(B2 - A2)
            c = P(en, 0) - nout * r                                    # inside = left of the wall
            a0 = math.atan2(*(P(en, 0) - c)[::-1])
            q_end = A2 + u2 * corners[k][1]
            a1 = math.atan2(*(q_end - c)[::-1])
            while a1 < a0:
                a1 += 2 * math.pi
            m = max(2, int(math.ceil(math.degrees(a1 - a0) / arc_deg)))
            pts = [c + r * np.array([math.cos(a0 + (a1 - a0) * j / m), math.sin(a0 + (a1 - a0) * j / m)])
                   for j in range(m + 1)]
            pts[0], pts[-1] = P(en, 0), q_end
            for j in range(m):
                out.append({"a": pts[j], "b": pts[j + 1], "kind": "arc", "d": 0.0})
        per.append([p for p in out if np.hypot(*(p["b"] - p["a"])) > 0.02])
    flat = [p for lst in per for p in lst]
    return per, flat


# ----------------------------------------------------------------------------- the set-back top storey

def ring_area(Q):
    Q = np.asarray(Q, float)
    return 0.5 * float(np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]))


def simple_ring(Q):
    """no two non-adjacent edges cross"""
    n = len(Q)

    def cross(p, q, r, s):
        d = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])   # noqa: E731
        return d(p, q, r) * d(p, q, s) < 0 and d(r, s, p) * d(r, s, q) < 0
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if cross(Q[i], Q[(i + 1) % n], Q[j], Q[(j + 1) % n]):
                return False
    return True


def top_storey(Q, shared, score, levels, era, rng, offset_ring, same_row=True):
    """the set-back for each wall (m in) of the top storey, or None. Street side 1.5-2.5 m, garden side 1.8-3.2 m,
    the sides 0 or up to 1.2 m; party walls 0. The draws come in a fixed order, so a row gets one set-back."""
    p = rng.random()
    d_front, d_back = float(rng.uniform(1.5, 2.5)), float(rng.uniform(1.8, 3.2))
    d_side = float(rng.uniform(0.6, 1.2)) if rng.random() < 0.4 else 0.0
    if p >= P_TOP[era] or levels < 2 or len(Q) > 12 or (any(shared) and not same_row):
        return None
    d = []
    for i in range(len(Q)):
        if shared[i]:
            d.append(0.0)
        elif score[i] >= 0.5:
            d.append(d_front)
        elif score[i] <= -0.5:
            d.append(d_back)
        else:
            d.append(d_side)
    if max(d) < 1.0:
        return None
    A = ring_area(Q)
    for k in (1.0, 0.7, 0.5):
        dd = [x * k for x in d]
        U = np.asarray(offset_ring(Q, [-x for x in dd]), float)
        n = len(U)
        Ls = [float(np.hypot(*(U[(i + 1) % n] - U[i]))) for i in range(n)]
        ok = simple_ring(U) and ring_area(U) >= 0.45 * A and min(Ls) > 0.3
        # every wall keeps its direction (a wall that flipped: the set-back was too deep for it)
        ok = ok and all(float((U[(i + 1) % n] - U[i]) @ (np.asarray(Q[(i + 1) % n]) - np.asarray(Q[i]))) > 0
                        for i in range(n))
        if ok and ring_area(U) >= 25.0:
            return {"d": dd, "ring": U}
    return None
