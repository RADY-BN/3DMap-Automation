r"""
facade.py - where the windows and doors of one wall go (used by house.py): a wall is laid out the way its rooms are,
not as an even grid.

A wall is a row of COLUMNS (units); each column is one room behind the wall and has its window kind on the
ground floor and above:
    L living (wide 3-casement window)   B bedroom (2 casements)        K kitchen (smaller, higher sill)
    S bath / WC (small, high)           W hall / narrow (1 casement)    G garden window (floor-to-ceiling below)
    P balcony / terrace door            J French window above (Juliet balcony)
    D entrance: the front door; above it the stairs - flats: stair windows at half-floor height (landings),
      houses: a narrow window at the floor or at the landing
    Q living room with its balcony: P and L side by side, one balcony across both (flats, garden side)
Which columns: by the house kind (flats / row house / detached) and the wall's role (front = entrance side,
back = garden side, side = gable / end walls), from a set of layouts each; flats are planned per SECTION (one
stairwell each: by the OSM entrances on the wall, else one per ~10-13 m), mirrored about the stairwell; rows
mirror every second house. Columns keep their place on every floor (windows stand above each other) but the
room above can differ (bath over the kitchen, bedrooms over the living room). Spacing is uneven on purpose
(a wide window takes more wall; piers vary) and the door is mostly off the middle on houses.
The layout only proposes; house.py drops what does not fit (gable slope, a garage in front, neighbours).
"""
import numpy as np

# column -> (ground floor kind, upper floor kind)
UNITS = {"L": ("W3", "W2"), "B": ("W2", "W2"), "K": ("WK", "WK"), "S": ("WS", "WS"), "W": ("W1", "W1"),
         "G": ("TG", "W2"), "P": ("T2", "T2"), "J": ("W2", "T1"), "D": ("DOOR", "WT")}

LAYOUTS = {
    ("detached", "front"): [("K D S L", 3), ("L D K", 3), ("K S D B", 2), ("B D S K", 2), ("L K D S", 2), ("K D L L", 1),
                            ("W D K L", 1), ("S D K", 1)],
    ("detached", "back"): [("G P L", 3), ("L P B", 2), ("K L P", 2), ("G G B", 1), ("P L K B", 2), ("L P", 2),
                           ("B P L L", 1)],
    ("detached", "side"): [("S B", 3), ("B", 3), ("K", 2), ("B W", 2), ("", 3), ("W S B", 1), ("K S", 1)],
    ("row", "front"): [("S D K", 3), ("K D", 2), ("D S K", 2), ("K S D", 2), ("W D K", 1), ("D K", 1)],
    ("row", "back"): [("P L", 4), ("L P", 2), ("P B", 2), ("G B", 1), ("P L S", 1)],
    ("row", "side"): [("B", 3), ("S B", 2), ("", 4), ("W", 2), ("K B", 1)],
    ("flats", "front"): [("K S", 3), ("S K B", 2), ("K B", 3), ("K S B", 2), ("S B", 1), ("K", 1)],   # half, from the stairs
    ("flats", "back"): [("B Q", 3), ("Q B", 3), ("K Q", 1), ("Q B B", 2), ("B Q B", 1), ("Q", 1)],   # half, from the middle
    ("flats", "side"): [("B K", 2), ("B", 3), ("", 3), ("S B S", 1), ("K", 1), ("B B", 1)],
}
PRIORITY = "DPQLGBJKWS"            # what goes first when a wall is too short (D first, S last)

# how busy a wall may look: about one column per BAY metres of wall, rounded (picked per wall in the range; a long
# wall a bit sparser: x (1 + LONG_K per metre over 12 m), at most x LONG_MAX). A small window counts less than a wide
# one (WEIGHT). Flats: every wall; houses: only walls of CAP_FROM m and longer (the usual house walls stay as they were).
BAY = {"flats": {"front": (3.2, 4.0), "back": (3.2, 4.0), "side": (4.0, 5.0)},
       "house": {"front": (3.0, 3.6), "back": (3.0, 3.6), "side": (4.0, 5.0)}}
LONG_K, LONG_MAX, CAP_FROM = 0.008, 1.12, 12.0
WEIGHT = {"S": 0.45, "W": 0.75, "K": 1.0, "B": 1.0, "J": 1.0, "P": 1.0, "D": 1.0, "L": 1.2, "G": 1.2, "Q": 1.5}


def pick(options, rng):
    w = np.array([o[1] for o in options], float)
    return options[int(rng.choice(len(options), p=w / w.sum()))][0]


def width_of(sym, WIN, dw):
    if sym == "D":
        return dw + 0.7
    if sym == "Q":
        return WIN["T2"][0] + max(WIN["W2"][0], WIN["W3"][0]) + 0.5
    g, u = UNITS[sym]
    return max(WIN[g][0], WIN[u][0])


SMALLER = {"Q": "P", "L": "B", "G": "B", "J": "B", "B": "W", "K": "W", "P": "B"}   # one size down


def fit(units, avail, WIN, dw, pier):
    """make the columns fit the wall: first the widest one a size smaller (living room with balcony -> balcony
    door alone -> a bedroom window ...), then drop the least important"""
    units = list(units)
    need = lambda us: sum(width_of(u, WIN, dw) for u in us) + pier * (len(us) + 1)   # noqa: E731
    while units and need(units) > avail:
        if units == ["D"]:                                             # the door always stays
            break
        if len(units) > 1:                                             # several: the least important goes
            worst = max(range(len(units)), key=lambda i: (PRIORITY.index(units[i]), i))
            units.pop(worst)
        elif units[0] in SMALLER:                                      # one left: a size smaller
            units[0] = SMALLER[units[0]]
        else:
            units.pop()
    return units


def weight(units):
    return sum(WEIGHT[u] for u in units)


def bay_for(L, htype, role):
    """metres of wall per column for this wall (its own small generator: the plan's random draws stay as they were)"""
    lo, hi = BAY["flats" if htype == "flats" else "house"][role]
    r = np.random.default_rng([int(round(L * 1000)), ("front", "back", "side").index(role), int(htype == "flats")])
    return float(r.uniform(lo, hi)) * min(1.0 + LONG_K * max(0.0, L - 12.0), LONG_MAX)


def cap(units, maxw):
    """not too many windows: while the columns weigh more than maxw (rounded: up to maxw + 0.5), the least important
    goes (never the door; one column always stays)"""
    units = list(units)
    while len(units) > 1 and weight(units) > maxw + 0.5 + 1e-6:
        cand = [i for i, u in enumerate(units) if u != "D"]
        if not cand:
            break
        units.pop(max(cand, key=lambda i: (PRIORITY.index(units[i]), i)))
    return units


FILL = {"front": [("B", 3), ("K", 2), ("S", 2), ("W", 1)], "back": [("B", 4), ("L", 2), ("K", 1)],
        "side": [("B", 3), ("W", 1), ("S", 1)]}
GAP_MAX = {"flats": 1.8, "row": 2.4, "detached": 2.6}


def fill(units, avail, WIN, dw, rng, role, htype, pier=0.55, outer=False, maxw=None):
    """a long wall with few rooms on it looks empty: while the average pier is wider than GAP_MAX, one more room
    (from FILL for the wall's role) goes in - at the outer end (flats half-sections), else at a random place;
    side walls only when they already have a window and are long; never past maxw (cap)"""
    units = list(units)
    if not units or (role == "side" and avail < 9.0):
        return units
    gmax = GAP_MAX[htype] + (1.2 if role == "side" else 0.0)
    for _ in range(6):
        free = avail - sum(width_of(u, WIN, dw) for u in units)
        if free / (len(units) + 1) <= gmax:
            break
        u = pick(FILL[role], rng)
        if free - width_of(u, WIN, dw) < pier * (len(units) + 2):
            break
        if maxw is not None and weight(units) + WEIGHT[u] > maxw + 0.5 + 1e-6:
            break
        k = len(units) if outer else int(rng.integers(0, len(units) + 1))
        if not outer and "D" in units and rng.random() < 0.7:          # not between the door and its neighbour
            k = len(units) if units.index("D") < len(units) / 2 else 0
        units.insert(k, u)
    return units


def spread(units, a, b, WIN, dw, rng, door_off=True):
    """centres of the columns between a and b (metres along the wall): what is left over after the windows and
    the smallest piers goes into the gaps unevenly (gamma weights), a bit more into the outer margins"""
    if not units:
        return []
    ws = [width_of(u, WIN, dw) for u in units]
    pier = 0.55
    free = (b - a) - sum(ws) - pier * (len(units) + 1)
    if free < 0:
        free = 0.0
    g = rng.gamma(4.0, 1.0, len(units) + 1)
    g[0] *= 1.4
    g[-1] *= 1.4
    gaps = pier + free * g / g.sum()
    out, x = [], a
    for i, w in enumerate(ws):
        x += gaps[i]
        out.append(x + w / 2)
        x += w
    return out


def columns_to_openings(cols, levels, flats, rng, upper, WIN, dw):
    """[(centre m, symbol)] -> openings [{"x", "fl", "kind", "sym", "balc_w"}] for every floor"""
    ops = []
    for x, sym, flip in cols:
        if sym == "Q":                                                 # balcony door + living window, one balcony
            wT = WIN["T2"][0]
            wQ = width_of("Q", WIN, dw)
            sg = -1.0 if flip else 1.0
            xp = x - sg * (wQ / 2 - wT / 2)
            for fl in range(levels):
                kl = "W2" if fl else "W3"                              # the living window: wider on the ground
                xl = xp + sg * (wT / 2 + 0.5 + WIN[kl][0] / 2)
                wB = wT + 0.5 + WIN["W2"][0] + 0.6                     # balcony: across door and window
                ops.append({"x": xp, "sym": "Q", "fl": fl, "kind": "T2", "balc_w": wB if fl else None,
                            "balc_c": xp + sg * (wB / 2 - wT / 2 - 0.3)})
                ops.append({"x": xl, "sym": "Q", "fl": fl, "kind": kl})
            continue
        if sym == "D":
            ops.append({"x": x, "sym": "D", "fl": 0, "kind": "DOOR"})
            if flats:                                                  # stair windows at the landings (with 3+
                for k in range(1 if levels >= 3 else 0, levels):       # storeys none right over the entrance:
                    ops.append({"x": x, "sym": "D", "fl": k + 0.5, "kind": "WT"})   # it sat on the next one)
            elif levels > 1:
                ops.append({"x": x, "sym": "D", "fl": 0.5 if rng.random() < 0.5 else 1, "kind": "WT"})
            continue
        up = upper.get(round(x, 3), UNITS[sym][1])
        for fl in range(levels):
            ops.append({"x": x, "sym": sym, "fl": fl, "kind": UNITS[sym][0] if fl == 0 else up})
    return ops


def plan(L, role, htype, levels, rng, WIN, dw, entrances=(), mirror=False, margin=0.6):
    """one wall's openings: [{"x": metres along the wall, "fl": floor (x.5 = landing), "kind", "sym"}]
    entrances: positions (m along the wall) of OSM entrances on it (front)"""
    flats = htype == "flats"
    a, b = margin, L - margin
    if b - a < 0.9:
        return []
    door = role == "front"
    if role == "front2":                                              # facing the street, no entrance on it
        role = "front"
    if flats and role in ("front", "back"):
        bay = bay_for(L, htype, role)
        n_sec = len(entrances) if role == "front" and len(entrances) > 1 else max(1, int(round(L / rng.uniform(10.5, 13.5))))
        n_sec = max(1, min(n_sec, int(L // 9.0) or 1))
        if levels <= 2 and not (role == "front" and len(entrances) > 1):
            n_sec = 1                                                  # 1-2 storeys: one stairwell, one door
            #                                                            (unless OSM has more entrances on it)
        edges = np.linspace(a, b, n_sec + 1)
        half = pick(LAYOUTS[("flats", role)], rng).split()            # from the middle outwards, the same in
        other = half if rng.random() < 0.75 else pick(LAYOUTS[("flats", role)], rng).split()   # every section
        cols = []
        for k in range(n_sec):
            s0, s1 = edges[k], edges[k + 1]
            c = (s0 + s1) / 2
            if role == "front" and len(entrances) == n_sec:
                c = float(np.clip(sorted(entrances)[k], s0 + 1.5, s1 - 1.5))
            core = width_of("D", WIN, dw) / 2 if door else 0.2
            mw_r = (s1 - c) / bay - (0.5 if door else 0.0)             # the stairs take half a column each side
            mw_l = (c - s0) / bay - (0.5 if door else 0.0)
            right = cap(fit(fill(half, s1 - c - core, WIN, dw, rng, role, "flats", 0.5, outer=True, maxw=mw_r),
                            s1 - c - core, WIN, dw, 0.5), mw_r)
            xr = spread(right, c + core, s1, WIN, dw, rng)
            if other == half and min(c - s0, s1 - c) > 0 and abs((c - s0) - (s1 - c)) < 0.5:
                left, xl = right, [2 * c - x for x in xr]              # mirrored about the stairs
            else:
                left = cap(fit(fill(other, c - core - s0, WIN, dw, rng, role, "flats", 0.5, outer=True, maxw=mw_l),
                               c - core - s0, WIN, dw, 0.5), mw_l)
                xl = [2 * c - x for x in spread(left, c + core, c + (c - s0), WIN, dw, rng)]
            if door:
                cols.append((c, "D", False))
            cols += [(x, u, False) for x, u in zip(xr, right)] + [(x, u, True) for x, u in zip(xl, left)]
        if not cols or (door and len(cols) == 1):                     # a short wall: one column in the middle
            one = fit(["P" if role == "back" else "B"], b - a, WIN, dw, 0.3)
            cols += [((a + b) / 2 if not door else (a + b) / 2 + (b - a) / 4, one[0], False)] if one and not door else []
        return columns_to_openings(cols, levels, True, rng, {}, WIN, dw)
    units = pick(LAYOUTS[(htype, role)], rng).split()
    if door and "D" not in units:
        units = units + ["D"]
    if not door:
        units = [u for u in units if u != "D"] or pick(LAYOUTS[(htype, "side")], rng).split()
    if mirror:
        units = units[::-1]
    maxw = L / bay_for(L, htype, role) if flats or L >= CAP_FROM else None
    units = fit(fill(units, b - a, WIN, dw, rng, "front" if role == "front" else role, htype, maxw=maxw), b - a, WIN, dw, 0.55)
    if maxw is not None:
        units = cap(units, maxw)
    xs = spread(units, a, b, WIN, dw, rng)
    if door and entrances and "D" in units:                 # the door where OSM has the entrance
        i = units.index("D")
        e = min(entrances, key=lambda v: abs(v - xs[i]))
        if abs(e - xs[i]) < 2.5:
            xs[i] = float(np.clip(e, a + dw / 2, b - dw / 2))
    upper = {}
    for x, u in zip(xs, units):                                        # the room above: often not the same
        if u == "K":
            upper[round(x, 3)] = "WS" if rng.random() < 0.45 else "W2"
        elif u in ("L", "G"):
            upper[round(x, 3)] = "W2" if rng.random() < 0.75 else ("T1" if rng.random() < 0.5 else "W3")
        elif u == "P":
            upper[round(x, 3)] = "W2" if rng.random() < 0.6 else "T1"
    return columns_to_openings([(x, u, False) for x, u in zip(xs, units)], levels, False, rng, upper, WIN, dw)
