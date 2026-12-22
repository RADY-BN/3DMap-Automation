r"""
cc0.py - photo materials (CC0, ambientCG.com: free for any use, no credit needed) for the procedural houses and
garages (house.py, garages.py): render, clinker, roof tiles, slate, wood, terrace paving, concrete.

Once, outside Blender (the downloaded ambientCG 1K-JPG folders -> textures\cc0, AO baked into the colour):
    python procedural\cc0.py prepare <folder with the unzipped ambientCG sets>

In Blender, garages.material() asks material(kind, colour) here first. A kind has one or more photo sets; the one
closest to the wanted colour is taken and its colour brought to it:
    tint    render / concrete: the photo's light and shade (detail) times the colour
    shift   brick / tiles / wood / paving: the photo as it is, its mean colour moved to the wanted one
Since 2026-12-08 (garages.SHARED) a set is ONE material for every colour (shared_material): the colour is the
mesh's tint attribute and the shader does the tint / shift; before, each colour got its own colour texture and
material (material(), still used when SHARED is off). Normal and roughness maps are shared by all colours of a set. Every set says how many metres one texture covers (uv in metres:
garages.Builder scales a face's UVs by that).
Without textures\cc0 (or a kind not listed) garages.py's own (code-made) textures are used.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]                         # the Automation folder (this script is in procedural)
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]   # (scripts in procedural\, data\, trellis\)
DIR = HERE / "textures" / "cc0"

# photo sets: name -> (metres the texture covers (u, v), how to colour it, AO strength, contrast)
SETS = {
    "Plaster001": ((2.0, 2.0), "tint", 0.0, 1.0),          # fine render (Reibeputz)
    "Plaster003": ((1.2, 1.2), "tint", 0.0, 0.9),          # rough / scratch render (Kratzputz), plinths
    "PaintedPlaster017": ((2.4, 1.2), "tint", 0.0, 1.4),   # smooth painted render (modern)
    "Concrete034": ((1.6, 0.8), "tint", 0.0, 0.8),
    "Bricks054": ((1.05, 1.05), "shift", 0.45, 1.0),       # red-brown mixed clinker
    "Bricks058": ((1.05, 1.05), "shift", 0.45, 1.0),       # anthracite clinker
    "Bricks059": ((1.05, 1.05), "shift", 0.45, 1.0),       # red brick
    "Bricks093": ((2.1, 1.05), "shift", 0.45, 1.0),        # light long-format brick
    "Bricks009": ((1.95, 1.95), "shift", 0.45, 1.0),       # small red bricks (~5 cm courses)
    "Bricks027": ((1.75, 1.75), "shift", 0.45, 1.0),       # blue-red mixed clinker (Blaubunt)
    "Bricks051": ((1.25, 1.25), "shift", 0.45, 1.0),       # orange-red, wide light joints
    "Bricks055": ((1.05, 1.05), "shift", 0.45, 1.0),       # brown-grey mixed clinker, light joints
    "Bricks057": ((1.05, 1.05), "shift", 0.45, 1.0),       # brown clinker
    "Bricks060": ((1.05, 1.05), "shift", 0.45, 1.0),       # white brick
    "Bricks061": ((1.05, 1.05), "shift", 0.45, 1.0),       # grey (Kalksandstein)
    "Bricks072": ((1.5, 0.75), "shift", 0.45, 1.0),        # yellow, large format
    "Bricks081A": ((1.5, 1.5), "shift", 0.45, 1.0),        # yellow / orange mixed, thin format
    "Bricks082A": ((1.5, 1.5), "shift", 0.45, 1.0),        # dark red-brown, thin format
    "Bricks086": ((2.6, 1.3), "shift", 0.45, 1.0),         # red, thin format
    "Bricks105": ((2.4, 1.2), "shift", 0.45, 1.0),         # beige long format
    "Bricks008": ((1.65, 1.65), "shift", 0.5, 1.0),        # stone: light ashlar (limestone)
    "Bricks063": ((2.4, 2.4), "shift", 0.5, 1.0),          # stone: beige slab cladding
    "Bricks065": ((1.5, 1.5), "shift", 0.5, 1.0),          # stone: light / grey banded slabs
    "Bricks083": ((3.0, 1.5), "shift", 0.5, 1.0),          # stone: layered limestone rubble (Bruchstein)
    "Bricks084": ((2.4, 1.2), "shift", 0.5, 1.0),          # stone: beige rubble
    "Bricks089": ((2.2, 1.1), "shift", 0.5, 1.0),          # stone: dark rubble (plinths)
    "Bricks108A": ((2.4, 2.4), "shift", 0.5, 1.0),         # stone: grey limestone, squared
    "Bricks110A": ((2.4, 2.4), "shift", 0.5, 1.0),         # stone: sandstone, squared
    "RoofingTiles011A": ((2.9, 2.9), "shift", 0.75, 1.0),  # interlocking clay tiles, red
    "RoofingTiles012A": ((2.9, 2.9), "shift", 0.75, 1.0),  # flat clay tiles
    "RoofingTiles013A": ((2.9, 2.9), "shift", 0.75, 1.0),  # glazed black tiles
    "RoofingTiles014A": ((2.9, 2.9), "shift", 0.75, 1.0),  # pan tiles (Hohlpfanne)
    "RoofingTiles003": ((2.0, 2.0), "shift", 0.55, 1.0),   # slate
    "WoodSiding008": ((2.0, 2.0), "shift", 0.5, 1.0),
    "Planks019": ((1.6, 1.6), "shift", 0.5, 1.0),          # decking
    "PavingStones029": ((1.6, 1.6), "shift", 0.6, 1.0),    # concrete slabs 40 x 40
    "PavingStones071": ((1.0, 1.0), "shift", 0.6, 1.0),    # interlocking pavers (Verbundpflaster)
    "PavingStones086": ((1.6, 1.6), "shift", 0.6, 1.0),    # clinker pavers
}
# kinds (as garages.py / house.py name them) -> the sets that may serve them
KINDS = {
    "plaster": ["Plaster001"], "plaster_rough": ["Plaster003"], "plaster_smooth": ["PaintedPlaster017"],
    "plinth": ["Plaster003"], "concrete": ["Concrete034"],
    "brick": ["Bricks054", "Bricks058", "Bricks059", "Bricks093", "Bricks009", "Bricks027", "Bricks051", "Bricks055",
              "Bricks057", "Bricks060", "Bricks061", "Bricks072", "Bricks081A", "Bricks082A", "Bricks086", "Bricks105"],
    "stone": ["Bricks008", "Bricks063", "Bricks065", "Bricks083", "Bricks084", "Bricks089", "Bricks108A", "Bricks110A"],
    "tiles": ["RoofingTiles011A", "RoofingTiles012A", "RoofingTiles013A", "RoofingTiles014A"],
    "tiles_pan": ["RoofingTiles014A"], "tiles_flat": ["RoofingTiles012A"], "slate": ["RoofingTiles003"],
    "siding": ["WoodSiding008"], "decking": ["Planks019"],
    "paving_slab": ["PavingStones029"], "paving_lock": ["PavingStones071"], "paving_brick": ["PavingStones086"],
}
RES = {"color": 1024, "normal": 1024, "rough": 512}            # (as prepared on disk)
LOAD_RES = 512          # 2026-12-08: colour + normal maps are scaled to this when used (lighter; 1-6 mm a pixel)
ROUGH_MAPS = False      # False: one roughness value per set (the mean of its map) instead of the map
ROUGH_MIN = {"RoofingTiles013A": 0.55, "RoofingTiles011A": 0.5, "RoofingTiles012A": 0.5, "RoofingTiles014A": 0.5,
             "RoofingTiles003": 0.45, "PavingStones029": 0.55, "PavingStones071": 0.55, "PavingStones086": 0.55}


def lum(a):
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


# ----------------------------------------------------------------------------- prepare (once, plain python)

def _blur(a, r):
    """box blur that wraps round (textures tile)"""
    out = a.copy()
    for ax in (0, 1):
        c = np.cumsum(np.concatenate([out.take(range(-r - 1, 0), ax), out, out.take(range(0, r), ax)], ax), ax)
        n = out.shape[ax]
        idx = np.arange(n)
        out = (c.take(idx + 2 * r + 1, ax) - c.take(idx, ax)) / (2 * r + 1)
    return out


def prepare(src):
    """every set in SETS that has a folder in src (sets already prepared stay as they are)"""
    from PIL import Image
    src = Path(src)
    DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads((DIR / "sets.json").read_text(encoding="utf-8")) if (DIR / "sets.json").exists() else {}
    for name, (size, mode, ao_k, _) in SETS.items():
        d = src / name
        if not d.is_dir():
            continue
        pick = lambda key: next(iter(sorted(d.glob(f"*_{key}.jpg"))), None)   # noqa: E731
        col = np.asarray(Image.open(pick("Color")).convert("RGB"), np.float32) / 255
        h, w = col.shape[:2]
        aop = pick("AmbientOcclusion")
        if aop is not None:
            ao = np.asarray(Image.open(aop).convert("L").resize((w, h)), np.float32) / 255
        else:                                                          # no AO: cavities from the height map
            disp = np.asarray(Image.open(pick("Displacement")).convert("L").resize((w, h)), np.float32) / 255
            ao = np.clip(1 + 4 * (disp - _blur(disp, max(2, w // 64))), 0, 1)
        col = col * (1 - ao_k + ao_k * ao)[..., None]
        out = DIR / name
        out.mkdir(exist_ok=True)
        rw = RES["color"]
        rh = int(round(rw * h / w))
        Image.fromarray((np.clip(col, 0, 1) * 255 + 0.5).astype(np.uint8)).resize((rw, rh), Image.LANCZOS) \
            .save(out / "color.jpg", quality=92)
        Image.open(pick("NormalGL")).convert("RGB").resize((RES["normal"], int(round(RES["normal"] * h / w))),
                                                           Image.LANCZOS).save(out / "normal.jpg", quality=95)
        rough = np.asarray(Image.open(pick("Roughness")).convert("L").resize(
            (RES["rough"], int(round(RES["rough"] * h / w))), Image.LANCZOS), np.float32) / 255
        lo = ROUGH_MIN.get(name, 0.5)                                  # (glazed tiles must not read as sheet metal)
        rough = lo + (1 - lo) * rough
        Image.fromarray((rough * 255 + 0.5).astype(np.uint8)).save(out / "rough.jpg", quality=92)
        meta[name] = {"size_m": size, "mode": mode, "mean": [round(float(v), 4) for v in col.reshape(-1, 3).mean(0)],
                      "source": f"https://ambientcg.com/a/{name}", "licence": "CC0 1.0"}
        print(f"{name}: {w} x {h} -> {out}")
    (DIR / "sets.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (DIR / "LICENCE.txt").write_text(
        "Photo materials from ambientCG.com (Lennart Demes), licensed CC0 1.0 Universal (public domain):\n"
        "free for any use, commercial too, no attribution required. https://docs.ambientcg.com/license/\n"
        + "\n".join(f"  {n}: https://ambientcg.com/a/{n}" for n in SETS if n in meta) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- Blender side

_ARR, _META = {}, None


def available():
    return (DIR / "sets.json").exists()


def meta():
    global _META
    if _META is None:
        _META = json.loads((DIR / "sets.json").read_text(encoding="utf-8")) if available() else {}
    return _META


def split(kind):
    """'brick.Bricks082A' -> ('brick', 'Bricks082A'): a kind with its set chosen (house.style_plan); 'brick' -> (.., None)"""
    base, _, s = kind.partition(".")
    return base, (s or None)


def has(kind):
    base, s = split(kind)
    if not available() or base not in KINDS:
        return False
    return (s in meta()) if s else any(x in meta() for x in KINDS[base])


def colour_dist(n, colour):
    m = np.asarray(meta()[n]["mean"], float)
    c = np.asarray(colour, float)
    dl = (lum(c[None])[0] - lum(m[None])[0]) * 2.0                     # lightness counts most, then the hue
    ch = (c / max(c.sum(), 1e-3)) - (m / max(m.sum(), 1e-3))
    grey = float(np.ptp(c)) < 0.075
    odd = n.startswith("Roofing") and grey != (float(np.ptp(m)) < 0.075)      # (2026-12-22) grey tiles from the grey photo, red
    return dl * dl + 4.0 * float(ch @ ch) + (10.0 if odd else 0.0)            # ones from a red one: else a tint is left


def ranked(kind, colour):
    """the sets of a kind, the closest to the colour first"""
    return sorted((n for n in KINDS[split(kind)[0]] if n in meta()), key=lambda n: colour_dist(n, colour))


def variant(kind, colour):
    """the set of a kind: the one chosen ('brick.Bricks082A'), else the one whose own colour is closest to the
    wanted one (brick, tiles) -> (name, size_m)"""
    base, s = split(kind)
    if s is None:
        sets = [n for n in KINDS[base] if n in meta()]
        s = sets[0] if len(sets) == 1 else ranked(base, colour)[0]
    return s, tuple(meta()[s]["size_m"])


def _pixels(path, n_ch):
    """an image file -> float array (rows bottom-up, as Blender stores them), values as stored (sRGB for colour)"""
    import bpy
    img = bpy.data.images.load(str(path), check_existing=False)
    w, h = img.size
    a = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(a)
    bpy.data.images.remove(img)
    return a.reshape(h, w, 4)[..., :n_ch]


def _source(name):
    if name not in _ARR:
        _ARR[name] = _pixels(DIR / name / "color.jpg", 3)
    return _ARR[name]


def coloured(name, colour):
    """the set's colour texture brought to colour (sRGB 0-1) -> rgb array"""
    size, mode, _, contrast = SETS[name]
    base = _source(name)
    c = np.asarray(colour, np.float32)
    if mode == "tint":                                                 # render: little colour detail, 512 px
        L = lum(base)                                                  # (the shared 1K normal map keeps the grain)
        L = 0.25 * (L[0::2, 0::2] + L[1::2, 0::2] + L[0::2, 1::2] + L[1::2, 1::2])
        d = 1 + contrast * (L / max(float(L.mean()), 1e-3) - 1)
        return np.clip(c[None, None, :] * d[..., None], 0, 1)
    m = base.reshape(-1, 3).mean(0)
    gain = np.clip(c / np.maximum(m, 1e-3), 0.35, 2.6)
    return np.clip(base * gain[None, None, :], 0, 1)


def _data_image(name, path, shrink=False):
    import bpy
    img = bpy.data.images.get(name)
    if img is None:
        img = bpy.data.images.load(str(path), check_existing=False)
        img.name = name
        img.colorspace_settings.is_data = True
        if shrink:
            _shrink(img)
        img.pack()
    return img


def material(kind, colour, name, make_image):
    """the photo material of kind in colour (a Principled BSDF with colour, normal and roughness maps)
    make_image(name, rgb) -> a packed bpy image (garages._image). -> (material, size_m)"""
    import bpy
    sname, size = variant(kind, colour)
    m = bpy.data.materials.get(name)
    if m is not None:
        return m, size
    m = bpy.data.materials.new(name)
    rgb = coloured(sname, colour)
    m.diffuse_color = (*[float(v) for v in rgb.reshape(-1, 3).mean(0) ** 2.2], 1.0)
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    nt = m.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        return m, size
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = make_image(name, rgb)
    tex.location = (-600, 300)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    rt = nt.nodes.new("ShaderNodeTexImage")
    rt.image = _data_image(f"cc0_{sname}_rough", DIR / sname / "rough.jpg")
    rt.location = (-600, 0)
    nt.links.new(rt.outputs["Color"], bsdf.inputs["Roughness"])
    nx = nt.nodes.new("ShaderNodeTexImage")
    nx.image = _data_image(f"cc0_{sname}_normal", DIR / sname / "normal.jpg")
    nx.location = (-600, -300)
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.location = (-300, -300)
    nt.links.new(nx.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    m["cc0"] = sname
    return m, size


def _lin1(v):
    return ((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92


HALF_LIN = _lin1(0.5)


def shared_material(kind, colour, make_image):
    """the photo material of kind for ALL colours (2026-12-08): the set is picked by the colour as before, the
    colour itself comes from the mesh's tint attribute (garages.Builder.to_mesh):
        tint    render / concrete: a grey detail image (the photo's light and shade d, stored as d / 2) x colour
        shift   brick / tiles / wood / paving: the photo x colour / the set's mean colour (gain 0.35-2.6 as before)
    Same result as coloured() (up to the sRGB curve), but one material and one image per set instead of one per
    colour. -> material"""
    import bpy
    import garages
    base = split(kind)[0]
    sname, _ = variant(kind, colour)
    name = f"cc0_{base}.{sname}_tint"
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    m["kind"], m["cc0"], m["shared"] = base, sname, 1
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    size, mode, _, contrast = SETS[sname]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.location = (-1150, 300)
    if mode == "tint":
        img = bpy.data.images.get(f"cc0_{sname}_detail")
        if img is None:
            L = lum(_source(sname))
            L = 0.25 * (L[0::2, 0::2] + L[1::2, 0::2] + L[0::2, 1::2] + L[1::2, 1::2])
            d = 1 + contrast * (L / max(float(L.mean()), 1e-3) - 1)
            img = make_image(f"cc0_{sname}_detail", np.repeat(np.clip(d * 0.5, 0, 1)[..., None], 3, -1))
        tex.image = img
        nt.links.new(garages.tint_nodes(nt, tex.outputs["Color"], None, 1.0 / HALF_LIN), bsdf.inputs["Base Color"])
    else:
        img = bpy.data.images.get(f"cc0_{sname}_color")
        if img is None:
            img = bpy.data.images.load(str(DIR / sname / "color.jpg"), check_existing=False)
            img.name = f"cc0_{sname}_color"
            _shrink(img)
            img.pack()
        tex.image = img
        mean = _source(sname).reshape(-1, 3).mean(0)
        ml = np.array([_lin1(float(v)) for v in mean])
        vc = nt.nodes.new("ShaderNodeVertexColor")
        vc.layer_name = garages.TINT
        vc.location = (-1150, 650)
        div = nt.nodes.new("ShaderNodeVectorMath")                    # gain = colour / the set's mean (linear)
        div.operation = "DIVIDE"
        div.inputs[1].default_value = tuple(float(v) for v in np.maximum(ml, 1e-4))
        div.location = (-900, 650)
        nt.links.new(vc.outputs["Color"], div.inputs[0])
        lo = nt.nodes.new("ShaderNodeVectorMath")
        lo.operation = "MAXIMUM"
        lo.inputs[1].default_value = (_lin1(0.35),) * 3
        lo.location = (-700, 650)
        nt.links.new(div.outputs["Vector"], lo.inputs[0])
        hi = nt.nodes.new("ShaderNodeVectorMath")
        hi.operation = "MINIMUM"
        hi.inputs[1].default_value = (4.0 ** 2.2,) * 3
        hi.location = (-500, 650)
        nt.links.new(lo.outputs["Vector"], hi.inputs[0])
        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
        mul.inputs[0].default_value = 1.0
        mul.clamp_result = True
        mul.location = (-300, 500)
        nt.links.new(tex.outputs["Color"], mul.inputs[6])
        nt.links.new(hi.outputs["Vector"], mul.inputs[7])
        nt.links.new(mul.outputs[2], bsdf.inputs["Base Color"])
    if ROUGH_MAPS:
        rt = nt.nodes.new("ShaderNodeTexImage")
        rt.image = _data_image(f"cc0_{sname}_rough", DIR / sname / "rough.jpg")
        rt.location = (-600, 0)
        nt.links.new(rt.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = rough_mean(sname)
    nx = nt.nodes.new("ShaderNodeTexImage")
    nx.image = _data_image(f"cc0_{sname}_normal", DIR / sname / "normal.jpg", shrink=True)
    nx.location = (-600, -300)
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.location = (-300, -300)
    nt.links.new(nx.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    m.diffuse_color = (*[float(v) for v in ml], 1.0) if mode != "tint" else (0.6, 0.6, 0.6, 1.0)
    return m


def _shrink(img):
    """scale an image down to LOAD_RES (the longer side) before it is packed"""
    w, h = img.size
    k = LOAD_RES / max(w, h)
    if k < 1.0:
        img.scale(max(1, int(round(w * k))), max(1, int(round(h * k))))


_ROUGH = {}


def rough_mean(sname):
    """the mean roughness of a set (its map, as prepared: the floor ROUGH_MIN already in it)"""
    if sname not in _ROUGH:
        _ROUGH[sname] = float(_pixels(DIR / sname / "rough.jpg", 1).mean())
    return _ROUGH[sname]


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "prepare":
        prepare(sys.argv[2])
    else:
        sys.exit("python procedural\\cc0.py prepare <folder with the unzipped ambientCG sets>")
