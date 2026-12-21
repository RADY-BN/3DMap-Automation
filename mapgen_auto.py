r"""
mapgen_auto.py - OSM building -> finished 3D model, every program started and closed in turn.

    python mapgen_auto.py --check                      are all programs and folders where they should be?
    python mapgen_auto.py way/255378538                the Paderborn Dom, all steps
    python mapgen_auto.py way/255378538 way/37971666   several buildings (ids from openstreetmap.org)
    python mapgen_auto.py 51.71866,8.75469             the building at this point (latitude,longitude; also
                                                       "51.71866 8.75469"), several points work too
    python mapgen_area.py lieth --bbox ...             a whole area (lat/lon box) with a few reused models
    python mapgen_auto.py --list                       the buildings made so far and how far each one is
    python data\nrw_building.py --find Rathaus              look up the id of a building by its name

Windows Python, in the Automation folder. The steps (all buildings go through one step, then the next step
starts, so every program is loaded once):

  1 prepare   nrw_building.py: OSM outline + tags, the building cut out of the NRW 3D-Mesh (real size and place)
              stands.py: its real height above the terrain (NRW nDOM) - an outline with nothing building-high on
              it, a low small one (garage, container, low roof) or a strip on a taller building's wall (canopy,
              balconies) is not made (--keep way/<id> makes it anyway); a low one that is a garage / carport
              or stands against a neighbour gets a plain block instead (filler.py, ~20 triangles, door to the
              street), so a row of houses has no hole
              render_views.py (Blender): 4 corner pictures of that cut-out, one is chosen           no GPU model
  2 qwen      ComfyUI is started, TRELLIS.2\qwen_views.py --redraw turns the chosen (blurry) picture into a sharp
              one: shape and layout kept, detail drawn new, the storeys kept (--storeys / --roof-storeys / --roof
              from OSM: at least that many rows of windows, more where the picture shows more); ComfyUI is
              closed. recolor.py (Blender) then gives it the real colours of the rendered picture back, region by
              region.
  3 trellis   WSL: TRELLIS.2\trellis_lod2.py --follow 0 --fit-axes makes the model from that ONE picture and puts
              it onto the cut-out (size, turn, place, then length / width / height each on their own); WSL is
              closed again. Buildings over 50 m are tried at "ultra" first (finer grid: windows), then "high".
              snap_turn.py then turns the model about up so its walls run like the OSM outline's (the turn from
              the cut-out can miss by 20-30 deg when the cut-out is messy); size and place stay.
  4 join      row_join.py (Blender): a building that shares a wall with a neighbour (row houses: the OSM outlines
              touch; nrw_building.py lists them, cuts the NRW cut-out there and render_views.py closes that side
              in the pictures) is put onto its OSM outline (and, with --join-args "--types <row>", made from one
              of the row's house types and recoloured); equally high neighbours get one roof height. Run all
              neighbours in one command so they are joined to each other. Others are left as they are.
              The model is NOT cut here (row_join --phase fit): the low poly is made from the whole house and
              cut afterwards (5), so the closing wall is never torn by the reduction.            no GPU model
  5 lowpoly   Blender: TRELLIS.2\blender_lowpoly.py makes the light version, at most --lowpoly-density
              triangles per m2 for ordinary buildings. Row houses: then row_join.py --phase cut stretches the
              low poly to 5 cm past each shared wall, cuts it exactly there and closes it with a wall made from
              the cut's own outline (the uncut low poly stays in work\lowpoly\<name>_lowpoly_uncut.glb).
              Last, lowpoly_fix.py gives those closing walls the house's own wall texture (not one grey / black
              texel) and closes holes (see-through windows, gaps at the cut); --no-lowpoly-fix leaves it out

Result per building, in buildings\<name>\  (name = way_<id>_<OSM name>, or --as dom for one building):
    <name>.glb             the model: metres, X east / Y up / -Z north, (0,0,0) = middle of the OSM outline on the
                           ground - so it needs no turn and no scale, only the place from the json
    <name>_lowpoly.glb     the light version (same frame)
    <name>.json            OSM id and tags, where (0,0,0) is (UTM 32, lat/lon, height), size, what was used
    work\                  cut-out, pictures (views\ = the 4 rendered, clean\ = Qwen's, photo\ = what TRELLIS
                           gets), logs\, in-between files

A run that stopped (or a step that failed) goes on where it was: run the same command again. What is there is
skipped. ComfyUI and WSL are only closed if this script started them; a ComfyUI that was already open is asked to
unload its models instead.

Options
    --steps prepare qwen    only these steps        --from trellis   this step and the ones after it
    --redo qwen trellis     make these again even if their result is there (the steps after them too)
    --view 220              take the picture from this side instead of the chosen one (a compass bearing of the
                            camera as in the file names, or n e s w ne se sw nw; nearest of the 4 is taken);
                            the 4 pictures are in work\views, views.json says why one was chosen. Qwen, TRELLIS
                            and the low poly are then made again from that picture.
    --as dom                short name for the files (one building)
    --qwen clean            Qwen only cleans the picture and keeps the building as it is (default: redraw)
    (facts)                 every Qwen prompt also gets facts about the building from open data (describe.py,
                            saved in work\describe.json): the era of the houses around it (Zensus 2022), its
                            width and depth, roof pitch, eaves and ridge height and which way the ridge runs (NRW
                            LoD2); storeys from the eaves when OSM has none. --no-describe leaves them out
    --style postwar         building style of the detail Qwen draws (redraw / faithful). Default: from the era
                            (before 1919 oldtown, 1919-49 de, 1950s rebuilt, 1960s-70s postwar, 1980s-2000s late,
                            2010+ modern; landmarks de). Or: de, oldtown, rebuilt, postwar, late, modern, none, or
                            your own sentence in quotes. Pictures already drawn are kept: add --redo qwen to draw
                            them again
    --qwen faithful         sharp like redraw, but Qwen invents nothing (no half-timbering, trims, balconies ...
                            the scan does not show). To compare with redraw, make them in another folder:
                            --root buildings_faithful (prepare runs again there, ~10 s per building)
    --all                   every building in buildings\
    --quality auto          TRELLIS preset: auto (ultra over 50 m, else high) / draft / game / high / ultra
    --seed 42               another version from the same picture
    --colours qwen          keep Qwen's colours (default: real = pulled back to the rendered picture's)
    --qwen-args "..."       passed on to qwen_views.py, e.g. --qwen-args "--no-lightning --seed 7"
    --trellis-args "..."    passed on to trellis_lod2.py, e.g. --trellis-args "--yaw 180"
    --join-args "..."       passed on to row_join.py, e.g. --join-args "--max-stretch 0.2 --no-seam"
    --lowpoly-args "..."    passed on to blender_lowpoly.py, e.g. --lowpoly-args "--error 0.001"
    --lowpoly-density 25    ordinary buildings (not > 600 m2 / 20 m): low poly at most 25 triangles per m2 of
                            outside surface (Schillerstrasse row: 4,100 middle, 6,600 end house); 0 = no cap
    --no-turn-snap          keep TRELLIS' own turn (no snap_turn.py; it can be run alone later, see its help)
    --no-fit-place          no fit_place.py after snap_turn (turn checked against the photo's camera, size fitted
                            onto the OSM outline)
    --refit                 fit_place.py on models already made (no new TRELLIS run), then join / low poly again
                            where it changed something, e.g. python mapgen_auto.py way/124554357 way/243530579 --refit
    --no-filler             a low garage / carport / gap in a row gets no plain block (filler.py) either
    --keep way/261754971    make these even if stands.py says they are no building of their own
                            (python data\stands.py --all lists what it says for every building)
    --keep-open             do not close ComfyUI / WSL afterwards
    --dry-run               only print what would be run
Folders and programs are found by themselves (next to the Automation folder: TRELLIS.2, 3DMap,
ImageGen\ComfyUI_windows_portable; Blender in Program Files); other places: --trellis-dir, --comfy-dir, --blender,
--nrw-script, --wsl-distro, --conda-env, --comfy-url.
"""
import argparse
import glob
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE / d) for d in ("", "procedural", "data", "trellis")) if p not in sys.path]   # (scripts in procedural\, data\, trellis\)
import stands                                                  # noqa: E402  (next to this script)
BASE = HERE.parent
STEPS = ["prepare", "qwen", "trellis", "join", "lowpoly"]
COMPASS = {"n": 0, "ne": 45, "e": 90, "se": 135, "s": 180, "sw": 225, "w": 270, "nw": 315}
BIG = 50.0                       # metres: above this TRELLIS' 1024 grid is too coarse for windows -> "ultra" first
WSL_NOISE = ("bash: cannot set terminal process group", "bash: no job control in this shell")


def log(*a):
    print(*a, flush=True)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def wsl_path(p):
    p = str(Path(p).resolve())
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    return f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/") if m else p.replace("\\", "/")


def run(cmd, logfile, cwd=None, drop=(), dry=False, env=None):
    """run a program, show its output live and keep it in logfile; returns the exit code"""
    shown = cmd if isinstance(cmd, str) else subprocess.list2cmdline([str(c) for c in cmd])
    if dry:
        log(f"    would run: {shown}")
        return 0
    Path(logfile).parent.mkdir(parents=True, exist_ok=True)
    e = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", **(env or {}))
    with open(logfile, "ab") as lf:
        lf.write(f"\n===== {now()}  {shown}\n".encode("utf-8"))
        try:
            p = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=e, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, bufsize=0)
        except OSError as ex:
            lf.write(f"could not start: {ex}\n".encode("utf-8"))
            log(f"    could not start {cmd[0]}: {ex}")
            return 127
        buf = b""
        while True:
            chunk = p.stdout.read(1024)
            if not chunk:
                break
            lf.write(chunk)
            lf.flush()
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for ln in lines:
                t = ln.decode("utf-8", "replace").rstrip("\r")
                t = t.rsplit("\r", 1)[-1] if "\r" in t else t          # a progress line: only its last state
                if t.strip() and not t.startswith(drop):
                    print("    " + t, flush=True)
        t = buf.decode("utf-8", "replace").rsplit("\r", 1)[-1].strip()
        if t and not t.startswith(drop):
            print("    " + t, flush=True)
        return p.wait()


# ----------------------------------------------------------------------------- where everything is

def find_blender(given):
    if given:
        return Path(given)
    if os.environ.get("BLENDER"):
        return Path(os.environ["BLENDER"])
    found = []
    for root in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramW6432", "")):
        for exe in glob.glob(os.path.join(root, "Blender Foundation", "Blender*", "blender.exe")) if root else []:
            ver = tuple(int(x) for x in re.findall(r"\d+", os.path.basename(os.path.dirname(exe))))
            found.append((ver, exe))
    if found:
        return Path(max(found)[1])
    w = shutil.which("blender")
    return Path(w) if w else None


class Setup:
    def __init__(self, a):
        self.trellis = Path(a.trellis_dir) if a.trellis_dir else BASE / "TRELLIS.2"
        self.comfy = Path(a.comfy_dir) if a.comfy_dir else BASE / "ImageGen" / "ComfyUI_windows_portable"
        self.nrw = Path(a.nrw_script) if a.nrw_script else next(
            (p for p in (HERE / "nrw_mesh.py", BASE / "3DMap" / "nrw_mesh.py") if p.is_file()),
            BASE / "3DMap" / "nrw_mesh.py")
        self.blender = find_blender(a.blender)
        self.root = Path(a.root) if a.root else HERE / "buildings"
        self.comfy_url = a.comfy_url.rstrip("/")
        self.wsl = a.wsl_exe
        self.distro = a.wsl_distro
        self.env = a.conda_env
        self.dry = a.dry_run
        self.keep_open = a.keep_open
        self._numpy = None

    def need(self, what):
        """stop with a clear message if something a step needs is missing"""
        checks = {
            "nrw": (self.nrw.is_file(), f"nrw_mesh.py not found ({self.nrw}) - give it with --nrw-script"),
            "blender": (bool(self.blender) and Path(self.blender).exists(),
                        f"Blender not found ({self.blender}) - give blender.exe with --blender"),
            "qwen": ((self.trellis / "qwen_views.py").is_file(), f"qwen_views.py not found in {self.trellis}"),
            "trellis": ((self.trellis / "trellis_lod2.py").is_file(), f"trellis_lod2.py not found in {self.trellis}"),
            "lowpoly": ((self.trellis / "blender_lowpoly.py").is_file() and (self.trellis / "remesh_compare.py").is_file(),
                        f"blender_lowpoly.py / remesh_compare.py (its vox_press code) not found in {self.trellis}"),
        }
        ok, msg = checks[what]
        if not ok:
            raise StepError(msg)

    def python_with_numpy(self):
        """the Python that runs nrw_building.py: this one if it has numpy, else Blender's own"""
        if self._numpy is None:
            r = subprocess.run([sys.executable, "-c", "import numpy"], capture_output=True)
            self._numpy = r.returncode == 0
        return self._numpy


class StepError(Exception):
    pass


# ----------------------------------------------------------------------------- ComfyUI

class Comfy:
    def __init__(self, s):
        self.s, self.proc, self.started, self.logfh = s, None, False, None

    def alive(self, timeout=3):
        try:
            with urllib.request.urlopen(self.s.comfy_url + "/system_stats", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def command(self):
        """how run_nvidia_gpu.bat starts ComfyUI, without the browser window"""
        d = self.s.comfy
        cmd = [r".\python_embeded\python.exe", "-s", r"ComfyUI\main.py", "--windows-standalone-build"]
        bat = d / "run_nvidia_gpu.bat"
        if bat.is_file():
            for ln in bat.read_text(encoding="utf-8", errors="replace").splitlines():
                if "main.py" in ln and not ln.strip().lower().startswith(("rem", "::")):
                    cmd = shlex.split(ln.strip(), posix=False)
                    break
        cmd[0] = str(d / cmd[0].replace("\\", os.sep).lstrip("." + os.sep)) if cmd[0].startswith(".") else cmd[0]
        cmd = [c.replace("\\", os.sep) if c.lower().endswith("main.py") else c for c in cmd]
        if "--disable-auto-launch" not in cmd:
            cmd.append("--disable-auto-launch")
        m = re.search(r":(\d+)$", self.s.comfy_url)
        if m and m.group(1) != "8188" and "--port" not in cmd:
            cmd += ["--port", m.group(1)]
        return cmd

    def start(self, logfile):
        if self.s.dry:
            log(f"    would start ComfyUI: {subprocess.list2cmdline(self.command())}  (in {self.s.comfy})")
            return
        if self.alive():
            log("  ComfyUI is already open - using it (it stays open afterwards)")
            return
        if not self.s.comfy.is_dir():
            raise StepError(f"ComfyUI folder not found ({self.s.comfy}) - give it with --comfy-dir, or start ComfyUI yourself")
        cmd = self.command()
        log(f"  starting ComfyUI ... (its output: {logfile})")
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        self.logfh = open(logfile, "ab")
        self.logfh.write(f"\n===== {now()}  {subprocess.list2cmdline(cmd)}\n".encode())
        self.logfh.flush()
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            self.proc = subprocess.Popen(cmd, cwd=str(self.s.comfy), stdout=self.logfh, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, creationflags=flags)
        except OSError as ex:
            raise StepError(f"ComfyUI could not be started ({ex})")
        self.started = True
        t0 = time.time()
        while not self.alive():
            if self.proc.poll() is not None:
                self.started = False
                raise StepError(f"ComfyUI stopped while starting (exit code {self.proc.returncode}) - see {logfile}")
            if time.time() - t0 > 600:
                self.stop()
                raise StepError(f"ComfyUI did not answer within 10 minutes - see {logfile}")
            time.sleep(2)
        log(f"  ComfyUI is up ({time.time() - t0:.0f} s)")

    def stop(self):
        if self.s.dry:
            return
        if self.started and self.proc and not self.s.keep_open:
            log("  closing ComfyUI ...")
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
            else:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.started = False
        elif self.alive():                                   # not ours (or --keep-open): at least free the GPU
            try:
                req = urllib.request.Request(self.s.comfy_url + "/free", method="POST",
                                             data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                             headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=20).read()
                log("  ComfyUI stays open; asked it to unload its models (frees the GPU for TRELLIS)")
                time.sleep(3)
            except Exception as ex:
                log(f"  ComfyUI stays open and did not unload its models ({ex}) - close it if TRELLIS runs out of GPU memory")
        if self.logfh:
            self.logfh.close()
            self.logfh = None


# ----------------------------------------------------------------------------- WSL

class Wsl:
    def __init__(self, s):
        self.s, self.was_running, self.distro = s, True, s.distro

    def _text(self, args):
        try:
            raw = subprocess.run([self.s.wsl] + args, capture_output=True, timeout=60).stdout
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return raw.decode("utf-16-le", "replace") if raw.count(b"\x00") > len(raw) // 4 else raw.decode("utf-8", "replace")

    def look(self):
        """which distro is used and whether it was running before this script touched it"""
        rows = []
        for ln in self._text(["-l", "-v"]).replace("\ufeff", "").splitlines()[1:]:
            m = re.match(r"^\s*(\*?)\s*(\S+)\s+(\S+)\s+(\d)\s*$", ln)
            if m:
                rows.append((m.group(2), m.group(3), bool(m.group(1))))
        if not rows:
            return False
        pick = next((r for r in rows if r[0] == self.distro), None) if self.distro else \
            next((r for r in rows if r[2]), rows[0])
        if pick is None:
            raise StepError(f"WSL has no distro called {self.distro} (there are: {', '.join(r[0] for r in rows)})")
        self.distro, self.was_running = pick[0], pick[1].lower() == "running"
        return True

    def command(self, bash):
        return [self.s.wsl] + (["-d", self.distro] if self.distro else []) + ["-e", "bash", "-ic", bash]

    def close(self):
        if self.s.dry or self.s.keep_open or self.was_running or not self.distro:
            return
        log(f"  closing WSL ({self.distro}) ...")
        subprocess.run([self.s.wsl, "--terminate", self.distro], capture_output=True)


# ----------------------------------------------------------------------------- one building

class Building:
    def __init__(self, s, name):
        self.s, self.name = s, name
        self.dir = s.root / name
        self.work = self.dir / "work"
        self.logs = self.work / "logs"
        self.guide = self.work / "guide" / f"{name}_guide.glb"
        self.views = self.work / "views"
        self.clean = self.work / "clean"
        self.photos = self.work / "photo"
        self.model = self.dir / f"{name}.glb"
        self.lowpoly = self.dir / f"{name}_lowpoly.glb"
        self.failed = None                                   # (step, message)

    def info(self):
        return read_json(self.work / "building.json", {})

    def views_meta(self):
        return read_json(self.views / "views.json")

    def view(self):
        """(bearing, rendered picture) of the view that is used, or None"""
        m = self.views_meta()
        if not m:
            return None
        v = next((v for v in m["views"] if v["bearing_deg"] == m["chosen"]), None)
        return (v["bearing_deg"], self.views / v["file"]) if v and (self.views / v["file"]).is_file() else None

    def clean_pic(self):
        """Qwen's picture of the view that is used"""
        v = self.view()
        return self.clean / f"{self.name}_az{v[0]:03d}.png" if v else None

    def photo(self):
        """the picture TRELLIS gets: Qwen's, with the real colours"""
        v = self.view()
        return self.photos / f"{self.name}_az{v[0]:03d}.png" if v else None

    def size(self):
        """longest side or height of the real building in metres (0 if unknown)"""
        i = self.info()
        return max(float((i.get("outline") or {}).get("long_side_m") or 0), float((i.get("mesh") or {}).get("height_m") or 0))

    def status(self):
        return read_json(self.work / "status.json", {})

    def mark(self, step, ok, seconds=None, note=None, **extra):
        st = self.status()
        st[step] = dict({"ok": ok, "when": now()}, **({"seconds": round(seconds)} if seconds is not None else {}),
                        **({"note": note} if note else {}), **extra)
        if not self.s.dry:
            write_json(self.work / "status.json", st)

    def done(self, step):
        if step == "prepare":
            return self.guide.is_file() and self.view() is not None
        if step == "qwen":
            p = self.photo()
            return bool(p and p.is_file())
        if step == "trellis":                                # there, and made from the picture that is used now
            used, p = self.status().get("trellis", {}).get("picture"), self.photo()
            return self.model.is_file() and (used is None or p is None or used == p.name)
        if step == "join":                                   # done after the model it was done on was made
            st = self.status()
            j, t = st.get("join", {}), st.get("trellis", {})
            return bool(j.get("ok")) and self.model.is_file() and j.get("when", "") >= t.get("when", "")
        return self.lowpoly.is_file() and self.status().get("lowpoly", {}).get("ok", True)   # False: e.g. not cut

    def write_summary(self):
        if self.s.dry or not self.dir.is_dir():
            return
        info, st, m = self.info(), self.status(), self.views_meta()
        rel = lambda p: str(Path(p).relative_to(self.dir)).replace("\\", "/")
        files = {k: rel(p) for k, p in (("model", self.model), ("lowpoly", self.lowpoly), ("guide", self.guide))
                 if p.is_file()}
        v, ph = self.view(), self.photo()
        if v:
            files["picture_rendered"] = rel(v[1])
        cp = self.clean_pic()
        if cp and cp.is_file():
            files["picture_qwen"] = rel(cp)
        if ph and ph.is_file():
            files["picture_for_trellis"] = rel(ph)
        out = {"name": self.name, "osm": info.get("osm"), "place": info.get("place"), "ground": info.get("ground"),
               "nrw_mesh": info.get("mesh"), "osm_height_m": info.get("osm_height_m"),
               "osm_part_heights_m": info.get("osm_part_heights_m"), "outline": info.get("outline"),
               "front": info.get("front"),
               "view": ({"bearing_deg": m["chosen"], "why": m.get("why"), "elev_deg": m.get("elev_deg")} if m else None),
               "model": st.get("trellis", {}).get("result"), "files": files,
               "steps": {k: {x: y for x, y in v2.items() if x != "result"} for k, v2 in st.items()},
               "made_by": "mapgen_auto.py", "updated": now()}
        write_json(self.dir / f"{self.name}.json", out)


# ----------------------------------------------------------------------------- the steps

def each(buildings, step, redo, work):
    """run work(b) for every building that still needs this step; failures are kept, the others go on"""
    for b in buildings:
        if b.failed:
            continue
        if b.done(step) and step not in redo:
            log(f"  {b.name}: {step} already done")
            continue
        t0 = time.time()
        try:
            note = work(b)
            if not b.s.dry:
                b.mark(step, True, time.time() - t0, **(note or {}))
                log(f"  {b.name}: {step} done ({time.time() - t0:.0f} s)")
        except StepError as ex:
            b.failed = (step, str(ex))
            b.mark(step, False, time.time() - t0, note=str(ex))
            log(f"  {b.name}: {step} FAILED - {ex}")
        b.write_summary()


def todo(buildings, step, redo):
    return [b for b in buildings if not b.failed and (step in redo or not b.done(step))]


NUMBER = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
KIND = {"yes": "building", "house": "house", "detached": "detached house", "semidetached_house": "semi-detached house",
        "terrace": "row of terraced houses", "apartments": "apartment building", "residential": "residential building",
        "commercial": "commercial building", "retail": "shop building", "office": "office building",
        "industrial": "industrial building", "civic": "public building", "public": "public building"}


MIN_HEIGHT = 2.0        # m: an outline with nothing standing higher on the NRW mesh is not generated


def storeys_word(n):
    return f"{NUMBER[n]}-storey" if n in NUMBER else f"{n}-storey"


def storey_args(tags, part_levels=()):
    """qwen_views.py options for the storeys and roof from OSM (none for a building with taller parts: its
    storeys differ by part, the hint names them)"""
    if part_levels:
        return []
    out = []
    for key, opt in (("building:levels", "--storeys"), ("roof:levels", "--roof-storeys")):
        try:
            v = int(float(tags.get(key, "")))
            if 0 < v < 60:
                out += [opt, str(v)]
        except ValueError:
            pass
    roof = tags.get("roof:shape", "")
    if re.fullmatch(r"[a-z_\-]+", roof) and roof not in ("yes", "no"):
        out += ["--roof", roof]
    return out if "--storeys" in out or "--roof" in out else []


def what_it_is(tags, shared=0, part_levels=(), storeys=True):
    """a few words for Qwen from the OSM tags, e.g. 'a two-storey detached house with a gabled roof'; shared = number
    of walls it shares with neighbours (its picture then has a blank side: say it is a terraced house); part_levels:
    storeys of its building:parts (a tower on a base: 'with a 12-storey part')"""
    kind = tags.get("building") or tags.get("building:part") or "yes"
    noun = KIND.get(kind, kind.replace("_", " "))
    if shared and kind in ("yes", "house", "residential", "detached", "semidetached_house", "terrace"):
        noun = "terraced house" if shared >= 2 else "end-of-terrace house"
    words, lv = [], None
    try:
        lv = int(float(tags.get("building:levels", "")))
        if 0 < lv < 60 and storeys:                          # (with --storeys the prompt has its own sentence)
            words.append(storeys_word(lv))
    except ValueError:
        pass
    mat = tags.get("building:material", "")              # the material word makes Qwen draw a clean, evenly lit
    if re.fullmatch(r"[a-z_]+", mat) and mat not in ("yes", "no"):  # wall (without it: the scan's sun and shade,
        words.append(mat.replace("_", " "))              # smeared stone - 30 Nov); a wrong colour ("brick" on the
    text = " ".join(words + [noun])                      # light Herz-Jesu-Kirche) is put right by recolor.py
    roof = tags.get("roof:shape", "")
    if re.fullmatch(r"[a-z_\-]+", roof) and roof not in ("yes", "no"):
        text += f" with a {roof.replace('_', ' ')} roof"
    top = int(max(part_levels)) if part_levels else 0
    if top >= (lv or 0) + 2 and top < 60:                    # a taller part (tower, high-rise block on a base)
        text += f" and a {storeys_word(top)} part" if " with a " in text else f" with a {storeys_word(top)} part"
    return ("an " if text[0] in "aeiou" and not text.startswith(("one", "uni", "eu")) else "a ") + text


def nearest_view(meta, want):
    return min(meta["views"], key=lambda v: abs((v["bearing_deg"] - want + 180) % 360 - 180))


def make_filler(s, b, again=False):
    """filler.py in Blender: a plain low block for a garage / gap in a row that gets no model of its own.
    Returns its report (work\\filler.json) or None"""
    rep = read_json(b.work / "filler.json", {})
    if rep.get("files") and b.lowpoly.is_file() and (b.status().get("filler") or {}).get("ok") and not again:
        log(f"  {b.name}: plain block already there ({rep.get('roof_m')} m)")
        return rep
    if s.dry:
        log(f"  {b.name}: would make a plain block (filler.py)")
        return None
    try:
        s.need("blender")
    except StepError as ex:
        log(f"  {b.name}: no plain block ({ex})")
        return None
    t0 = time.time()
    code = run([s.blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", HERE / "trellis" / "filler.py", "--",
                str(b.dir)], b.logs / "filler.log", drop=("Blender ", "Read ", "INFO", "Draco", "MeshOptimizer"))
    rep = read_json(b.work / "filler.json", {})
    if code or not rep.get("files") or not b.lowpoly.is_file():
        log(f"  {b.name}: the plain block failed - see {b.logs / 'filler.log'}")
        b.mark("filler", False, time.time() - t0, note=f"failed - see {b.logs / 'filler.log'}")
        return None
    b.mark("filler", True, time.time() - t0, note=f"plain block {rep['roof_m']} m, {rep['triangles']} triangles, "
                                                  f"{rep['door']}", roof_m=rep["roof_m"])
    return rep


def keep_it(a, key, name):
    """--keep: way/<id>, the bare id or the folder name"""
    for k in a.keep or ():
        m = re.match(r"\s*(?:https?://\S*?/)?(way|relation|w|r)?[/ _]?(\d+)\s*$", k, re.I)
        if k == name or (m and key.endswith(f"/{m.group(2)}")
                         and (not m.group(1) or key[0] == m.group(1)[0].lower())):
            return True
    return False


def step_prepare(s, targets, a, redo):
    """targets: OSM ids / names -> Building objects (made here, since the name comes from OSM)"""
    index = read_json(s.root / "index.json", {})
    out = []
    for t in targets:
        m = re.match(r"\s*(?:https?://\S*?/)?(way|relation|w|r)[/ _]?(\d+)", t, re.I)
        key = f"{'way' if m.group(1)[0].lower() == 'w' else 'relation'}/{m.group(2)}" if m else None
        name = a.alias if (a.alias and len(targets) == 1) else index.get(key) if key else None
        if key is None:                                      # a name from an earlier run
            hit = [k for k, v in index.items() if v == t]
            if not hit:
                log(f"  {t}: not an OSM id (way/<id>) and no building of that name in {s.root}")
                continue
            key, name = hit[0], t
        b = Building(s, name) if name else None
        log(f"\n----- {key}" + (f"  ({name})" if name else ""))
        t0 = time.time()
        try:
            if not (b and b.guide.is_file() and (b.work / "building.json").is_file()) or "prepare" in redo:
                s.need("nrw")
                script = [str(HERE / "data" / "nrw_building.py")]
                args = [key, "--root", str(s.root), "--nrw-script", str(s.nrw)] + \
                       (["--as", a.alias] if a.alias and len(targets) == 1 else []) + \
                       (["--overwrite"] if "prepare" in redo else []) + shlex.split(a.prepare_args or "")
                if s.python_with_numpy():
                    cmd = [sys.executable, "-B"] + script + args
                else:
                    s.need("blender")
                    cmd = [s.blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P"] + script + ["--"] + args
                tmp_log = s.root / "_logs" / f"prepare_{key.replace('/', '_')}.log"
                if run(cmd, tmp_log, dry=s.dry):
                    raise StepError(f"the cut-out failed - see {tmp_log}")
                if s.dry:
                    continue
                name = read_json(s.root / "index.json", {}).get(key)
                if not name:
                    raise StepError("nrw_building.py did not report a name")
                b = Building(s, name)
            info = b.info()
            if info.get("at_ground"):                             # building:levels=0, underground, layer < 0
                raise StepError("OSM says nothing stands up there (building:levels=0 / underground / layer < 0: e.g. "
                                "a yard over a garage) - not generated")
            h = (info.get("mesh") or {}).get("height_m")
            if h is not None and h < MIN_HEIGHT:                  # e.g. a yard between buildings mapped as one
                raise StepError(f"the NRW mesh shows nothing standing higher than {h:.1f} m on this outline (gone, "
                                f"a passage, or covered at ground level) - not generated")
            st = None
            try:                                                  # its real height above the terrain (nDOM)
                if not s.dry:
                    st = stands.ensure(str(b.work), str(s.root / "_nrw_cache"), refresh="prepare" in redo)
            except Exception as ex:                               # (no network / server): only the mesh test
                log(f"  real height not measured ({ex}) - only the NRW mesh test was made")
            if st:
                tags = (info.get("osm") or {}).get("tags", {})
                ok, why = stands.verdict(tags, st)
                kept = keep_it(a, key, b.name)
                log(f"  stands: {why}" + ("  (--keep: made anyway)" if kept and not ok else ""))
                if not ok and not kept:
                    if not a.no_filler and stands.filler_wanted(tags, st, info):
                        rep = make_filler(s, b, "prepare" in redo)
                        if rep:
                            raise StepError(f"{why} - not generated as a full model: a plain {rep['roof_m']} m block "
                                            f"({rep['triangles']} triangles, {rep['door']}) stands there instead "
                                            f"(filler.py; --keep {key} makes a full model)")
                    raise StepError(f"{why} - not generated (--keep {key} makes it anyway)")
                if (b.status().get("filler") or {}).get("ok"):            # was a plain block, now a full model
                    b.mark("filler", False, note="a full model is made now")
            if b.view() is None or "prepare" in redo:
                s.need("blender")
                cmd = [s.blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", HERE / "trellis" / "render_views.py",
                       "--", b.guide, "--out", b.views, "--name", b.name,
                       "--bearings"] + [str(v) for v in info.get("views_deg", [45, 135, 225, 315])]
                if info.get("views_neighbour_wall"):
                    cmd += ["--neighbour-wall"] + [str(v) for v in info["views_neighbour_wall"]]
                if info.get("front", {}).get("bearing_deg") is not None:
                    cmd += ["--front", str(info["front"]["bearing_deg"])]
                cmd += shlex.split(a.render_args or "")
                if run(cmd, b.logs / "render.log", dry=s.dry, drop=("Fra:", "Saved:", " Time:", "Blender ", "Read ")):
                    raise StepError(f"the pictures could not be rendered - see {b.logs / 'render.log'}")
                if b.view() is None:
                    raise StepError(f"Blender ran but made no pictures - see {b.logs / 'render.log'}")
                b.mark("prepare", True, time.time() - t0)
            else:
                log("  cut-out and pictures already there")
                if (b.status().get("prepare") or {}).get("ok") is False:     # (an earlier run had left it out)
                    b.mark("prepare", True, time.time() - t0)
            if a.view is not None:                           # the user's choice of side
                meta = b.views_meta()
                v = nearest_view(meta, a.view)
                if meta["chosen"] != v["bearing_deg"]:
                    meta.update(chosen=v["bearing_deg"], why=f"given with --view {a.view_text}")
                    write_json(b.views / "views.json", meta)
            meta = b.views_meta()
            log(f"  picture used: {b.view()[1].name}  ({meta.get('why')})")
        except StepError as ex:
            log(f"  {key}: prepare FAILED - {ex}")
            if b:
                b.failed = ("prepare", str(ex))
                b.mark("prepare", False, time.time() - t0, note=str(ex))
            else:
                out.append(FailedTarget(key, str(ex)))
                continue
        b.write_summary()
        out.append(b)
    return out


class FailedTarget:
    """a target that never got a folder (OSM / mesh step failed)"""
    def __init__(self, key, msg):
        self.name, self.failed = key, ("prepare", msg)

    def write_summary(self):
        pass

    def done(self, step):
        return False

    def status(self):
        return {}


def step_qwen(s, buildings, a, redo):
    need = todo(buildings, "qwen", redo)
    if not need:
        return log("  nothing to do")
    s.need("qwen")
    comfy = Comfy(s)
    draw = [b for b in need if "qwen" in redo or not b.clean_pic().is_file()]   # the others only need their colours
    try:
        if draw:
            comfy.start(s.root / "_logs" / "comfyui.log")

        def work(b):
            bearing, pic = b.view()
            extra = shlex.split(a.qwen_args or "")
            cmd = [sys.executable, "-B", s.trellis / "qwen_views.py", pic, "--name", b.name, "--out", b.clean,
                   "--comfy", s.comfy_url] + (["--overwrite"] if "qwen" in redo else [])
            if a.qwen_mode in ("redraw", "faithful"):
                cmd.append("--redraw")
            if a.qwen_mode == "faithful":
                cmd.append("--faithful")
            info = b.info()
            tags, parts = (info.get("osm") or {}).get("tags", {}), info.get("osm_part_levels") or ()
            # facts from open data (describe.py: era from Zensus 2022, roof pitch / eaves / ridge from NRW LoD2,
            # size); the era also picks the style preset unless --style is given
            d = {}
            if not a.no_describe and "--describe" not in extra:
                try:
                    import describe
                    d = describe.describe(info)
                    write_json(b.work / "describe.json", d)
                except Exception as ex:                              # noqa: BLE001  (no data: prompt as before)
                    log(f"  {b.name}: no description ({ex})")
            style = a.style or d.get("style")
            if style and "--style" not in extra:
                cmd += ["--style", style]
            st = [] if "--storeys" in extra else storey_args(tags, parts)
            if d.get("roof_conflict") and "--roof" in st:            # OSM "flat" on a measured 65 deg roof
                i = st.index("--roof")
                del st[i:i + 2]
            if not parts and "--storeys" not in st and "--storeys" not in extra and d.get("storeys_estimate"):
                st = ["--storeys", str(d["storeys_estimate"])] + st      # no OSM levels: from the eaves height
            if d.get("text"):
                cmd += ["--describe", d["text"]]
            if "--hint" not in extra:
                htags = {k: v for k, v in tags.items() if not (k == "roof:shape" and d.get("roof_conflict"))}
                cmd += ["--hint", what_it_is(htags, len(info.get("shared_walls") or []), parts,
                                             storeys="--storeys" not in st)]
            cmd += st
            cmd += extra
            if b in draw:
                log(f"  {b.name}: Qwen {dict(redraw='redraws', faithful='redraws (faithful)').get(a.qwen_mode, 'cleans')} "
                    f"{pic.name}" + (f"  (style {style}" + (f", era {d['era']}" if d.get("era") else "") + ")" if style else ""))
                code = run(cmd, b.logs / "qwen.log", dry=s.dry, drop=("next, in WSL", "check that every building",
                                                                       "look at the views in"))
                if not s.dry and (code or not b.clean_pic().is_file()):
                    raise StepError(f"Qwen made no picture - see {b.logs / 'qwen.log'}")
            note = {"picture": b.photo().name, "mode": a.qwen_mode, "colours": a.colours}
            if a.colours == "real":
                try:
                    s.need("blender")
                    code = run([s.blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", HERE / "trellis" / "recolor.py",
                                "--", pic, b.clean_pic(), b.photo()], b.logs / "recolor.log", dry=s.dry,
                               drop=("Blender ", "Read ", "Fra:", "Saved:"))
                    if not s.dry and (code or not b.photo().is_file()):
                        raise StepError(f"see {b.logs / 'recolor.log'}")
                except StepError as ex:                      # not worth losing the building for
                    log(f"  {b.name}: real colours not applied ({ex}) - Qwen's colours are used")
                    note["colours"] = "qwen (recolor failed)"
            if s.dry:
                return
            if note["colours"] != "real":
                b.photos.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(b.clean_pic(), b.photo())
            return note
        each(need, "qwen", redo, work)
    except StepError as ex:
        log(f"  qwen step FAILED - {ex}")
        for b in need:
            if not b.failed and not b.done("qwen"):
                b.failed = ("qwen", str(ex))
                b.mark("qwen", False, note=str(ex))
    finally:
        if draw:
            comfy.stop()


def step_trellis(s, buildings, a, redo):
    need = todo(buildings, "trellis", redo)
    if not need:
        return log("  nothing to do")
    s.need("trellis")
    wsl = Wsl(s)
    if not s.dry and not wsl.look():
        log(f"  note: '{s.wsl} -l -v' gave no list - trying anyway")
    try:
        def work(b):
            photo = b.photo()
            tdir = b.work / "trellis"
            # generated inside WSL's own disk (saving the big in-between mesh onto C: has failed before), then copied
            src = '"$HOME"/.cache/mapgen_auto/' + shlex.quote(b.name)
            dst = shlex.quote(wsl_path(tdir))
            tries = [a.quality] if a.quality != "auto" else (["ultra", "high"] if b.size() > BIG else ["high"])
            code, res, used = 0, [], None
            for i, q in enumerate(tries):
                last = i == len(tries) - 1
                if not s.dry:
                    for old in tdir.glob(f"{b.name}_trellis_f000_*_s{a.seed}.*"):
                        old.unlink()
                py = " ".join(["python", "-B", "trellis_lod2.py", shlex.quote(wsl_path(b.guide)), shlex.quote(wsl_path(photo)),
                               "--follow", "0", "--fit-axes", "--name", shlex.quote(b.name), "--out", src,
                               "-q", q, "--seeds", str(a.seed), "--overwrite"]
                              + ([] if last else ["--no-fallback"]) + shlex.split(a.trellis_args or ""))
                bash = " && ".join(["export PYTHONUNBUFFERED=1", f"conda activate {shlex.quote(s.env)}",
                                    f"cd {shlex.quote(wsl_path(s.trellis))}", f"mkdir -p {src} {dst}",
                                    # an earlier run's results (another view) must not be copied back and used:
                                    # Riemekestr. 5 / 1a got their 27 Nov models although TRELLIS made new ones
                                    f"rm -f {src}/{shlex.quote(b.name)}_trellis_*",
                                    f"{{ {py}; rc=$?; cp -f {src}/{shlex.quote(b.name)}_trellis_* {src}/errors.log {dst}/ "
                                    f"2>/dev/null; exit $rc; }}"])
                log(f"  {b.name}: TRELLIS.2 ({q}) from {photo.name}"
                    + ("" if last else f"  - {b.size():.0f} m building: finer grid first, '{tries[i + 1]}' if the GPU can't"))
                code = run(wsl.command(bash), b.logs / "trellis.log", dry=s.dry, drop=WSL_NOISE)
                if s.dry:
                    continue
                want = tdir / f"{b.name}_trellis_f000_az{photo.stem.rsplit('_az', 1)[-1]}_s{a.seed}.glb"
                res = [want] if want.is_file() else \
                    sorted(tdir.glob(f"{b.name}_trellis_f000_*_s{a.seed}.glb"), key=lambda p: p.stat().st_mtime)
                if res and not code:
                    used = q
                    break
                if not last:
                    log(f"  {b.name}: '{q}' did not work here - going on with '{tries[i + 1]}'")
            if s.dry:
                return
            if code or not res:
                raise StepError(f"TRELLIS made no model (exit code {code}) - see {b.logs / 'trellis.log'}"
                                + (f" and {tdir / 'errors.log'}" if (tdir / "errors.log").is_file() else ""))
            meta = read_json(res[-1].with_suffix(".json"), {})
            if Path(str(meta.get("photo", ""))).name not in ("", photo.name):   # never a model of another picture
                raise StepError(f"{res[-1].name} was made from {Path(meta['photo']).name}, not {photo.name}")
            os.replace(res[-1], b.model)
            if b.lowpoly.is_file():                          # belongs to the model that was just replaced
                os.replace(b.lowpoly, b.work / (b.lowpoly.name + ".old"))
            fit = meta.get("fit", {})
            notes = []
            if fit.get("used") is False:
                notes.append("the fit onto the cut-out was rejected: check size and place")
            text = (b.logs / "trellis.log").read_text(encoding="utf-8", errors="replace").rsplit("=====", 1)[-1]
            notes += [ln.strip() for ln in text.splitlines() if "NOTE:" in ln][:2]
            snap = turn_snap(s, b, a)
            if snap:
                meta["turn_snap"] = {k: snap[k] for k in ("turned_deg", "ref", "model_walls_deg", "ref_walls_deg",
                                                          "note", "when") if k in snap}
                meta["turn_snap"]["total_deg"] = snap.get("turned_deg", 0.0)
                if snap.get("turned_deg"):
                    notes.append(f"turned {snap['turned_deg']:+.1f} deg to the OSM walls")
            fp = fit_place(s, b, a, wsl)
            if fp:
                meta["fit_place"] = {k: fp[k] for k in ("turn", "fit", "changed") if k in fp}
                if fp.get("changed"):
                    notes.append(f"fit_place: {fp.get('turn')}" + (", fitted onto the OSM outline"
                                                                   if isinstance(fp.get("fit"), dict) else ""))
            return {"result": meta, "picture": photo.name, "quality": used,
                    **({"note": "; ".join(notes)} if notes else {})}
        each(need, "trellis", redo, work)
    finally:
        wsl.close()


def turn_snap(s, b, a):
    """snap_turn.py on a new model: turn it about up so its walls run like the OSM outline's. Returns its result
    (dict) or None. A failure here never stops the building: the model just keeps TRELLIS' own turn."""
    if a.no_turn_snap or not (HERE / "trellis" / "snap_turn.py").is_file():
        if not a.no_turn_snap:
            log(f"  {b.name}: snap_turn.py not found in {HERE} - turn not checked")
        return None
    rep = b.work / "turn_snap.json"
    rep.unlink(missing_ok=True)
    args = [b.name, "--buildings", str(s.root), "--model-only", "--report", str(rep)]
    if s.python_with_numpy():
        cmd = [sys.executable, "-B", str(HERE / "trellis" / "snap_turn.py")] + args
    elif s.blender and Path(s.blender).exists():
        cmd = [s.blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", HERE / "trellis" / "snap_turn.py", "--"] + args
    else:
        log(f"  {b.name}: no Python with numpy and no Blender - turn not checked")
        return None
    if run(cmd, b.logs / "turn_snap.log"):
        log(f"  {b.name}: turning to the OSM walls failed - see {b.logs / 'turn_snap.log'}; kept TRELLIS' turn")
        return None
    r = read_json(rep, {}).get(b.name)
    if not r or not r.get("ok"):
        return None
    return r


def fit_place(s, b, a, wsl=None):
    """fit_place.py on a model: turned so the side TRELLIS saw in the photo faces the photo's camera (pictures made in
    Blender, compared with DINO in TRELLIS' WSL env, else with the picture scores alone) and fitted onto the OSM
    outline (size along / across, place, height from the NRW mesh inside its own outline). Returns its result
    (dict) or None. A failure here never stops the building: the model just stays as it is."""
    if a.no_fit_place or not (HERE / "trellis" / "fit_place.py").is_file():
        if not a.no_fit_place:
            log(f"  {b.name}: fit_place.py not found in {HERE} - turn / size not checked against the photo / outline")
        return None
    rep = b.work / "fit_place_report.json"
    rep.unlink(missing_ok=True)
    logf = b.logs / "fit_place.log"
    base = [b.name, "--buildings", str(s.root)]
    blender = s.blender if s.blender and Path(s.blender).exists() else None
    bl = lambda extra: [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", HERE / "trellis" / "fit_place.py", "--"] + base + extra
    noise = ("Fra:", "INFO", "Read ", "Blender ", "Saved:", "Time:") + WSL_NOISE
    code = 1
    if blender and wsl is not None and not run(bl(["--render-only"]), logf, drop=noise):
        py = " ".join(["python", "-B", shlex.quote(wsl_path(HERE / "trellis" / "fit_place.py")), shlex.quote(b.name),
                       "--buildings", shlex.quote(wsl_path(s.root)), "--report", shlex.quote(wsl_path(rep))])
        code = run(wsl.command(" && ".join(["export PYTHONUNBUFFERED=1", f"conda activate {shlex.quote(s.env)}", py])),
                   logf, drop=noise)
        if code:
            log(f"  {b.name}: fit_place.py in WSL failed - comparing without DINO (see {logf})")
    if code:
        if blender:
            cmd = bl(["--report", str(rep)])
        elif s.python_with_numpy():
            cmd = [sys.executable, "-B", str(HERE / "trellis" / "fit_place.py")] + base + ["--report", str(rep)]
        else:
            log(f"  {b.name}: no Blender and no Python with numpy - turn / size not checked")
            return None
        if run(cmd, logf, drop=noise):
            log(f"  {b.name}: fit_place.py failed - see {logf}; the model stays as it is")
            return None
    r = read_json(rep, {}).get(b.name)
    if not r or not r.get("ok"):
        log(f"  {b.name}: fit_place.py: {(r or {}).get('message', 'no result')} - the model stays as it is")
        return None
    f = r.get("fit")
    log(f"  {b.name}: turn: {r.get('turn')}; size: "
        + (f"along x{f['scale_along']:.2f}, across x{f['scale_across']:.2f}, moved {f['shift_m'][0]:+.1f} / {f['shift_m'][1]:+.1f} m"
           + (f", height x{f['height']['factor']:.2f}" if f.get("height") else "") if isinstance(f, dict) else str(f)))
    return r


def step_refit(s, buildings, a):
    """--refit: fit_place.py on models already made; a row building it changed is joined again (new low poly)"""
    need = [b for b in buildings if not b.failed and b.model.is_file()]
    if not need:
        return log("  nothing to do")
    wsl = Wsl(s)
    if not s.dry and not wsl.look():
        log(f"  note: '{s.wsl} -l -v' gave no list - trying anyway")
    try:
        for b in need:
            if s.dry:
                log(f"  {b.name}: would run fit_place.py")
                continue
            r = fit_place(s, b, a, wsl)
            if r and r.get("changed") and b.info().get("shared_walls"):
                b.mark("join", False, note="fit_place.py changed the model (--refit): join again")
                log(f"  {b.name}: changed - joined again and a new low poly in the next steps")
            elif r and r.get("changed"):
                log(f"  {b.name}: changed - its low poly was changed the same way")
            b.write_summary()
    finally:
        wsl.close()


def join_cmd(s, args):
    """row_join.py in Blender (the texture is read for the closing wall's colour), else in a Python with numpy"""
    if s.blender and Path(s.blender).exists():
        return [s.blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", HERE / "trellis" / "row_join.py", "--"] + args
    if s.python_with_numpy():
        return [sys.executable, "-B", str(HERE / "trellis" / "row_join.py")] + args
    raise StepError("row_join.py needs Blender or a Python with numpy")


def join_phase(a):
    """fit (default: the low poly is cut after it is made) unless --join-args says --phase all / cut"""
    j = shlex.split(a.join_args or "")
    return j[j.index("--phase") + 1] if "--phase" in j and j.index("--phase") + 1 < len(j) else "fit"


def step_join(s, buildings, a, redo):
    """row_join.py once for all buildings of this run that share a wall (so neighbours are joined to each other)"""
    need = todo(buildings, "join", redo)
    if not need:
        return log("  nothing to do")
    joining = []
    for b in need:
        walls = b.info().get("shared_walls")
        if walls is None or not walls:
            why = ("cut-out made before shared walls were looked for - '--redo prepare' to join it" if walls is None
                   else "no wall shared with a neighbour")
            if not s.dry:
                b.mark("join", True, note=why if walls is None else None)
            log(f"  {b.name}: {why}")
        elif not b.model.is_file() and not s.dry:
            b.failed = ("join", "no model")
            b.mark("join", False, note="no model")
        else:
            joining.append(b)
    if not joining:
        return
    rep = s.root / "_logs" / f"join_{time.strftime('%Y%m%d_%H%M%S')}.json"
    phase = join_phase(a)
    args = ([b.name for b in joining] + ["--buildings", str(s.root), "--report", str(rep)]
            + ([] if "--phase" in (a.join_args or "") else ["--phase", phase]) + shlex.split(a.join_args or ""))
    cmd = join_cmd(s, args)
    log(f"  joining {len(joining)} building(s) at their shared walls: " + ", ".join(b.name for b in joining))
    t0 = time.time()
    logf = s.root / "_logs" / "join.log"
    code = run(cmd, logf, dry=s.dry, drop=("Read ", "Blender ", "INFO"))
    if s.dry:
        return
    res = read_json(rep, {})
    for b in joining:
        r = res.get(b.name)
        if code or not r or not r.get("ok"):
            msg = (r or {}).get("message") or f"row_join.py failed (exit code {code}) - see {logf}"
            b.failed = ("join", msg)
            b.mark("join", False, note=msg)
            log(f"  {b.name}: join FAILED - {msg}")
            b.write_summary()
            continue
        if r.get("changed") and b.lowpoly.is_file():       # made from the model before the join
            os.replace(b.lowpoly, b.work / (b.lowpoly.name + ".old"))
        notes = [f"{w.get('neighbour')}: {w.get('did')}" for w in r.get("walls", [])]
        lv = r.get("level")
        if isinstance(lv, dict) and abs(lv.get("factor", 1.0) - 1.0) >= 0.001:
            notes.append(f"height x{lv['factor']:.3f} (one roof height with its neighbours)")
        b.mark("join", True, time.time() - t0, note="; ".join(notes), phase=phase,
               result={k: r[k] for k in ("walls", "level", "triangles_before", "triangles_after", "wall_colour_srgb")
                       if k in r})
        b.write_summary()


def lowpoly_budget(b, density):
    """most triangles for an ordinary building's low poly: density x its surface seen from outside (roof ~1.2 x the
    outline, walls that are not shared with a neighbour x height). None for special buildings (> 600 m2 or
    > 20 m high) and when the outline is not known: then only blender_lowpoly's error goal decides."""
    info = b.info()
    rings = (info.get("outline") or {}).get("outer_m") or []
    h = float((info.get("mesh") or {}).get("height_m") or 0)
    if not rings or density <= 0 or h <= 0:
        return None
    r = rings[0]
    area = abs(sum(r[i][0] * r[i + 1][1] - r[i + 1][0] * r[i][1] for i in range(len(r) - 1))) / 2
    per = sum(((r[i + 1][0] - r[i][0]) ** 2 + (r[i + 1][1] - r[i][1]) ** 2) ** 0.5 for i in range(len(r) - 1))
    if area > 600 or h > 20:
        return None
    shared = sum(float(w.get("length") or 0) for w in info.get("shared_walls") or []   # (a side that rises above
                 if (w.get("rises_above") or 0) < 0.25)                                    # its neighbour shows)
    surface = 1.2 * area + max(per - shared, 0.0) * h
    return int(min(30000, max(1500, round(surface * density, -2))))


def step_lowpoly(s, buildings, a, redo):
    need = todo(buildings, "lowpoly", redo)
    if not need:
        return log("  nothing to do")
    s.need("lowpoly")
    s.need("blender")

    def work(b):
        if not b.model.is_file() and not s.dry:
            raise StepError("no model to reduce")
        ldir = b.work / "lowpoly"
        cmd = [s.blender, "-b", "--python-exit-code", "1", "-P", s.trellis / "blender_lowpoly.py", "--", b.model,
               "--out", ldir, "--overwrite"] + shlex.split(a.lowpoly_args or "")
        budget = None if "--max-faces" in (a.lowpoly_args or "") else lowpoly_budget(b, a.lowpoly_density)
        if budget:
            cmd += ["--max-faces", str(budget)]
        log(f"  {b.name}: low poly in Blender" + (f" (at most {budget:,} triangles for its size)" if budget else ""))
        code = run(cmd, b.logs / "lowpoly.log", dry=s.dry, drop=("Fra:", "Saved:", " Time:", "Read "))
        if s.dry:
            return
        res = ldir / b.model.name
        if code or not res.is_file():
            raise StepError(f"Blender made no low poly (exit code {code}) - see {b.logs / 'lowpoly.log'}")
        os.replace(res, b.lowpoly)
        j = b.status().get("join", {})
        note = None
        if j.get("ok") and j.get("phase") == "fit" and b.info().get("shared_walls"):
            note = cut_lowpoly(s, b)
        if not a.no_lowpoly_fix:
            fix_lowpoly(s, b)
        return note
    each(need, "lowpoly", redo, work)


def fix_lowpoly(s, b):
    """lowpoly_fix.py: the closing walls of the row cut get the house's own wall texture (not one grey / black
    texel), holes (see-through windows, gaps at the cut) are closed. A failure only leaves the low poly as it was."""
    log(f"  {b.name}: closing walls in the own wall texture, holes closed (lowpoly_fix.py)")
    code = run([s.blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", HERE / "trellis" / "lowpoly_fix.py", "--",
                b.lowpoly], b.logs / "lowpoly_fix.log", dry=s.dry, drop=("Read ", "Blender ", "INFO", "| "))
    if code and not s.dry:
        log(f"  {b.name}: lowpoly_fix.py failed (exit code {code}) - see {b.logs / 'lowpoly_fix.log'}; low poly kept")


def cut_lowpoly(s, b):
    """row_join.py --phase cut on this building's new low poly: cut at the shared walls, closed exactly"""
    rep = b.work / "lowpoly" / "cut_report.json"
    if rep.is_file():
        rep.unlink()
    log(f"  {b.name}: cutting the low poly at its shared wall(s)")
    code = run(join_cmd(s, [b.name, "--buildings", str(s.root), "--phase", "cut", "--report", str(rep)]),
               b.logs / "lowpoly_cut.log", dry=s.dry, drop=("Read ", "Blender ", "INFO"))
    if s.dry:
        return None
    r = read_json(rep, {}).get(b.name)
    if code or not r or not r.get("ok"):
        raise StepError((r or {}).get("message") or f"row_join.py --phase cut failed (exit code {code}) - see "
                        f"{b.logs / 'lowpoly_cut.log'} (the low poly is there but not cut)")
    walls = r.get("walls", [])
    log(f"  {b.name}: low poly {r.get('triangles_before', 0):,} -> {r.get('triangles_after', 0):,} triangles, "
        + ", ".join(f"closed {w['closing_wall']['how']}" if "closing_wall" in w else "own side kept (higher)"
                    for w in walls))
    return {"note": "at " + ", ".join(f"{w.get('neighbour')} (" + (f"cut, closed {w['closing_wall']['how']}"
                                                                  if "closing_wall" in w else "higher: own side kept")
                                     + ")" for w in walls),
            "cut": {k: r[k] for k in ("walls", "triangles_before", "triangles_after") if k in r}}


# ----------------------------------------------------------------------------- check / list / report

def check(s):
    ok = True

    def line(good, what, detail):
        nonlocal ok
        ok = ok and (good or good is None)
        log(f"  [{'ok' if good else '--' if good is None else 'MISSING'}] {what}: {detail}")
    log(f"Automation folder: {HERE}\nbuildings go to:   {s.root}\n")
    line(s.nrw.is_file(), "nrw_mesh.py", s.nrw)
    line((HERE / "data" / "nrw_building.py").is_file() and (HERE / "trellis" / "render_views.py").is_file(), "nrw_building.py, render_views.py", HERE)
    line(True if (HERE / "trellis" / "snap_turn.py").is_file() else None, "snap_turn.py (turn to the OSM walls)",
         HERE / "trellis" / "snap_turn.py" if (HERE / "trellis" / "snap_turn.py").is_file() else "not there - models keep TRELLIS' turn")
    line((HERE / "trellis" / "row_join.py").is_file() and (HERE / "trellis" / "rowgeom.py").is_file(), "row_join.py, rowgeom.py (row houses)", HERE)
    npok = s.python_with_numpy()
    line(True if npok else None, "numpy in this Python", "yes" if npok else "no - nrw_building.py will run in Blender's Python instead")
    bl = s.blender and Path(s.blender).exists()
    ver = ""
    if bl:
        try:
            ver = subprocess.run([str(s.blender), "--version"], capture_output=True, text=True, timeout=60).stdout.splitlines()[0]
        except Exception as ex:
            ver = f"(did not start: {ex})"
    line(bool(bl), "Blender", f"{s.blender}  {ver}")
    for f in ("qwen_views.py", "trellis_lod2.py", "trellis2_batch.py", "blender_lowpoly.py", "remesh_compare.py"):
        line((s.trellis / f).is_file(), f, s.trellis)
    c = Comfy(s)
    line(s.comfy.is_dir() or c.alive(), "ComfyUI", f"{s.comfy}" + ("  (open right now)" if c.alive() else ""))
    if s.comfy.is_dir():
        log(f"        started with: {subprocess.list2cmdline(c.command())}")
    w = Wsl(s)
    try:
        listed = w.look()
    except StepError as ex:
        listed = False
        log(f"        {ex}")
    line(listed, "WSL", f"distro {w.distro} ({'running' if w.was_running else 'stopped'})" if listed else f"'{s.wsl} -l -v' gave no list")
    if listed:
        r = subprocess.run(w.command(f"conda activate {shlex.quote(s.env)} && python -c 'import torch; "
                                     f"print(11111, torch.__version__, torch.cuda.is_available())'"),
                           capture_output=True, timeout=300, stdin=subprocess.DEVNULL)
        txt = [ln.split() for ln in r.stdout.decode("utf-8", "replace").splitlines() if ln.startswith("11111")]
        err = [ln for ln in r.stderr.decode("utf-8", "replace").splitlines() if ln.strip() and not ln.startswith(WSL_NOISE)]
        line(bool(txt) and txt[0][-1] == "True", f"conda env {s.env} in WSL",
             f"torch {txt[0][1]}, GPU {'usable' if txt[0][-1] == 'True' else 'NOT usable'}" if txt else
             (err[-1] if err else "no answer"))
        w.close()
    log("\nall there." if ok else "\nsomething is missing (see above).")
    return 0 if ok else 1


def show_list(s):
    index = read_json(s.root / "index.json", {})
    if not index:
        return log(f"no buildings yet in {s.root}")
    log(f"{len(index)} building(s) in {s.root}:")
    for key, name in sorted(index.items(), key=lambda kv: kv[1]):
        b = Building(s, name)
        st = b.status()
        marks = " ".join(f"{step}:{'yes' if b.done(step) else 'FAILED' if st.get(step, {}).get('ok') is False else '-'}"
                         for step in STEPS)
        log(f"  {name:<44} {key:<20} {marks}")


def report(buildings, steps):
    log("\n" + "=" * 100)
    log(f"{'building':<44} " + " ".join(f"{s_:<9}" for s_ in STEPS))
    bad = 0
    for b in buildings:
        cells = []
        for step in STEPS:
            if b.failed and b.failed[0] == step:
                cells.append("FAILED")
            elif b.done(step):
                cells.append("yes")
            else:
                cells.append("-")
        log(f"{b.name:<44} " + " ".join(f"{c:<9}" for c in cells))
        if b.failed:
            bad += 1
            log(f"    {b.failed[0]}: {b.failed[1]}")
        for step, v in b.status().items():
            if v.get("ok") and v.get("note"):
                log(f"    {step}: {v['note']}")
        if isinstance(b, Building) and b.model.is_file():
            r = b.status().get("trellis", {}).get("result", {})
            sz, gs = r.get("size_m"), r.get("lod2_size_m")
            if sz and gs:
                ax = (r.get("fit") or {}).get("axes") or {}
                log(f"    model {sz['x']} x {sz['z']} m, {sz['height']} m high  (cut-out of the NRW mesh: {gs['x']} x "
                    f"{gs['z']} m, {gs['height']} m)" + (f"; proportions set right: length x{ax['length']:.2f}, "
                    f"width x{ax['width']:.2f}, height x{ax['height']:.2f}" if ax.get("used") else ""))
            log(f"    -> {b.model}" + (f"\n    -> {b.lowpoly}" if b.lowpoly.is_file() else ""))
    return bad


def osm_building_at(lat, lon):
    """way/<id> or relation/<id> of the OSM building at a point (openstreetmap.org API, no Overpass): the smallest
    outline that contains it, else the nearest one within 5 m; None if there is none"""
    d = 0.0003
    url = (f"https://api.openstreetmap.org/api/0.6/map.json?bbox={lon - 1.6 * d:.7f},{lat - d:.7f},"
           f"{lon + 1.6 * d:.7f},{lat + d:.7f}")
    req = urllib.request.Request(url, headers={"User-Agent": "mapgen-automation/1.0 (Uni Paderborn research)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        els = json.loads(r.read())["elements"]
    kx, ky = 111320.0 * math.cos(math.radians(lat)), 111320.0              # local metres around the point
    nodes = {e["id"]: ((e["lon"] - lon) * kx, (e["lat"] - lat) * ky) for e in els if e["type"] == "node"}
    ways = {e["id"]: e for e in els if e["type"] == "way"}
    cands = []
    for e in els:
        t = e.get("tags", {})
        if "building" not in t:
            continue
        if e["type"] == "way":
            rings = [e["nodes"]]
        elif e["type"] == "relation" and t.get("type") == "multipolygon":
            rings = [ways[m["ref"]]["nodes"] for m in e.get("members", [])
                     if m["type"] == "way" and m.get("role") != "inner" and m["ref"] in ways]
        else:
            continue
        for ids in rings:
            if len(ids) < 4 or ids[0] != ids[-1] or not all(i in nodes for i in ids):
                continue
            pts = [nodes[i] for i in ids]
            inside, dist, area = False, float("inf"), 0.0
            for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                if (y0 > 0) != (y1 > 0) and 0 < (x1 - x0) * (0 - y0) / (y1 - y0) + x0:
                    inside = not inside
                dx, dy = x1 - x0, y1 - y0
                tt = max(0.0, min(1.0, -(x0 * dx + y0 * dy) / (dx * dx + dy * dy))) if dx or dy else 0.0
                dist = min(dist, math.hypot(x0 + tt * dx, y0 + tt * dy))
                area += x0 * y1 - x1 * y0
            cands.append((0 if inside else 1, abs(area) / 2 if inside else dist, f"{e['type']}/{e['id']}"))
    cands = [c for c in cands if c[0] == 0 or c[1] <= 5.0]
    return min(cands)[2] if cands else None


def resolve_points(targets):
    """targets given as latitude,longitude (one word "51.7187,8.7547" or two "51.7187 8.7547") -> OSM ids"""
    num = r"-?\d{1,3}\.\d+"
    out, i = [], 0
    while i < len(targets):
        t = targets[i].strip()
        m = re.fullmatch(rf"({num})\s*[,;]\s*({num})", t)
        if m:
            lat, lon, i = float(m.group(1)), float(m.group(2)), i + 1
        elif re.fullmatch(num, t) and i + 1 < len(targets) and re.fullmatch(num, targets[i + 1].strip()):
            lat, lon, i = float(t), float(targets[i + 1]), i + 2
        else:
            out.append(targets[i])
            i += 1
            continue
        if abs(lat) < abs(lon):                                             # given as lon, lat
            lat, lon = lon, lat
        try:
            key = osm_building_at(lat, lon)
        except Exception as ex:                                             # noqa: BLE001
            log(f"  {lat}, {lon}: openstreetmap.org did not answer ({ex})")
            continue
        log(f"  {lat}, {lon} -> {key or 'no building there'}")
        if key and key not in out:
            out.append(key)
    return out


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="*", help="way/<id> relation/<id> (openstreetmap.org), lat,lon of a point, "
                                               "or names of buildings already made")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all", action="store_true", help="every building in the buildings folder")
    ap.add_argument("--as", dest="alias", help="short name for the files (one building)")
    ap.add_argument("--steps", nargs="+", choices=STEPS)
    ap.add_argument("--from", dest="from_step", choices=STEPS)
    ap.add_argument("--redo", nargs="+", choices=STEPS, default=[])
    ap.add_argument("--view", help="camera side: a compass bearing or n e s w ne se sw nw")
    ap.add_argument("--qwen", dest="qwen_mode", choices=["redraw", "faithful", "clean"], default="redraw")
    ap.add_argument("--style", help="building style Qwen draws in (default: from the era, see describe.py): de, "
                                    "oldtown, rebuilt, postwar, late, modern, none, or a sentence")
    ap.add_argument("--no-lowpoly-fix", action="store_true",
                    help="no lowpoly_fix.py after the low poly (closing walls in the own wall texture, holes closed)")
    ap.add_argument("--no-describe", action="store_true",
                    help="no facts from open data in the Qwen prompt (describe.py: era, roof pitch, heights, size)")
    ap.add_argument("--quality", default="auto", choices=["auto", "draft", "game", "high", "ultra"])
    ap.add_argument("--colours", choices=["real", "qwen"], default="real")
    ap.add_argument("--seed", type=int, default=42)
    for k in ("prepare", "render", "qwen", "trellis", "join", "lowpoly"):
        ap.add_argument(f"--{k}-args", help=argparse.SUPPRESS if k in ("prepare", "render") else f"extra options for the {k} script")
    ap.add_argument("--no-turn-snap", action="store_true", help="keep TRELLIS' own turn (no snap_turn.py)")
    ap.add_argument("--no-fit-place", action="store_true", help="no fit_place.py (photo-camera turn check, outline fit)")
    ap.add_argument("--refit", action="store_true", help="fit_place.py on models already made, then join / low poly again")
    ap.add_argument("--no-filler", action="store_true",
                    help="no plain low block (filler.py) for a garage / gap in a row that gets no model of its own")
    ap.add_argument("--keep", nargs="+", default=[], metavar="WAY",
                    help="make these even if stands.py says they are no building of their own (way/<id>, id, name)")
    ap.add_argument("--lowpoly-density", type=float, default=25.0,
                    help="ordinary buildings: low poly at most this many triangles per m2 of outside surface "
                         "(Schillerstrasse: 4,100 per middle house, 6,600 per end house; 0 = only the error goal)")
    ap.add_argument("--keep-open", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", help="folder of the buildings (default: buildings next to this script)")
    ap.add_argument("--trellis-dir")
    ap.add_argument("--comfy-dir")
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--blender")
    ap.add_argument("--nrw-script")
    ap.add_argument("--wsl-distro")
    ap.add_argument("--wsl-exe", default="wsl.exe", help=argparse.SUPPRESS)
    ap.add_argument("--conda-env", default="trellis2")
    argv, i = [], 1
    while i < len(sys.argv):                                 # --qwen-args "--seed 7": the value may start with --
        if re.fullmatch(r"--\w+-args", sys.argv[i]) and i + 1 < len(sys.argv):
            argv.append(f"{sys.argv[i]}={sys.argv[i + 1]}")
            i += 2
        else:
            argv.append(sys.argv[i])
            i += 1
    a = ap.parse_args(argv)
    s = Setup(a)
    if a.check:
        return check(s)
    if a.list:
        return show_list(s)

    a.view_text = a.view
    if a.view is not None:
        v = a.view.strip().lower()
        if v in COMPASS:
            a.view = float(COMPASS[v])
        else:
            try:
                a.view = float(v) % 360
            except ValueError:
                ap.error("--view: a number (compass bearing) or one of " + " ".join(COMPASS))
    targets = resolve_points(list(a.targets))
    if a.all:
        targets += [n for n in read_json(s.root / "index.json", {}).values() if n not in targets]
    if not targets:
        ap.error("give at least one building (way/<id>), or --all, --list, --check")
    if a.alias and len(targets) != 1:
        ap.error("--as works with exactly one building")
    if a.alias:
        a.alias = re.sub(r"[^A-Za-z0-9_\-]+", "_", a.alias).strip("_-")
    steps = a.steps or (STEPS[STEPS.index(a.from_step):] if a.from_step else STEPS)
    redo = set()
    for r in a.redo:                                         # a step made again -> the later ones too
        redo |= set(STEPS[STEPS.index(r):])
    t_all = time.time()
    s.root.mkdir(parents=True, exist_ok=True)

    log(f"===== step 1/5: prepare (OSM, NRW mesh, pictures)   {now()}")
    if "prepare" in steps:
        buildings = step_prepare(s, targets, a, redo)
    else:
        index = read_json(s.root / "index.json", {})
        buildings = []
        for t in targets:
            m = re.match(r"\s*(?:https?://\S*?/)?(way|relation|w|r)[/ _]?(\d+)", t, re.I)
            name = index.get(f"{'way' if m.group(1)[0].lower() == 'w' else 'relation'}/{m.group(2)}") if m else \
                (t if t in index.values() else None)
            if name:
                buildings.append(Building(s, name))
            else:
                log(f"  {t}: not prepared yet (run without --steps / --from first)")
        log(f"  skipped; {len(buildings)} building(s) from earlier runs")
    real = [b for b in buildings if isinstance(b, Building)]
    for b in real:
        if not b.failed and not b.done("prepare") and not s.dry:
            b.failed = ("prepare", "no cut-out / picture yet")
    if a.refit:
        log(f"\n===== refit: turn (photo's camera) and size (OSM outline) of the models already made   {now()}")
        step_refit(s, real, a)
    table = (("qwen", "step 2/5: qwen (ComfyUI cleans the picture)", step_qwen),
             ("trellis", "step 3/5: trellis (WSL, one picture -> model, placed on the cut-out)", step_trellis),
             ("join", "step 4/5: join (row houses: models meet at their shared walls)", step_join),
             ("lowpoly", "step 5/5: lowpoly (Blender)", step_lowpoly))
    try:
        for step, title, fn in table:
            log(f"\n===== {title}   {now()}")
            if step not in steps:
                log("  skipped")
                continue
            try:
                fn(s, real, a, redo)
            except StepError as ex:                          # a missing program: nobody can do this step
                log(f"  {step} step FAILED - {ex}")
                for b in todo(real, step, redo):
                    b.failed = (step, str(ex))
    except KeyboardInterrupt:
        log("\nstopped by you - run the same command again to go on.")
    for b in real:
        b.write_summary()
    if s.dry:
        return 0
    bad = report(buildings, steps)
    log(f"\n{len(buildings) - bad} of {len(buildings)} building(s) without a failed step, {(time.time() - t_all) / 60:.1f} min. "
        f"Run the same command again to go on with what is missing.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
