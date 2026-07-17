"""Pipeline-side wrapper around the KLayout `pya` layout harness.

The RF-analog sibling of `glayout_tools.py`. The pipeline (app.py / rf_flow.py)
talks to the KLayout layout path ONLY through here:

  • run_klayout_build(design_dir, name)  — build the GDS in a fresh subprocess
    (klayout_harness.py) and return the machine-readable dict (gds path,
    per-net RC parasitics, floor-plan summary).
  • load_route_parasitics(design_dir)    — {net: {r_ohm, c_f}} for post-layout sim.
  • render_gds_png(gds, out_png)          — headless GDS → PNG (KLayout image API,
    with a gdstk/matplotlib fallback so a PNG is always produced).
  • pya_available() / tools_available()   — env sanity for the UI banner.

Why a subprocess: pya + the GF180MCU PCell library cache aggressively and can
abort the interpreter on a bad cell; isolating each build keeps the app alive
(same rationale as glayout_harness).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

_HARNESS = Path(__file__).with_name("klayout_harness.py")


def klayout_bin() -> Optional[str]:
    """Resolve the klayout batch binary (KLAYOUT_BIN override, then PATH)."""
    env = os.getenv("KLAYOUT_BIN")
    if env:
        return env
    return shutil.which("klayout")


def pya_available() -> Tuple[bool, str]:
    """Is a KLayout/pya layout backend usable at all?"""
    try:
        import pya  # noqa: F401
        return True, "pya module importable"
    except Exception:  # noqa: BLE001
        pass
    kb = klayout_bin()
    if kb:
        return True, f"klayout batch binary at {kb}"
    return False, "neither the `pya` python module nor a `klayout` binary was found"


def tools_available() -> dict:
    ok, note = pya_available()
    return {"klayout": klayout_bin(), "pya": ok, "note": note}


# --------------------------------------------------------------------------- #
#  build
# --------------------------------------------------------------------------- #
def run_klayout_build(design_dir: str | Path, name: str,
                      timeout: int = 900) -> dict:
    """Run klayout_harness.py in a fresh interpreter. Prefer the standalone
    `klayout -b` runner (pya guaranteed present); fall back to the app's python
    if the `pya` module happens to be importable there."""
    design_dir = Path(design_dir).resolve()
    # Prefer a normal python interpreter that already has the `pya` module (full
    # stdlib available). Only fall back to `klayout -b` when pya is not importable
    # in a plain interpreter — klayout's embedded interpreter can miss stdlib.
    py_has_pya = False
    try:
        import pya  # noqa: F401
        py_has_pya = True
    except Exception:  # noqa: BLE001
        py_has_pya = False
    kb = klayout_bin()
    if py_has_pya:
        cmd = [sys.executable, str(_HARNESS), str(design_dir), name]
    elif kb:
        cmd = [kb, "-b", "-r", str(_HARNESS),
               "-rd", f"design_dir={design_dir}", "-rd", f"name={name}"]
    else:
        cmd = [sys.executable, str(_HARNESS), str(design_dir), name]
    env = dict(os.environ)
    env.setdefault("USER", env.get("USER", "root"))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, env=env, cwd=str(design_dir))
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"klayout build timed out after {timeout}s"}
    except FileNotFoundError as exc:
        return {"ok": False, "error": f"cannot launch layout backend: {exc}"}
    (design_dir / "layout").mkdir(parents=True, exist_ok=True)
    (design_dir / "layout" / "klayout_build.log").write_text(
        (proc.stdout or "") + "\n---STDERR---\n" + (proc.stderr or ""))
    # the harness prints ONE json line last
    res = None
    for line in reversed((proc.stdout or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                res = json.loads(line)
                break
            except Exception:  # noqa: BLE001
                continue
    if res is None:
        return {"ok": False, "error": "no JSON result from harness",
                "stderr": (proc.stderr or "")[-1200:]}
    return res


def load_route_parasitics(design_dir: str | Path) -> dict:
    p = Path(design_dir) / "layout" / "route_parasitics.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            return {}
    return {}


def load_layout_summary(design_dir: str | Path, name: str = "") -> dict:
    p = Path(design_dir) / "layout" / "layout_summary.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            return {}
    return {}


# --------------------------------------------------------------------------- #
#  GDS -> PNG (headless, always produces a file)
# --------------------------------------------------------------------------- #
def render_gds_png(gds: str | Path, out_png: str | Path,
                   width_px: int = 1200) -> Optional[str]:
    gds = Path(gds); out_png = Path(out_png)
    if not gds.exists():
        return None
    # 1) preferred: KLayout headless image export (only when pya is NOT importable
    #    in-process; the pya path below is faster and needs no display server).
    _pya_ok = False
    try:
        import pya  # noqa: F401
        _pya_ok = True
    except Exception:  # noqa: BLE001
        _pya_ok = False
    kb = klayout_bin()
    if kb and not _pya_ok:
        script = (
            "app = pya.Application.instance()\n"
            "mw = app.main_window()\n"
            f"cv = mw.load_layout(r'{gds}', 0)\n"
            "lv = mw.current_view()\n"
            "lv.max_hier()\n"
            "lv.zoom_fit()\n"
            f"lv.save_image(r'{out_png}', {width_px}, {int(width_px*0.85)})\n"
        )
        sfile = out_png.with_suffix(".render.py")
        sfile.write_text(script)
        try:
            r = subprocess.run([kb, "-z", "-r", str(sfile)],
                               capture_output=True, text=True, timeout=180)
            if out_png.exists():
                return str(out_png)
            _dbg = (r.stderr or "")[-300:]
        except Exception:  # noqa: BLE001
            pass
        finally:
            sfile.unlink(missing_ok=True)
    # 2) headless render straight from pya (no GUI / no gdstk needed)
    try:
        import pya  # type: ignore
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as MplPoly
        ly = pya.Layout()
        ly.read(str(gds))
        top = ly.top_cell()
        dbu = ly.dbu
        fig, ax = plt.subplots(figsize=(9, 9))
        cmap = plt.get_cmap("tab20")
        for li, li_idx in enumerate(ly.layer_indexes()):
            info = ly.get_info(li_idx)
            color = cmap(li % 20)
            it = top.begin_shapes_rec(li_idx)
            n = 0
            while not it.at_end() and n < 20000:
                sh = it.shape()
                if sh.is_box() or sh.is_polygon() or sh.is_path():
                    poly = sh.polygon
                    if poly is not None:
                        tp = it.trans() * poly
                        pts = [(pt.x * dbu, pt.y * dbu) for pt in tp.each_point_hull()]
                        if len(pts) >= 3:
                            ax.add_patch(MplPoly(pts, closed=True, facecolor=color,
                                                 edgecolor="black", lw=0.15, alpha=0.55))
                            n += 1
                it.next()
        ax.autoscale(); ax.set_aspect("equal"); ax.set_title(gds.stem)
        ax.set_xlabel("µm"); ax.set_ylabel("µm")
        fig.tight_layout(); fig.savefig(out_png, dpi=140); plt.close(fig)
        if out_png.exists():
            return str(out_png)
    except Exception:  # noqa: BLE001
        pass
    # 3) fallback: gdstk + matplotlib polygon draw (no GUI needed)
    try:
        import gdstk  # type: ignore
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as MplPoly
        lib = gdstk.read_gds(str(gds))
        cell = lib.top_level()[0]
        polys = cell.get_polygons()
        fig, ax = plt.subplots(figsize=(9, 9))
        cmap = plt.get_cmap("tab20")
        for i, pg in enumerate(polys):
            ax.add_patch(MplPoly(pg.points, closed=True, facecolor=cmap(i % 20),
                                 edgecolor="black", lw=0.2, alpha=0.6))
        ax.autoscale(); ax.set_aspect("equal"); ax.set_title(gds.stem)
        ax.set_xlabel("µm"); ax.set_ylabel("µm")
        fig.tight_layout(); fig.savefig(out_png, dpi=140); plt.close(fig)
        return str(out_png)
    except Exception:  # noqa: BLE001
        return None


def build_summary(res: dict) -> str:
    """One-paragraph human/LLM-readable verdict of a run_klayout_build result."""
    if not res.get("ok"):
        return f"KLayout layout FAILED: {res.get('error', 'unknown error')}"
    s = res.get("summary", {})
    pc = "GF180MCU PCells" if res.get("pcells_registered") else "fallback footprints (PCells unavailable)"
    return (f"KLayout GDS built for '{s.get('name','?')}' using {pc}: "
            f"die {s.get('die_um','?')}µm, {len(s.get('nets', []))} routed nets, "
            f"{s.get('route_segments','?')} route segments → parasitics extracted.")
