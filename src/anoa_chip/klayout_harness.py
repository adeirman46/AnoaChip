"""Standalone KLayout `pya`-based layout builder for AnoaChip's RF-analog flow —
run as a SUBPROCESS by klayout_layout.run_klayout_build (so a crash can never
take the app down, and each build gets a fresh KLayout interpreter).

This is the RF/analog sibling of `glayout_harness.py`. Where Glayout builds a
gdsfactory `Component` from a MappedPDK, this harness drives KLayout's `pya`
API directly and instantiates **GF180MCU PDK PCells** (nfet_03v3 / pfet_03v3 /
cap_mim) out of the vendored `gf180mcu-pdk` pymacros — the exact mechanism the
hand-built IRIS layout (`iris_rf/scripts/generate_layout.py`) uses:

    sys.path.insert(0, ".../gf180mcu_fd_pr/latest/cells/klayout/pymacros")
    from cells import gf180mcu          # registers the PCell library
    gf180mcu()

It reads the design config, floor-plans the harvester (startup-bias →
cross-coupled rectifier → Dickson charge pump → storage cap → RF/DC pads),
records every routing segment so a first-order **RC parasitic** per net can be
written for the post-layout SPICE run, then emits:

    layout/<name>.gds
    layout/route_parasitics.json     {net: {r_ohm, c_f}}
    layout/layout_summary.json       {blocks, bbox_um, area_um2, nets, drc_hint}

Invocation (by the pipeline, never by hand):

    klayout -b -r klayout_harness.py -rd design_dir=... -rd name=...
        (or)  python3 klayout_harness.py <design_dir> <name>     # if pya importable

It prints a single JSON line on stdout describing the result.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

# ------------------------------------------------------------------ pya import
try:
    import pya  # noqa: F401  (provided by klayout -b, or the `klayout` py module)
    _HAVE_PYA = True
except Exception as exc:  # noqa: BLE001
    _HAVE_PYA = False
    _PYA_ERR = str(exc)


# ------------------------------------------------------------------ GF180 PCells
def _register_gf180_pcells(cfg: dict, design_dir: Path) -> bool:
    """Put the GF180MCU pymacros on sys.path and register the PCell library.
    Returns True on success. Mirrors the IRIS generate_layout.py bootstrap."""
    os.environ.setdefault("USER", os.environ.get("USER", "root"))
    os.environ.setdefault("GF_PDK_OPTION", cfg.get("layout", {}).get("gf_option", "A"))
    # candidate roots for the vendored gf180mcu-pdk repo: scan a few ancestors of
    # the design dir (…/<repo>/designs/<design>) plus explicit overrides.
    repo_name = cfg.get("pdk_repo", "gf180mcu-pdk")
    roots = []
    if os.getenv("GF180_PDK_REPO"):
        roots.append(Path(os.getenv("GF180_PDK_REPO")))
    for anc in [design_dir, *design_dir.parents]:
        roots.append(anc / repo_name)
    roots.append(Path.home() / repo_name)
    for root in [r for r in roots if r]:
        pym = root / "libraries/gf180mcu_fd_pr/latest/cells/klayout/pymacros"
        if pym.exists():
            sys.path.insert(0, str(pym.resolve()))
            try:
                from cells import gf180mcu  # noqa: E402
                gf180mcu()
                return True
            except Exception:  # noqa: BLE001
                return False
    return False


class RFLayoutBuilder:
    """Config-driven programmatic layout of the RF harvester using pya."""

    # first-order per-layer RC (Ω/sq, F/µm) — same order of magnitude as IRIS
    TECH = {
        "m1": {"r_sheet": 0.08, "c_per_um_f": 0.18e-15},
        "m2": {"r_sheet": 0.05, "c_per_um_f": 0.15e-15},
        "m3": {"r_sheet": 0.03, "c_per_um_f": 0.10e-15},
    }

    def __init__(self, cfg: dict, name: str, have_pcells: bool):
        self.cfg = cfg
        self.name = name
        self.have_pcells = have_pcells
        self.layout = pya.Layout()
        self.layout.dbu = 0.001
        self.top = self.layout.create_cell(name)
        # GF180MCU GDS layer map (subset used for the floor-plan drawing)
        self.layers = {
            "comp": self.layout.layer(22, 0),
            "poly": self.layout.layer(30, 0),
            "m1": self.layout.layer(34, 0),
            "m2": self.layout.layer(36, 0),
            "m3": self.layout.layer(42, 0),
            "text": self.layout.layer(63, 63),
        }
        self.route_segments: list[dict] = []
        self.blocks: dict[str, dict] = {}

    # -- geometry helpers ---------------------------------------------------
    def um(self, v: float) -> int:
        return int(round(v / self.layout.dbu))

    def box(self, layer_key: str, x1, y1, x2, y2):
        self.top.shapes(self.layers[layer_key]).insert(
            pya.Box(self.um(x1), self.um(y1), self.um(x2), self.um(y2)))

    def label(self, x, y, text):
        self.top.shapes(self.layers["text"]).insert(
            pya.Text(text, pya.Trans(self.um(x), self.um(y))))

    def place_pcell(self, pcell: str, params: dict, x_um: float, y_um: float):
        """Instantiate a GF180MCU PCell; fall back to a COMP box if unavailable."""
        if self.have_pcells:
            try:
                lib = pya.Library.library_by_name("gf180mcu")
                pcd = lib.layout().pcell_declaration(pcell)
                pid = self.layout.add_pcell_variant(lib, pcd.id(), params)
                self.top.insert(pya.CellInstArray(
                    pid, pya.Trans(self.um(x_um), self.um(y_um))))
                return True
            except Exception:  # noqa: BLE001
                pass
        # fallback footprint so GDS + area are still meaningful
        w = float(params.get("w", params.get("l", 2.0)))
        self.box("comp", x_um, y_um, x_um + max(w, 2.0), y_um + 2.0)
        return False

    def add_route(self, net: str, layer: str, x1, y1, x2, y2, width_um: float):
        self.box(layer, x1, y1, x2, y2)
        length = abs(x2 - x1) + abs(y2 - y1)
        self.route_segments.append({
            "net": net, "layer": layer, "length_um": length, "width_um": width_um})

    # -- floor-plan ---------------------------------------------------------
    def build(self):
        die = float(self.cfg.get("die_size_um", 500.0))
        rect = self.cfg.get("rectifier", {})
        pump = self.cfg.get("charge_pump", {})
        pmos = "pfet_03v3"; nmos = "nfet_03v3"

        # 1) startup bias (lower-left)
        self.place_pcell(nmos, {"w": rect.get("bias_nmos_w_um", 2.0),
                                "l": rect.get("bias_nmos_l_um", 1.0)}, 20, 20)
        self.blocks["startup_bias"] = {"x": 20, "y": 20, "w": 80, "h": 60}
        self.label(30, 85, "BIAS")

        # 2) cross-coupled rectifier (left-centre)
        self.place_pcell(pmos, {"w": rect.get("pmos_w_um", 40.0),
                                "l": rect.get("pmos_l_um", 0.28),
                                "nf": rect.get("pmos_nf", 4)}, 20, 120)
        self.place_pcell(nmos, {"w": rect.get("nmos_w_um", 20.0),
                                "l": rect.get("nmos_l_um", 0.28),
                                "nf": rect.get("nmos_nf", 4)}, 20, 170)
        self.blocks["rectifier"] = {"x": 20, "y": 120, "w": 160, "h": 100}
        self.label(30, 225, "RECTIFIER")

        # 3) Dickson charge pump (upper-centre)
        for i in range(3):
            self.place_pcell(nmos, {"w": pump.get("diode_w_um", 16.0),
                                    "l": pump.get("diode_l_um", 0.28),
                                    "nf": pump.get("diode_nf", 4)}, 210 + i * 45, 260)
        self.blocks["charge_pump"] = {"x": 210, "y": 260, "w": 150, "h": 80}
        self.label(220, 345, "CHARGE PUMP")

        # 4) MiM storage cap (upper-right)
        cap_side = self._cap_side_um(pump.get("storage_cap_pf", 20.0))
        self.place_pcell("cap_mim_1f5fF", {"l": cap_side, "w": cap_side},
                         die - cap_side - 30, die - cap_side - 30)
        self.blocks["storage_cap"] = {"x": die - cap_side - 30,
                                      "y": die - cap_side - 30,
                                      "w": cap_side, "h": cap_side}
        self.label(die - cap_side - 30, die - 20, "C_STORE")

        # 5) routing (accumulates parasitics)
        self.add_route("rfp", "m3", 0, 300, 210, 300, 4.0)
        self.add_route("rfn", "m3", 0, 290, 210, 290, 4.0)
        self.add_route("vrect", "m2", 100, 150, 210, 270, 3.0)
        self.add_route("vout", "m2", 360, 300, die - cap_side - 30, die - cap_side - 30, 3.0)
        self.add_route("vss", "m1", 0, 0, die, 10, 6.0)

        # 6) pad frame (RF in, DC out)
        for i, pad in enumerate(("RFP", "RFN", "VOUT", "VRECT", "VSS")):
            self.box("m3", 10 + i * 90, die - 60, 70 + i * 90, die - 10)
            self.label(15 + i * 90, die - 35, pad)

        return die

    def _cap_side_um(self, cap_pf: float) -> float:
        density = 2.0e-15  # F/µm² (MiM)
        return max(math.sqrt(cap_pf * 1e-12 / density), 5.0)

    # -- parasitics ---------------------------------------------------------
    def parasitics(self) -> dict:
        net_rc: dict[str, dict] = {}
        for seg in self.route_segments:
            props = self.TECH.get(seg["layer"])
            if not props:
                continue
            rc = net_rc.setdefault(seg["net"], {"r_ohm": 0.0, "c_f": 0.0})
            rc["r_ohm"] += props["r_sheet"] * (seg["length_um"] / max(seg["width_um"], 0.1))
            rc["c_f"] += props["c_per_um_f"] * seg["length_um"]
        return net_rc

    # -- outputs ------------------------------------------------------------
    def write(self, design_dir: Path) -> dict:
        die = self.build()
        lay_dir = design_dir / "layout"
        lay_dir.mkdir(parents=True, exist_ok=True)
        gds = lay_dir / f"{self.name}.gds"
        self.layout.write(str(gds))
        parasitics = self.parasitics()
        (lay_dir / "route_parasitics.json").write_text(json.dumps(parasitics, indent=2))
        bbox = self.top.bbox()
        summary = {
            "name": self.name,
            "blocks": self.blocks,
            "bbox_um": [bbox.left * self.layout.dbu, bbox.bottom * self.layout.dbu,
                        bbox.right * self.layout.dbu, bbox.top * self.layout.dbu],
            "die_um": die,
            "area_um2": die * die,
            "nets": sorted(parasitics.keys()),
            "used_pcells": self.have_pcells,
            "route_segments": len(self.route_segments),
        }
        (lay_dir / "layout_summary.json").write_text(json.dumps(summary, indent=2))
        return {"ok": True, "gds": str(gds), "parasitics": parasitics, "summary": summary}


def _parse_argv() -> tuple[Path, str]:
    # support both `-rd design_dir=...` (klayout -b) and positional (python)
    kv = {}
    for a in sys.argv[1:]:
        if "=" in a:
            k, v = a.split("=", 1)
            kv[k] = v
    if kv.get("design_dir"):
        return Path(kv["design_dir"]), kv.get("name", "design")
    args = [a for a in sys.argv[1:] if "=" not in a]
    return Path(args[0]), (args[1] if len(args) > 1 else "design")


def main() -> int:
    design_dir, name = _parse_argv()
    if not _HAVE_PYA:
        print(json.dumps({"ok": False, "error": f"pya unavailable: {_PYA_ERR}"}))
        return 2
    cfg_path = design_dir / "config" / f"{name}.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    have = _register_gf180_pcells(cfg, design_dir)
    builder = RFLayoutBuilder(cfg, name, have)
    res = builder.write(design_dir)
    res["pcells_registered"] = have
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
