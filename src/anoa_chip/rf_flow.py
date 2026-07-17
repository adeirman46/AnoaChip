"""End-to-end RF-harvester flow orchestrator for AnoaChip.

Ties the new RF capability modules into the AnoaChip stage model so an RF analog
design runs the SAME conceptual pipeline as the digital/analog flows, just with
RF-aware stages. It is the deterministic driver behind both:

  • the CLI:     python -m anoa_chip.rf_flow --design designs/iris_rf --name iris
  • app.py:      agent_simulate / agent_harden / agent_report dispatch here when a
                 design's config sets  "flow": "rf_harvester".

Stage map (mirrors the hand-built IRIS Makefile prelayout→layout→postlayout→report):

  simulate(...)  RF power sweep + frequency sweep + band-limit sweep → PCE,
                 sensitivity, upper-band metrics (rf_sim).
  harden(...)    KLayout `pya` GDS build with GF180MCU PCells + route-parasitic
                 extraction + GDS→PNG (klayout_layout / klayout_harness).
  postlayout(...)re-run the RF sweep with the extracted RC stamped in (rf_sim).
  report(...)    architecture diagram + per-block schematics + annotated layout +
                 results tables (rf_report).

Every stage writes machine-readable JSON under <design_dir>/context/rf/ so the
platform's self-improve loop can read the trajectory, exactly like the Glayout
config-history mechanism.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import rf_sim
import rf_report


# --------------------------------------------------------------------------- #
#  config helpers
# --------------------------------------------------------------------------- #
def is_rf_flow(cfg: dict) -> bool:
    """True when a design config opts into the RF-harvester flow."""
    if not isinstance(cfg, dict):
        return False
    if str(cfg.get("flow", "")).lower() in ("rf_harvester", "rf", "energy_harvester"):
        return True
    ct = str(cfg.get("circuit_type", cfg.get("topology", ""))).lower()
    return "harvester" in ct or "rectifier" in ct


def find_rf_config(design_dir: str | Path) -> Optional[tuple]:
    """Return (cfg, name) of the first config/*.json that is an RF flow, else None."""
    cfgdir = Path(design_dir) / "config"
    if not cfgdir.exists():
        return None
    for p in sorted(cfgdir.glob("*.json")):
        if p.stem.endswith("_history"):
            continue
        try:
            cfg = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            continue
        if is_rf_flow(cfg):
            return cfg, cfg.get("name", p.stem)
    return None


def _ctx_dir(design_dir: Path) -> Path:
    d = design_dir / "context" / "rf"
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- #
#  stages
# --------------------------------------------------------------------------- #
def simulate(design_dir: str | Path, cfg: dict, name: str = "design",
             parasitics: Optional[dict] = None, stage: str = "prelayout") -> dict:
    """RF power/frequency/band sweeps → headline metrics + plots + spec verdict."""
    from spice_sim import check_specs, spec_table, specs_pass  # reuse the generic gate

    design_dir = Path(design_dir)
    res_dir = design_dir / "results" / stage
    res_dir.mkdir(parents=True, exist_ok=True)

    power_rows = rf_sim.power_sweep(design_dir, cfg, parasitics=parasitics)
    band_rows = rf_sim.band_limit_sweep(design_dir, cfg, parasitics=parasitics)
    summary = rf_sim.summarize(cfg, power_rows, band_rows)

    rf_sim.write_rows_csv(power_rows, res_dir / "power_sweep.csv")
    rf_sim.write_rows_csv(band_rows, res_dir / "band_sweep.csv")
    vt = summary["vout_target_v"]
    power_png = rf_sim.plot_power_sweep(power_rows, res_dir / "power_sweep.png", vt)
    band_png = rf_sim.plot_band_rolloff(band_rows, res_dir / "band_rolloff.png", vt)

    metrics = rf_sim.rf_metrics_flat(summary)
    rows = check_specs(metrics, cfg.get("spec", {}))
    out = {
        "stage": stage, "summary": summary, "metrics": metrics,
        "spec_rows": rows, "spec_pass": specs_pass(rows),
        "spec_table": spec_table(rows),
        "power_sweep_png": power_png, "band_rolloff_png": band_png,
        "n_power_points": len(power_rows), "n_band_points": len(band_rows),
    }
    (_ctx_dir(design_dir) / f"{stage}_sim.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def harden(design_dir: str | Path, cfg: dict, name: str = "design") -> dict:
    """KLayout pya GDS build + parasitic extraction + GDS→PNG."""
    import klayout_layout as kl

    design_dir = Path(design_dir)
    ok_env, note = kl.pya_available()
    res = kl.run_klayout_build(design_dir, name)
    layout_png = None
    if res.get("ok") and res.get("gds"):
        layout_png = kl.render_gds_png(res["gds"], design_dir / "layout" / f"{name}.png")
    res["env_note"] = note
    res["layout_png"] = layout_png
    res["parasitics"] = res.get("parasitics") or kl.load_route_parasitics(design_dir)
    (_ctx_dir(design_dir) / "harden.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def postlayout(design_dir: str | Path, cfg: dict, name: str = "design") -> dict:
    """Re-run the RF sweep with extracted route RC stamped in."""
    import klayout_layout as kl
    par = kl.load_route_parasitics(design_dir)
    return simulate(design_dir, cfg, name, parasitics=par, stage="postlayout")


def report(design_dir: str | Path, cfg: dict, name: str = "design",
           pre: Optional[dict] = None, post: Optional[dict] = None,
           harden_res: Optional[dict] = None) -> dict:
    """Build every RF report artifact from whatever stage outputs exist on disk."""
    import klayout_layout as kl
    design_dir = Path(design_dir)
    ctx = _ctx_dir(design_dir)

    def _load(fname):
        p = ctx / fname
        return json.loads(p.read_text()) if p.exists() else {}

    post = post or _load("postlayout_sim.json") or _load("prelayout_sim.json")
    pre = pre or _load("prelayout_sim.json")
    harden_res = harden_res or _load("harden.json")
    sim_summary = (post or pre).get("summary", {})

    rep = design_dir / "report"; rep.mkdir(parents=True, exist_ok=True)
    figs = {
        "architecture": rf_report.architecture_diagram(cfg, rep / "fig_architecture.png"),
        "schematics": rf_report.block_schematics(cfg, rep),
        "power_sweep": (post or pre).get("power_sweep_png"),
        "band_rolloff": (post or pre).get("band_rolloff_png"),
    }
    layout_summary = kl.load_layout_summary(design_dir, name)
    layout_png = harden_res.get("layout_png") or str(design_dir / "layout" / f"{name}.png")
    if layout_png and Path(layout_png).exists() and layout_summary:
        figs["layout_annotated"] = rf_report.annotate_layout(
            layout_png, layout_summary, design_dir / "layout" / f"{name}_annotated.png")
    out = rf_report.render_report(design_dir, cfg, sim_summary,
                                  {"layout_summary": layout_summary}, figs)
    out["figures"] = figs
    (ctx / "report.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def run(design_dir: str | Path, name: Optional[str] = None,
        skip_layout: bool = False) -> dict:
    """Full flow: prelayout sim → layout → postlayout sim → report."""
    design_dir = Path(design_dir)
    found = find_rf_config(design_dir)
    if not found:
        raise SystemExit(f"no RF-flow config found under {design_dir}/config")
    cfg, cfg_name = found
    name = name or cfg_name
    print(f"[rf_flow] {name}: prelayout RF sweep …")
    pre = simulate(design_dir, cfg, name, stage="prelayout")
    print(f"[rf_flow]   spec_pass={pre['spec_pass']} metrics={pre['metrics']}")
    harden_res, post = {}, pre
    if not skip_layout:
        print(f"[rf_flow] {name}: KLayout layout + parasitics …")
        harden_res = harden(design_dir, cfg, name)
        print(f"[rf_flow]   {klayout_summary(harden_res)}")
        if harden_res.get("ok"):
            print(f"[rf_flow] {name}: postlayout RF sweep …")
            post = postlayout(design_dir, cfg, name)
    print(f"[rf_flow] {name}: report …")
    rep = report(design_dir, cfg, name, pre=pre, post=post, harden_res=harden_res)
    print(f"[rf_flow] done → {rep.get('md')}")
    return {"prelayout": pre, "harden": harden_res, "postlayout": post, "report": rep}


def klayout_summary(res: dict) -> str:
    import klayout_layout as kl
    return kl.build_summary(res)


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AnoaChip RF energy-harvester flow")
    ap.add_argument("--design", help="design directory (contains config/, netlist/, …)")
    ap.add_argument("--name", default=None, help="config/design name (default: auto)")
    ap.add_argument("--stage", default="all",
                    choices=["all", "prelayout", "layout", "postlayout", "report"])
    ap.add_argument("--skip-layout", action="store_true",
                    help="run sim + report only (no KLayout / PDK needed)")
    ap.add_argument("--selftest", action="store_true",
                    help="dependency-free logic check (no ngspice / no KLayout)")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()
    if not args.design:
        ap.error("--design is required (or use --selftest)")

    found = find_rf_config(args.design)
    if not found:
        print(f"ERROR: no RF-flow config under {args.design}/config", file=sys.stderr)
        return 2
    cfg, cfg_name = found
    name = args.name or cfg_name
    if args.stage == "all":
        run(args.design, name, skip_layout=args.skip_layout)
    elif args.stage == "prelayout":
        print(json.dumps(simulate(args.design, cfg, name)["summary"], indent=2, default=str))
    elif args.stage == "layout":
        print(json.dumps(harden(args.design, cfg, name), indent=2, default=str))
    elif args.stage == "postlayout":
        print(json.dumps(postlayout(args.design, cfg, name)["summary"], indent=2, default=str))
    elif args.stage == "report":
        print(json.dumps(report(args.design, cfg, name), indent=2, default=str))
    return 0


def _selftest() -> int:
    cfg = {"flow": "rf_harvester", "circuit_type": "differential CMOS rectifier"}
    assert is_rf_flow(cfg)
    assert is_rf_flow({"topology": "cross-coupled rectifier harvester"})
    assert not is_rf_flow({"flow": "amplifier"})
    print("rf_flow selftest OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
