"""RF-harvester report artifacts for AnoaChip.

The generic `report_agent.py` writes a gain/BW/PM narrative for amplifiers; an RF
energy harvester needs a different first screen: a **system architecture block
diagram**, **per-block schematics**, the **PCE / sensitivity / band** results,
and an **annotated layout image**. This module produces those, mirroring the
hand-built IRIS report generator (`iris_rf/scripts/generate_diagrams.py` +
`render_report.py`).

Public API:
  • architecture_diagram(cfg, out_png)         -> path
  • block_schematics(cfg, out_dir)             -> {block: path}
  • annotate_layout(layout_png, summary, out)  -> path
  • render_report(design_dir, cfg, sim_summary, sweeps, figures) -> {md, html?, pdf?}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
except Exception:  # noqa: BLE001
    plt = None  # type: ignore


# --------------------------------------------------------------------------- #
#  architecture block diagram
# --------------------------------------------------------------------------- #
def architecture_diagram(cfg: dict, out_png: str | Path) -> Optional[str]:
    if plt is None:
        return None
    blocks = [
        ("RF\nMatching\nNetwork", "#dbeafe"),
        ("Injection\nStartup Bias", "#fef3c7"),
        ("Cross-coupled\nRectifier", "#dcfce7"),
        ("Dickson\nCharge Pump", "#fae8ff"),
        ("Storage Cap\n+ Load", "#fee2e2"),
    ]
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.set_xlim(0, len(blocks) * 2.4); ax.set_ylim(0, 3); ax.axis("off")
    x = 0.3
    centers = []
    for label, color in blocks:
        box = FancyBboxPatch((x, 0.8), 1.7, 1.4, boxstyle="round,pad=0.05",
                             fc=color, ec="#334155", lw=1.4)
        ax.add_patch(box)
        ax.text(x + 0.85, 1.5, label, ha="center", va="center", fontsize=10, weight="bold")
        centers.append(x + 1.7)
        x += 2.4
    for i in range(len(blocks) - 1):
        ax.add_patch(FancyArrowPatch((centers[i], 1.5), (centers[i] + 0.7, 1.5),
                                     arrowstyle="-|>", mutation_scale=18, color="#334155", lw=1.6))
    f0 = cfg.get("target_frequency_hz", 45e6) / 1e6
    ax.text(0.3, 2.6, f"{cfg.get('project_name', cfg.get('name','RF Harvester'))} — "
            f"differential RF energy harvester @ ~{f0:.0f} MHz "
            f"({cfg.get('process','gf180mcuD')})", fontsize=11, weight="bold")
    ax.text(0.3, 0.35, "Differential RF in (RFP/RFN)  →  rectified V_rect  →  pumped V_out to load",
            fontsize=9, color="#475569")
    fig.tight_layout(); fig.savefig(out_png, dpi=140, bbox_inches="tight"); plt.close(fig)
    return str(out_png)


# --------------------------------------------------------------------------- #
#  per-block schematics (simple, readable device-level sketches)
# --------------------------------------------------------------------------- #
def _fet(ax, x, y, label, up=True):
    ax.add_patch(Rectangle((x, y), 0.5, 0.9, fc="#e2e8f0", ec="#334155"))
    ax.plot([x - 0.3, x], [y + 0.45, y + 0.45], color="#334155")  # gate
    ax.text(x + 0.25, y + 1.05, label, ha="center", fontsize=8)


def block_schematics(cfg: dict, out_dir: str | Path) -> Dict[str, str]:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if plt is None:
        return {}
    rect = cfg.get("rectifier", {}); pump = cfg.get("charge_pump", {})
    mn = cfg.get("matching_network", {})
    specs = {
        "matching": [
            "Off-chip pi-like differential match",
            f"Series L = {mn.get('series_inductor_h', 6.8e-7)*1e9:.0f} nH",
            f"Shunt C = {mn.get('shunt_cap_f', 1.84e-11)*1e12:.1f} pF",
            f"Damping R = {mn.get('damping_res_ohm', 1.0)} Ohm",
            f"Voltage step-up ≈ {mn.get('effective_voltage_gain', 9.0)}x",
        ],
        "bias": [
            "Injection-assisted startup bias",
            f"Bias PMOS {rect.get('bias_pmos_w_um',4.0)}/{rect.get('bias_pmos_l_um',1.0)} um",
            f"Bias NMOS {rect.get('bias_nmos_w_um',2.0)}/{rect.get('bias_nmos_l_um',1.0)} um",
            f"Injection cap = {rect.get('inject_cap_pf',0.6)} pF",
        ],
        "rectifier": [
            "Differential cross-coupled CMOS rectifier",
            f"PMOS {rect.get('pmos_w_um',40.0)}/{rect.get('pmos_l_um',0.28)} um x{rect.get('pmos_nf',4)}",
            f"NMOS {rect.get('nmos_w_um',20.0)}/{rect.get('nmos_l_um',0.28)} um x{rect.get('nmos_nf',4)}",
            "Self-driven gates → low V_th, high PCE",
        ],
        "pump": [
            "3-stage Dickson charge pump",
            f"Diode-FET {pump.get('diode_w_um',16.0)}/{pump.get('diode_l_um',0.28)} um x{pump.get('diode_nf',4)}",
            f"Stage cap = {pump.get('stage_cap_pf',1.2)} pF",
            f"Storage cap = {pump.get('storage_cap_pf',20.0)} pF",
        ],
    }
    titles = {"matching": "Matching Network", "bias": "Startup / Injection Bias",
              "rectifier": "Cross-coupled Rectifier", "pump": "Dickson Charge Pump"}
    out: Dict[str, str] = {}
    for key, lines in specs.items():
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        ax.axis("off"); ax.set_xlim(0, 6); ax.set_ylim(0, 5)
        ax.add_patch(FancyBboxPatch((0.2, 0.3), 5.6, 4.4, boxstyle="round,pad=0.05",
                                    fc="#f8fafc", ec="#334155", lw=1.2))
        ax.text(3, 4.4, titles[key], ha="center", fontsize=12, weight="bold", color="#0f172a")
        for i, ln in enumerate(lines):
            ax.text(0.6, 3.6 - i * 0.62, f"• {ln}", fontsize=9.5, color="#1f2937")
        path = out_dir / f"fig_schematic_{key}.png"
        fig.tight_layout(); fig.savefig(path, dpi=140, bbox_inches="tight"); plt.close(fig)
        out[key] = str(path)
    return out


# --------------------------------------------------------------------------- #
#  annotated layout image
# --------------------------------------------------------------------------- #
def annotate_layout(layout_png: str | Path, summary: dict,
                    out_png: str | Path) -> Optional[str]:
    """Overlay block labels + bounding boxes on a rendered layout PNG (PIL)."""
    layout_png = Path(layout_png)
    if not layout_png.exists():
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore
    except Exception:  # noqa: BLE001
        return None
    img = Image.open(layout_png).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    die = float(summary.get("die_um", 500.0)) or 500.0
    blocks = summary.get("blocks", {})
    # image y grows downward; layout y grows upward → flip
    for name, b in blocks.items():
        x1 = b["x"] / die * W
        x2 = (b["x"] + b["w"]) / die * W
        y1 = H - (b["y"] + b["h"]) / die * H
        y2 = H - b["y"] / die * H
        draw.rectangle([x1, y1, x2, y2], outline=(220, 30, 30), width=3)
        draw.text((x1 + 3, y1 + 3), name, fill=(220, 30, 30), font=font)
    draw.text((8, 8), f"{summary.get('name','layout')}  ({die:.0f} x {die:.0f} um)",
              fill=(10, 30, 90), font=font)
    img.save(out_png)
    return str(out_png)


# --------------------------------------------------------------------------- #
#  report assembly
# --------------------------------------------------------------------------- #
def _hz(v):
    if v is None:
        return "–"
    return f"{v/1e6:.0f} MHz" if v >= 1e6 else f"{v/1e3:.0f} kHz"


def render_report(design_dir: str | Path, cfg: dict, sim_summary: dict,
                  sweeps: dict, figures: dict) -> dict:
    """Assemble report/report.md (+ html/pdf if libs available).

    figures keys used when present: architecture, schematics(dict), power_sweep,
    band_rolloff, layout_annotated.
    """
    design_dir = Path(design_dir)
    rep = design_dir / "report"; rep.mkdir(parents=True, exist_ok=True)
    name = cfg.get("project_name", cfg.get("name", "RF Harvester"))
    spec = cfg.get("spec", {})

    def rel(p):
        try:
            return Path(p).resolve().relative_to(rep.resolve()).as_posix()
        except Exception:  # noqa: BLE001
            return str(p)

    L: List[str] = []
    L.append(f"# {name} — RF Energy-Harvester Design Report\n")
    L.append(f"*Process: {cfg.get('process','gf180mcuD')} · "
             f"Circuit: {cfg.get('description','injection-assisted differential CMOS rectifier + Dickson charge pump')}*\n")

    # 1. Architecture
    L.append("## 1. System architecture\n")
    if figures.get("architecture"):
        L.append(f"![Architecture block diagram]({rel(figures['architecture'])})\n")
    L.append("The harvester chains an off-chip matching network, an injection-assisted "
             "startup bias, a differential cross-coupled CMOS rectifier, a multi-stage "
             "Dickson charge pump and an on-chip storage capacitor into the load.\n")

    # 2. Per-block schematics
    L.append("## 2. Per-block schematics\n")
    for key in ("matching", "bias", "rectifier", "pump"):
        p = (figures.get("schematics") or {}).get(key)
        if p:
            L.append(f"![{key} schematic]({rel(p)})\n")

    # 3. RF verification results
    L.append("## 3. RF simulation results\n")
    L.append("| Metric | Result | Target |")
    L.append("|---|---|---|")
    pce = sim_summary.get("peak_pce_pct")
    L.append(f"| Peak PCE | {('%.1f%%' % pce) if pce is not None else '–'} | "
             f"{spec.get('pce_pct', '–')} |")
    sens = sim_summary.get("sensitivity_dbm")
    L.append(f"| Sensitivity ({_hz(sim_summary.get('sensitivity_freq_hz'))}) | "
             f"{('%g dBm' % sens) if sens is not None else '–'} | {spec.get('sensitivity_dbm','–')} |")
    vout = sim_summary.get("vout_at_0dbm_v")
    L.append(f"| V_out @ 0 dBm | {('%.2f V' % vout) if vout is not None else '–'} | "
             f"{spec.get('vout_v','–')} |")
    L.append(f"| Upper band limit | {_hz(sim_summary.get('band_upper_hz'))} | "
             f"{spec.get('band_upper_hz','–')} |\n")
    if figures.get("power_sweep"):
        L.append(f"![Power sweep / PCE]({rel(figures['power_sweep'])})\n")
    if figures.get("band_rolloff"):
        L.append(f"![Band-limit roll-off]({rel(figures['band_rolloff'])})\n")

    # 4. Layout
    L.append("## 4. Layout\n")
    if figures.get("layout_annotated"):
        L.append(f"![Annotated layout]({rel(figures['layout_annotated'])})\n")
    lay = sweeps.get("layout_summary", {})
    if lay:
        L.append(f"KLayout-generated GDS on {cfg.get('process','gf180mcuD')} "
                 f"(die {lay.get('die_um','?')} µm, {len(lay.get('nets',[]))} routed nets, "
                 f"PCells: {'yes' if lay.get('used_pcells') else 'fallback'}). "
                 f"Route parasitics extracted for post-layout SPICE.\n")

    md = rep / "report.md"
    md.write_text("\n".join(L))
    out = {"md": str(md)}

    # optional html/pdf
    try:
        import markdown  # type: ignore
        html = markdown.markdown("\n".join(L), extensions=["tables", "fenced_code"])
        html_full = f"<html><head><meta charset='utf-8'></head><body>{html}</body></html>"
        hp = rep / "report.html"; hp.write_text(html_full); out["html"] = str(hp)
        try:
            from weasyprint import HTML  # type: ignore
            pp = rep / "report.pdf"
            HTML(string=html_full, base_url=str(rep)).write_pdf(str(pp))
            out["pdf"] = str(pp)
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass
    return out


def _selftest() -> int:
    import tempfile
    cfg = {"project_name": "IRIS", "process": "gf180mcuD",
           "target_frequency_hz": 45e6, "rectifier": {}, "charge_pump": {},
           "matching_network": {}, "spec": {"pce_pct": ">= 10", "vout_v": ">= 1.2"}}
    d = Path(tempfile.mkdtemp())
    figs = {"architecture": architecture_diagram(cfg, d / "arch.png"),
            "schematics": block_schematics(cfg, d)}
    summ = {"peak_pce_pct": 12.3, "sensitivity_dbm": -12, "sensitivity_freq_hz": 45e6,
            "vout_at_0dbm_v": 1.55, "band_upper_hz": 120e6}
    (d / "config").mkdir(); (d / "report").mkdir()
    out = render_report(d, cfg, summ, {"layout_summary": {}}, figs)
    assert Path(out["md"]).exists()
    print("rf_report selftest OK:", json.dumps({k: bool(v) for k, v in figs.items()}))
    return 0


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        raise SystemExit(_selftest())
    print(__doc__)
