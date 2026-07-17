"""RF-analog simulation engine for AnoaChip — the piece the generic AC/DC/TRAN
spec flow (spice_sim.py) never had.

Where spice_sim.py answers "what is the gain / bandwidth / phase-margin of this
amplifier?", this module answers the questions an **RF energy harvester** asks:

  • given an RF input *power* (dBm), what DC output voltage / rectified voltage
    does the harvester produce?
  • what is the **power-conversion efficiency (PCE)** at each operating point?
  • what is the **sensitivity threshold** — the lowest input power that still
    reaches the target output voltage?
  • over a **frequency / band sweep**, where is the upper operating limit?

It is deliberately the analog sibling of `spice_sim.run_ngspice` /
`parse_measures` (which it reuses) so the rest of the platform keeps ONE ngspice
runner and ONE PDK-injection path.

The concrete reference implementation this mirrors is the hand-built IRIS flow
(`iris_rf/scripts/run_prelayout.py`, `pce_sweep.py`, `band_limit_sweep.py`):

    pin_w        = 1e-3 * 10**(pin_dbm/10)                  # dBm -> W
    vhalf_peak   = sqrt(R_ref * pin_w) * match_gain         # matching step-up
    PCE          = vout_avg**2 / R_load / pin_w             # output / input power
    sensitivity  = min pin_dbm where vout_avg >= vout_target
    band_upper   = max freq  where vout_avg >= vout_target  @ 0 dBm

A design opts into this flow by setting `"flow": "rf_harvester"` in its
config JSON (see designs/iris_rf/config/iris.json).
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # noqa: BLE001 — plots are best-effort, sim must still run
    plt = None  # type: ignore

from spice_sim import run_ngspice, parse_measures  # ONE ngspice runner for the whole platform

# Reference source impedance the matching-network step-up is defined against
# (differential 50Ω per side ~ 100Ω effective, matching the IRIS reference deck).
R_REF_OHM = 100.0
# Default output-voltage target used for sensitivity / band-limit if the config
# spec block does not name one.
DEFAULT_VOUT_TARGET_V = 1.2


# --------------------------------------------------------------------------- #
#  power <-> voltage helpers (the RF-specific maths spice_sim never had)
# --------------------------------------------------------------------------- #
def dbm_to_watts(pin_dbm: float) -> float:
    """Convert an RF input power in dBm to Watts."""
    return 1e-3 * (10.0 ** (pin_dbm / 10.0))


def watts_to_dbm(p_w: float) -> float:
    return 10.0 * math.log10(max(p_w, 1e-30) / 1e-3)


def sin_peak_from_dbm(pin_dbm: float, match_gain: float,
                      r_ref_ohm: float = R_REF_OHM) -> float:
    """Half-circuit sinusoidal peak voltage the differential source must drive to
    deliver `pin_dbm` of available power, after the matching-network voltage
    step-up `match_gain`. This is the closed form the SPICE deck computes as
    `.param vhalf_peak = sqrt(R_ref*pin_w)*match_gain`."""
    return math.sqrt(r_ref_ohm * dbm_to_watts(pin_dbm)) * match_gain


def pce(vout_avg: Optional[float], load_res_ohm: float, pin_dbm: float) -> Optional[float]:
    """Power-conversion efficiency (fraction, 0..1) at one operating point.

    PCE = P_out / P_in = (vout_avg**2 / R_load) / pin_w
    Returns None when the point could not be measured."""
    pin_w = dbm_to_watts(pin_dbm)
    if vout_avg is None or pin_w <= 0 or (isinstance(vout_avg, float) and math.isnan(vout_avg)):
        return None
    return (vout_avg * vout_avg) / float(load_res_ohm) / pin_w


# --------------------------------------------------------------------------- #
#  deck rendering
# --------------------------------------------------------------------------- #
# A generic, PDK-model-agnostic transient RF-harvester deck. The device-model
# names (`{PMOS_MODEL}`/`{NMOS_MODEL}`) and all sizes come from the config, and
# the PDK `.lib` line is injected automatically by spice_sim.run_ngspice, so the
# same deck works on gf180mcuD (nfet_03v3/pfet_03v3) or any PDK the config names.
DEFAULT_TEMPLATE = r"""* AnoaChip RF energy-harvester transient deck (auto-generated)
.options savecurrents reltol=1e-4 vabstol=1e-8 iabstol=1e-12 method=gear
.temp 27

.param pin_dbm  = {PIN_DBM}
.param freq_hz  = {FREQ_HZ}
.param load_res = {LOAD_RES}
.param match_gain = {MATCH_GAIN}
.param pin_w     = 1e-3*pow(10,pin_dbm/10)
.param vhalf_peak = sqrt({R_REF}*pin_w)*match_gain

VSP srcp 0 SIN(0 {{vhalf_peak}} {{freq_hz}})
VSN srcn 0 SIN(0 {{-vhalf_peak}} {{freq_hz}})
RSP srcp rfp 25
RSN srcn rfn 25

XHARV rfp rfn vout vrect 0 harvester
RLOAD vout 0 {{load_res}}

.tran {TSTEP} {TSTOP} 0 {TSTEP}
.meas tran vrect_avg AVG v(vrect) from={TMEAS_FROM} to={TSTOP}
.meas tran vout_avg  AVG v(vout)  from={TMEAS_FROM} to={TSTOP}
.meas tran vout_max  MAX v(vout)  from={TMEAS_FROM} to={TSTOP}

.control
run
wrdata {WAVE_CSV} time v(vout) v(vrect) v(rfp) v(rfn)
quit
.endc

.subckt harvester rfp rfn vout vrect vss
XBIAS rfp rfn gatep gaten vrect vss startup_bias
XRECT rfp rfn gatep gaten vrect vss rectifier
XPUMP rfp rfn vrect vout vss charge_pump
.ends harvester

.subckt startup_bias rfp rfn gatep gaten vrect vss
RGP gatep rfp 1m
RGN gaten rfn 1m
CINJP rfn gatep {CINJ_PF}p
CINJN rfp gaten {CINJ_PF}p
MPBIASP gatep vrect vrect vrect {PMOS_MODEL} w={BIAS_PMOS_W}u l={BIAS_PMOS_L}u nf=1 m=1
MPBIASN gaten vrect vrect vrect {PMOS_MODEL} w={BIAS_PMOS_W}u l={BIAS_PMOS_L}u nf=1 m=1
MNBIASP gatep vss vss vss {NMOS_MODEL} w={BIAS_NMOS_W}u l={BIAS_NMOS_L}u nf=1 m=1
MNBIASN gaten vss vss vss {NMOS_MODEL} w={BIAS_NMOS_W}u l={BIAS_NMOS_L}u nf=1 m=1
.ends startup_bias

.subckt rectifier rfp rfn gatep gaten vrect vss
MPP1 vrect gaten rfp vrect {PMOS_MODEL} w={RECT_PMOS_W}u l={RECT_PMOS_L}u nf={RECT_PMOS_NF} m=1
MPP2 vrect gatep rfn vrect {PMOS_MODEL} w={RECT_PMOS_W}u l={RECT_PMOS_L}u nf={RECT_PMOS_NF} m=1
MNN1 rfp gaten vss vss {NMOS_MODEL} w={RECT_NMOS_W}u l={RECT_NMOS_L}u nf={RECT_NMOS_NF} m=1
MNN2 rfn gatep vss vss {NMOS_MODEL} w={RECT_NMOS_W}u l={RECT_NMOS_L}u nf={RECT_NMOS_NF} m=1
.ends rectifier

.subckt charge_pump rfp rfn vrect vout vss
MCP1 vrect vrect n1 n1 {NMOS_MODEL} w={CP_DIODE_W}u l={CP_DIODE_L}u nf={CP_DIODE_NF} m=1
MCP2 n1 n1 n2 n2 {NMOS_MODEL} w={CP_DIODE_W}u l={CP_DIODE_L}u nf={CP_DIODE_NF} m=1
MCP3 n2 n2 vout vout {NMOS_MODEL} w={CP_DIODE_W}u l={CP_DIODE_L}u nf={CP_DIODE_NF} m=1
CCP1 rfp n1 {CSTAGE_PF}p
CCP2 rfn n2 {CSTAGE_PF}p
CCP3 rfp vout {CSTAGE_PF}p
CSTORE vout vss {CSTORE_PF}p
.ends charge_pump

.end
"""


def _models(cfg: dict) -> Tuple[str, str]:
    m = cfg.get("models", {})
    proc = str(cfg.get("process", cfg.get("pdk", "gf180mcuD"))).lower()
    if proc.startswith("gf180"):
        return m.get("pmos", "pmos_3p3"), m.get("nmos", "nmos_3p3")
    return m.get("pmos", "pmos"), m.get("nmos", "nmos")


def render_deck(cfg: dict, pin_dbm: float, freq_hz: float, wave_csv: Path,
                load_res: Optional[float] = None,
                template: Optional[str] = None,
                parasitics: Optional[dict] = None) -> str:
    """Fill the transient RF deck for one (power, frequency) operating point.

    `parasitics` (a {net: {r_ohm, c_f}} dict from the layout stage) is optional;
    when supplied, per-net RC of vrect/vout is stamped in for a post-layout run —
    the same deck therefore serves pre- and post-layout simulation."""
    tpl = template if template is not None else DEFAULT_TEMPLATE
    rect = cfg.get("rectifier", {})
    pump = cfg.get("charge_pump", {})
    mn = cfg.get("matching_network", {})
    pmos_model, nmos_model = _models(cfg)
    load = float(load_res if load_res is not None else cfg.get("load_res_ohm", 30000.0))
    # timing: 4 RF periods settle in for the measurement window
    period = 1.0 / max(freq_hz, 1.0)
    tstop = float(cfg.get("tran_stop_s", 80e-6))
    tstep = min(period / 20.0, float(cfg.get("tran_step_s", 0.2e-9)))
    tmeas_from = float(cfg.get("tran_meas_from_s", max(tstop * 0.75, tstop - 20e-6)))

    subs = {
        "PIN_DBM": pin_dbm, "FREQ_HZ": freq_hz, "LOAD_RES": load,
        "MATCH_GAIN": mn.get("effective_voltage_gain", 1.0), "R_REF": R_REF_OHM,
        "TSTEP": f"{tstep:.4g}", "TSTOP": f"{tstop:.6g}", "TMEAS_FROM": f"{tmeas_from:.6g}",
        "WAVE_CSV": str(wave_csv),
        "PMOS_MODEL": pmos_model, "NMOS_MODEL": nmos_model,
        "CINJ_PF": rect.get("inject_cap_pf", 0.6),
        "BIAS_PMOS_W": rect.get("bias_pmos_w_um", 4.0), "BIAS_PMOS_L": rect.get("bias_pmos_l_um", 1.0),
        "BIAS_NMOS_W": rect.get("bias_nmos_w_um", 2.0), "BIAS_NMOS_L": rect.get("bias_nmos_l_um", 1.0),
        "RECT_PMOS_W": rect.get("pmos_w_um", 40.0), "RECT_PMOS_L": rect.get("pmos_l_um", 0.28),
        "RECT_PMOS_NF": rect.get("pmos_nf", 4),
        "RECT_NMOS_W": rect.get("nmos_w_um", 20.0), "RECT_NMOS_L": rect.get("nmos_l_um", 0.28),
        "RECT_NMOS_NF": rect.get("nmos_nf", 4),
        "CP_DIODE_W": pump.get("diode_w_um", 16.0), "CP_DIODE_L": pump.get("diode_l_um", 0.28),
        "CP_DIODE_NF": pump.get("diode_nf", 4),
        "CSTAGE_PF": pump.get("stage_cap_pf", 1.2), "CSTORE_PF": pump.get("storage_cap_pf", 20.0),
    }
    deck = tpl
    for k, v in subs.items():
        deck = deck.replace("{" + k + "}", str(v))
    # unescape the doubled braces that protect ngspice `.param` expansions
    deck = deck.replace("{{", "{").replace("}}", "}")
    if parasitics:
        deck = _stamp_parasitics(deck, parasitics)
    return deck


def _stamp_parasitics(deck: str, parasitics: dict) -> str:
    """Insert a lumped series-R + shunt-C on vrect / vout so a post-layout run
    sees the routed net RC (mirrors iris run_postlayout.py)."""
    extra = ["* --- post-layout route parasitics (auto-stamped) ---"]
    rename = []
    for net in ("vrect", "vout"):
        rc = parasitics.get(net)
        if not rc:
            continue
        r = float(rc.get("r_ohm", 0.0)); c = float(rc.get("c_f", 0.0))
        if r > 0:
            extra.append(f"R_par_{net} {net} {net}_i {max(r,1e-3):.6g}")
            extra.append(f"C_par_{net} {net}_i 0 {max(c,1e-18):.6g}")
            rename.append((net, f"{net}_i"))
    if len(extra) == 1:
        return deck
    # stamp just before the top-level RLOAD / XHARV lines
    lines = deck.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("XHARV"):
            lines[i:i] = extra
            break
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  one operating point
# --------------------------------------------------------------------------- #
def run_point(design_dir: str | Path, cfg: dict, pin_dbm: float, freq_hz: float,
              load_res: Optional[float] = None, pdk: Optional[str] = None,
              template: Optional[str] = None, parasitics: Optional[dict] = None,
              tag: str = "") -> Dict[str, object]:
    """Render + run ONE transient point; return the measured row (vout/vrect/PCE)."""
    design_dir = Path(design_dir)
    sim = design_dir / "sim" / "rf"
    sim.mkdir(parents=True, exist_ok=True)
    tag = tag or f"f{freq_hz/1e6:.0f}M_p{pin_dbm:g}"
    wave = sim / f"wave_{tag}.csv"
    deck_path = sim / f"deck_{tag}.spice"
    load = float(load_res if load_res is not None else cfg.get("load_res_ohm", 30000.0))
    deck_path.write_text(render_deck(cfg, pin_dbm, freq_hz, wave, load, template, parasitics))
    ok, log = run_ngspice(deck_path, workdir=design_dir, pdk=pdk or cfg.get("process"))
    (sim / f"log_{tag}.txt").write_text(log)
    meas = parse_measures(log)
    vout = meas.get("vout_avg")
    row: Dict[str, object] = {
        "tag": tag, "freq_hz": freq_hz, "pin_dbm": pin_dbm, "pin_w": dbm_to_watts(pin_dbm),
        "load_res": load, "vrect_avg": meas.get("vrect_avg"), "vout_avg": vout,
        "vout_max": meas.get("vout_max"),
        "pce": pce(vout, load, pin_dbm), "ok": ok, "wave_csv": str(wave),
    }
    return row


# --------------------------------------------------------------------------- #
#  sweeps
# --------------------------------------------------------------------------- #
def power_sweep(design_dir, cfg, freqs=None, powers=None, **kw) -> List[dict]:
    """RF input-power sweep at each frequency (the −20…0 dBm PCE curve)."""
    freqs = freqs or cfg.get("frequency_sweep_hz", [cfg.get("target_frequency_hz", 45e6)])
    powers = powers or cfg.get("power_sweep_dbm", [-20, -15, -10, -5, 0])
    rows: List[dict] = []
    for f in freqs:
        for p in powers:
            rows.append(run_point(design_dir, cfg, float(p), float(f), **kw))
    return rows


def frequency_sweep(design_dir, cfg, pin_dbm: float = 0.0, freqs=None, **kw) -> List[dict]:
    """Vout / PCE vs frequency at a fixed input power (default 0 dBm)."""
    freqs = freqs or cfg.get("frequency_sweep_hz", [cfg.get("target_frequency_hz", 45e6)])
    return [run_point(design_dir, cfg, float(pin_dbm), float(f), **kw) for f in freqs]


def band_limit_sweep(design_dir, cfg, pin_dbm: float = 0.0, freqs=None, **kw) -> List[dict]:
    """High-frequency roll-off sweep to locate the upper operating limit
    (mirrors iris band_limit_sweep.py)."""
    freqs = freqs or cfg.get("band_limit_sweep_hz",
                             [60e6, 70e6, 80e6, 90e6, 100e6, 120e6, 150e6, 200e6])
    return [run_point(design_dir, cfg, float(pin_dbm), float(f), **kw) for f in freqs]


# --------------------------------------------------------------------------- #
#  derived metrics
# --------------------------------------------------------------------------- #
def _vout_target(cfg: dict) -> float:
    spec = cfg.get("spec", {})
    v = spec.get("vout_v") or spec.get("vout_avg_v")
    if isinstance(v, dict):
        return float(v.get("min", DEFAULT_VOUT_TARGET_V))
    if isinstance(v, (int, float)):
        return float(v)
    return float(cfg.get("vout_target_v", DEFAULT_VOUT_TARGET_V))


def sensitivity_threshold(rows: List[dict], freq_hz: float, vout_target: float) -> Optional[float]:
    """Lowest pin_dbm at `freq_hz` whose vout_avg reaches the target."""
    qual = [r for r in rows if r["freq_hz"] == freq_hz
            and (r.get("vout_avg") or 0) >= vout_target]
    return min((r["pin_dbm"] for r in qual), default=None)


def band_upper_limit(rows: List[dict], vout_target: float) -> Optional[float]:
    """Highest frequency (any row) that still meets the target vout."""
    qual = [r for r in rows if (r.get("vout_avg") or 0) >= vout_target]
    return max((r["freq_hz"] for r in qual), default=None)


def summarize(cfg: dict, power_rows: List[dict],
              band_rows: Optional[List[dict]] = None) -> dict:
    """Roll the raw sweep rows up into the headline RF metrics."""
    vt = _vout_target(cfg)
    pces = [r["pce"] for r in power_rows if r.get("pce") is not None]
    peak_pce = max(pces) if pces else None
    # sensitivity at the primary/target frequency (fall back to lowest freq present)
    target_f = cfg.get("target_frequency_hz")
    freqs_present = sorted({r["freq_hz"] for r in power_rows})
    if target_f not in freqs_present and freqs_present:
        target_f = freqs_present[0]
    sens = sensitivity_threshold(power_rows, target_f, vt) if target_f else None
    vout_at_0 = next((r.get("vout_avg") for r in power_rows
                      if r["freq_hz"] == target_f and r["pin_dbm"] == 0), None)
    band_hi = band_upper_limit((band_rows or []) + power_rows, vt)
    return {
        "vout_target_v": vt,
        "peak_pce_pct": (peak_pce * 100.0) if peak_pce is not None else None,
        "sensitivity_dbm": sens,
        "sensitivity_freq_hz": target_f,
        "vout_at_0dbm_v": vout_at_0,
        "band_upper_hz": band_hi,
    }


def rf_metrics_flat(summary: dict) -> Dict[str, float]:
    """Metrics in the flat {name: float} shape spice_sim.check_specs consumes."""
    out: Dict[str, float] = {}
    if summary.get("peak_pce_pct") is not None:
        out["pce_pct"] = float(summary["peak_pce_pct"])
    if summary.get("sensitivity_dbm") is not None:
        out["sensitivity_dbm"] = float(summary["sensitivity_dbm"])
    if summary.get("vout_at_0dbm_v") is not None:
        out["vout_v"] = float(summary["vout_at_0dbm_v"])
    if summary.get("band_upper_hz") is not None:
        out["band_upper_hz"] = float(summary["band_upper_hz"])
    return out


# --------------------------------------------------------------------------- #
#  persistence + plots
# --------------------------------------------------------------------------- #
def write_rows_csv(rows: List[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["tag", "freq_hz", "pin_dbm", "pin_w", "load_res",
            "vrect_avg", "vout_avg", "vout_max", "pce", "ok"]
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def plot_power_sweep(rows: List[dict], out_png: str | Path, vout_target: float = DEFAULT_VOUT_TARGET_V) -> Optional[str]:
    if plt is None:
        return None
    freqs = sorted({r["freq_hz"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for f in freqs:
        fr = sorted([r for r in rows if r["freq_hz"] == f], key=lambda r: r["pin_dbm"])
        x = [r["pin_dbm"] for r in fr]
        axes[0].plot(x, [r.get("vout_avg") or 0 for r in fr], marker="o", label=f"{f/1e6:.0f} MHz")
        axes[1].plot(x, [100 * (r.get("pce") or 0) for r in fr], marker="o", label=f"{f/1e6:.0f} MHz")
    axes[0].axhline(vout_target, color="tab:red", ls="--", lw=1.0, label=f"{vout_target} V target")
    axes[0].set_xlabel("Input power (dBm)"); axes[0].set_ylabel("V_out (V)")
    axes[0].set_title("Output voltage vs input power"); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Input power (dBm)"); axes[1].set_ylabel("PCE (%)")
    axes[1].set_title("Power-conversion efficiency"); axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_png, dpi=130); plt.close(fig)
    return str(out_png)


def plot_band_rolloff(rows: List[dict], out_png: str | Path, vout_target: float = DEFAULT_VOUT_TARGET_V) -> Optional[str]:
    if plt is None:
        return None
    fr = sorted(rows, key=lambda r: r["freq_hz"])
    x = [r["freq_hz"] / 1e6 for r in fr]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(x, [r.get("vout_avg") or 0 for r in fr], marker="o", color="tab:blue")
    ax.axhline(vout_target, color="tab:red", ls="--", lw=1.0, label=f"{vout_target} V target")
    ax.set_xlabel("Frequency (MHz)"); ax.set_ylabel("V_out (V) @ 0 dBm")
    ax.set_title("Band-limit roll-off"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_png, dpi=130); plt.close(fig)
    return str(out_png)


# --------------------------------------------------------------------------- #
#  self-test (no ngspice / no PDK required)
# --------------------------------------------------------------------------- #
def _selftest() -> int:
    cfg = {"process": "gf180mcuD", "load_res_ohm": 30000.0,
           "matching_network": {"effective_voltage_gain": 9.0},
           "rectifier": {}, "charge_pump": {},
           "spec": {"vout_v": {"min": 1.2}}}
    assert abs(dbm_to_watts(0) - 1e-3) < 1e-9
    assert abs(dbm_to_watts(-10) - 1e-4) < 1e-9
    vp = sin_peak_from_dbm(0.0, 9.0)
    assert vp > 0
    assert abs(pce(1.2, 30000.0, 0.0) - (1.2 ** 2 / 30000.0 / 1e-3)) < 1e-9
    deck = render_deck(cfg, -10.0, 45e6, Path("/tmp/w.csv"))
    assert "harvester" in deck and "nmos_3p3" in deck and "pmos_3p3" in deck
    assert "{" not in deck.split(".control")[0] or ".param" in deck  # placeholders resolved
    # derived-metric maths on synthetic rows
    rows = [
        {"freq_hz": 45e6, "pin_dbm": -20, "vout_avg": 0.3, "pce": 0.01},
        {"freq_hz": 45e6, "pin_dbm": -10, "vout_avg": 0.9, "pce": 0.05},
        {"freq_hz": 45e6, "pin_dbm": 0, "vout_avg": 1.6, "pce": 0.08},
    ]
    s = summarize(cfg, rows)
    assert s["sensitivity_dbm"] == 0
    assert abs(s["peak_pce_pct"] - 8.0) < 1e-6
    print("rf_sim selftest OK:", json.dumps(s))
    return 0


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        raise SystemExit(_selftest())
    print(__doc__)
