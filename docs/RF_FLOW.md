# RF Energy-Harvester Flow (`flow: rf_harvester`)

AnoaChip's default pipeline verifies amplifier-style analog blocks with AC/DC/TRAN
specs (gain / bandwidth / phase-margin) and lays them out with **Glayout**
(gdsfactory). RF energy harvesters need a different toolbox: an RF *power* stimulus,
**power-conversion efficiency (PCE)**, a **sensitivity threshold**, a **band limit**,
and a **KLayout `pya`** programmatic layout on **GF180MCU** PDK PCells.

This document describes the RF flow added on the `feat_iris_rf_flow` branch, whose
concrete reference is the hand-built **IRIS** harvester (`iris_rf/scripts/*`).

## Opting in

A design joins the RF flow purely by config — no code change per design:

```json
{
  "name": "iris",
  "flow": "rf_harvester",
  "process": "gf180mcuD",
  "layout_style": "klayout_pya",
  "target_frequency_hz": 45e6,
  "power_sweep_dbm": [-20,-15,-10,-5,0],
  "frequency_sweep_hz": [30e6,45e6,60e6],
  "band_limit_sweep_hz": [60e6,80e6,100e6,120e6,150e6,200e6],
  "load_res_ohm": 30000,
  "spec": { "pce_pct": {"min":10}, "sensitivity_dbm": {"max":-10}, "vout_v": {"min":1.2} },
  "matching_network": { "effective_voltage_gain": 9.0 },
  "rectifier": { "pmos_w_um":40, "nmos_w_um":20, "inject_cap_pf":0.6 },
  "charge_pump": { "diode_w_um":16, "stage_cap_pf":1.2, "storage_cap_pf":20 }
}
```

See the full working example: [`designs/iris_rf/config/iris.json`](../designs/iris_rf/config/iris.json).

`app.py`'s `agent_simulate` / `agent_harden` / `agent_report` detect the flag
(`_rf_flow_ctx`) and hand off to `rf_flow`. Nothing else in the platform changes.

## Stages and modules

| Stage | Module | What it does |
|---|---|---|
| Simulate | `rf_sim.py` | dBm→W stimulus, differential SIN sources, transient deck render, **power sweep** (−20…0 dBm) × **frequency sweep**, **band-limit sweep**, `.meas` parse, **PCE**, **sensitivity**, upper-band metrics, PCE/rolloff plots. Reuses `spice_sim.run_ngspice`/`parse_measures` so the platform keeps one ngspice runner + one PDK-injection path. |
| Harden | `klayout_layout.py` + `klayout_harness.py` | KLayout `pya` GDS build instantiating **GF180MCU PCells** (`pmos_3p3`/`nmos_3p3`/`cap_mim`) from the vendored `gf180mcu-pdk` pymacros, route-segment **RC parasitic extraction**, headless GDS→PNG. Runs in a subprocess (crash isolation, like `glayout_harness`). |
| Post-layout | `rf_sim` (via `rf_flow.postlayout`) | Re-runs the RF sweep with extracted route RC stamped onto `vrect`/`vout`. |
| Report | `rf_report.py` | Architecture block diagram, per-block schematics (matching / bias / rectifier / pump), annotated layout image, PCE/sensitivity/band spec-comparison table → `report.md` (+ HTML/PDF). |
| Orchestrate | `rf_flow.py` | `is_rf_flow` / `find_rf_config` + `simulate`/`harden`/`postlayout`/`report`/`run`, and a CLI. |

## Running standalone (CLI)

```bash
export PDK_ROOT=$(pwd)/../pdks           # gf180mcuD ngspice models
export PYTHONPATH=src/anoa_chip

# full flow: prelayout sweep → KLayout layout + parasitics → postlayout → report
python -m anoa_chip.rf_flow --design designs/iris_rf

# individual stages
python -m anoa_chip.rf_flow --design designs/iris_rf --stage layout
python -m anoa_chip.rf_flow --design designs/iris_rf --stage report

# sim + report only (no KLayout / PDK), or logic-only self-checks
python -m anoa_chip.rf_flow --design designs/iris_rf --skip-layout
python -m anoa_chip.rf_flow --selftest
python src/anoa_chip/rf_sim.py --selftest
python src/anoa_chip/rf_report.py --selftest
```

## Key formulas (match the IRIS reference)

```
pin_w       = 1e-3 * 10**(pin_dbm/10)                # dBm → W
vhalf_peak  = sqrt(R_ref * pin_w) * match_gain       # matching step-up (R_ref = 100 Ω)
PCE         = vout_avg**2 / R_load / pin_w           # output / input power
sensitivity = min pin_dbm where vout_avg >= vout_target
band_upper  = max freq   where vout_avg >= vout_target  @ 0 dBm
```

## Environment

`klayout`(pya), `gdstk`, `matplotlib`, `pillow`, `numpy` arrive via the existing
`glayout` dependency; `ngspice` + the `gf180mcuD` PDK are system installs (see
`scripts/install.sh`). The RF report additionally uses `markdown` + `weasyprint`
(both optional — `report.md` is always written even if they are absent). The
layout backend degrades gracefully: if PCells cannot be registered it falls back
to COMP footprints so a GDS + parasitics are still produced.
