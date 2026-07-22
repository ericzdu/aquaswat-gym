"""Phase-0 bring-up spike (go/no-go). See RL_ENVIRONMENT_PLAN.md § Bring-up spike.

Proves, on the CURRENT aquacrop (3.1.0) API, that we can drive one maize season in-season with an
agent-controllable irrigation policy — the single load-bearing unknown for AquaCropEnv.

PINNED current-API contract (verified 2026-07-15, aquacrop 3.1.0):
    init            model.run_model(num_steps=1, initialize_model=True)   # step 0 + init
    step N days     model.run_model(num_steps=N, initialize_model=False)  # RESUME (see gotcha)
    finished flag   model._clock_struct.model_is_finished
    read state      model._init_cond.{depletion, taw, th, canopy_cover, biomass, dap, z_root}
    SMT-4 action    model._param_struct.IrrMngt.SMT   = np.array([s1..s4])  (irrigation_method=1)
    depth action    model._param_struct.IrrMngt.depth = <mm>                (irrigation_method=5)
    results         model.get_simulation_results() -> 'Dry yield (tonne/ha)', 'Seasonal irrigation (mm)'

GOTCHA (this bit us): run_model() defaults initialize_model=True, which resets the model to day 0
every call. In-season stepping MUST pass initialize_model=False or the season never advances.

Design consequence: the SMT-4 primary action uses native SMT (method 1) and steps in day-CHUNKS
(one chunk per decision, cadence days), mutating .SMT each chunk — ~0.16 s/season, RL-viable.
"""

from __future__ import annotations

import numpy as np
from aquacrop import AquaCropModel, Soil, Crop, InitialWaterContent, IrrigationManagement
from aquacrop.utils import prepare_weather, get_filepath

WDF = prepare_weather(get_filepath("champion_climate.txt"))


def _build(method, **kw):
    return AquaCropModel(
        "1982/05/01", "1982/12/31", WDF, Soil("SiltClayLoam"),
        Crop("Maize", planting_date="05/01"), InitialWaterContent(value=["FC"]),
        irrigation_management=IrrigationManagement(irrigation_method=method, **kw),
    )


def run_smt_chunked(smt_of_stage, cadence=7):
    """SMT-4 primary path: step in `cadence`-day chunks, mutating thresholds each chunk."""
    m = _build(1, SMT=[70] * 4)
    m.run_model(num_steps=1, initialize_model=True)  # init + day 0
    while not m._clock_struct.model_is_finished:
        m._param_struct.IrrMngt.SMT = np.asarray(smt_of_stage(m._init_cond), dtype=float)
        m.run_model(num_steps=cadence, till_termination=False, initialize_model=False)
    r = m.get_simulation_results().iloc[0]
    return round(float(r["Seasonal irrigation (mm)"]), 1), round(float(r["Dry yield (tonne/ha)"]), 2)


def run_depth_daily(depth_of_state):
    """Direct-depth knob: inject a per-day depth (method 5), stepping one day at a time."""
    m = _build(5)
    m.run_model(num_steps=1, initialize_model=True)
    while not m._clock_struct.model_is_finished:
        ic = m._init_cond
        m._param_struct.IrrMngt.depth = float(depth_of_state(ic))
        m.run_model(num_steps=1, till_termination=False, initialize_model=False)
    r = m.get_simulation_results().iloc[0]
    return round(float(r["Seasonal irrigation (mm)"]), 1), round(float(r["Dry yield (tonne/ha)"]), 2)


if __name__ == "__main__":
    dry = run_smt_chunked(lambda ic: [30] * 4)
    wet = run_smt_chunked(lambda ic: [95] * 4)
    depth = run_depth_daily(lambda ic: min(ic.depletion, 25.0) if ic.taw and ic.depletion / ic.taw > 0.3 else 0.0)
    print(f"SMT dry [30]x4 (irr_mm, yield): {dry}")
    print(f"SMT wet [95]x4 (irr_mm, yield): {wet}")
    print(f"depth-daily    (irr_mm, yield): {depth}")
    assert wet[0] > dry[0], "SMT mutation did not change irrigation"
    assert depth[0] > 0, "daily depth injection produced no irrigation"
    print("SPIKE PASS: in-season SMT mutation + daily depth injection both drive irrigation; "
          "season terminates cleanly (initialize_model=False).")
