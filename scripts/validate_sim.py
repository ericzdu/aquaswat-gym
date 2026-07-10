"""Phase-1 sim-to-real validation (Leg 1). See RL_ENVIRONMENT_PLAN.md § Positioning.

For each real season in the user's dataset: build AquaCrop from the real inputs (observed weather,
soil, applied irrigation, planting), run to termination, and compare simulated yield to the MEASURED
yield. Report standard AquaCrop validation metrics (RMSE, NRMSE, d-index / Willmott, R²). Optionally
calibrate crop parameters to improve the fit (documented parameters only — never model equations).

This is the gate: if AquaCrop doesn't reproduce the site's measured yields, the RL "value" claim in
Leg 2 rests on nothing. Not implemented — schema depends on the user's dataset (see realdata.py).
"""

if __name__ == "__main__":
    raise SystemExit("validation not implemented — awaiting dataset (see realdata.py / RL_ENVIRONMENT_PLAN.md)")
