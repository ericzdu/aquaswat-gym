"""Phase-0 bring-up spike (go/no-go). See RL_ENVIRONMENT_PLAN.md § Bring-up spike.

Prove, on the CURRENT aquacrop API, that we can drive one maize season day-by-day and inject a daily
irrigation depth — the single load-bearing unknown. NOT filled in yet; this is the intended shape:

    from aquacrop import AquaCropModel, Soil, Crop, InitialWaterContent, IrrigationManagement
    from aquacrop.utils import prepare_weather, get_filepath

    wdf = prepare_weather(get_filepath("champion_climate.txt"))
    model = AquaCropModel("1982/05/01", "1982/12/31", wdf,
                          Soil("SiltClayLoam"), Crop("Maize", planting_date="05/01"),
                          InitialWaterContent(value=["FC"]),
                          irrigation_management=IrrigationManagement(irrigation_method=5))
    model.run_model(initialize_model=True)                  # step 0 / init
    while not model._clock_struct.model_is_finished:
        # TODO pin the current-API per-day depth field (old API: model.ParamStruct.IrrMngt.depth)
        # set_daily_depth(model, depth)
        model.run_model(num_steps=1, till_termination=False)
        # read model._init_cond: Depletion, TAW, CC, B, DAP
    results = model.get_simulation_results()                # Yield, Seasonal irrigation

Assert: (a) injected depth changes seasonal mm & yield, (b) season terminates cleanly,
(c) results are readable. Passing this is the go signal for Phase 1.
"""

if __name__ == "__main__":
    raise SystemExit("spike not implemented — see docstring / RL_ENVIRONMENT_PLAN.md")
