# Deliverable 1 — AquaCrop + RL for irrigation scheduling optimization

**Status:** running on Kimberly, Idaho (real AgriMet weather, Portneuf silt loam). All five
baselines implemented (rainfed, MAD, fixed-interval, optimized SMT-4, PPO). Scenario grid,
forecast-noise ablation, and price-sensitivity band analysis scripts written. Results are
computational — they land as jobs complete.

This is Track 1 / Experiment 1 of the project (`RL_ENVIRONMENT_PLAN.md`, `EXPERIMENTS.md`): *when
does a forecast-adaptive RL policy beat a well-optimized fixed heuristic for irrigation, on a single
field, under imposed water scarcity?*

## What was built

A working Gymnasium environment that wraps FAO **AquaCrop-OSPy** — one growing season = one episode
— plus the machinery to answer the adaptivity question fairly:

| Component | File | Role |
|---|---|---|
| `AquaCropEnv` | `aquacrop_rl/env.py` | `gymnasium.Env`; drives one AquaCrop season in decision-cadence chunks |
| `SMT4Implementer` / `DepthImplementer` | `aquacrop_rl/implementers.py` | action → irrigation setting (soil-moisture thresholds, or direct depth) |
| `DefaultObserver` | `aquacrop_rl/observers.py` | live model state + **noisy near-term forecast** → 14-dim obs |
| `ProfitRewarder` / `WaterProductivityRewarder` | `aquacrop_rl/rewarders.py` | season-end profit / crop-per-drop |
| `SeasonalCapConstrainer` | `aquacrop_rl/constrainers.py` | seasonal irrigation cap as an explicit constraint |
| `WeatherYearSampler` | `aquacrop_rl/scenario.py` | per-`reset()` weather-year draw with a held-out train/eval split |
| `EnvConfig` | `aquacrop_rl/configs.py` | scenario as data (crop/soil/cadence/cap/prices/rain) |
| bring-up spike | `scripts/spike_stepping.py` | pins the AquaCrop stepping API (go/no-go) |
| experiment | `scripts/experiment.py` | rainfed vs MAD vs fixed-interval vs optimized-SMT vs PPO |
| seed sweep | `scripts/seed_sweep.py` | multi-seed PPO distribution (seed-to-seed variance) |
| noise ablation | `scripts/ablate_forecast_noise.py` | forecast_noise ∈ {0.0, 0.2, 0.5} → ceiling |
| price sensitivity | `scripts/price_sensitivity.py` | gap across 5×5 crop_price × irr_cost grid |
| sim-to-real gate | `scripts/validate_sim.py` | validates AquaCrop against measured yields (awaits dataset) |
| real-data adapter | `aquacrop_rl/realdata.py` | loads field dataset for validate_sim pipeline |

## The one hard technical finding (bring-up spike)

The single load-bearing unknown was whether the *current* AquaCrop-OSPy (3.1.0) API can be driven
in-season with an agent-controllable irrigation policy. It can — with one non-obvious gotcha:

- `run_model()` **defaults `initialize_model=True`**, which resets the model to day 0 on *every*
  call. In-season stepping **must** pass `initialize_model=False`, or the season never advances
  (an infinite loop). This cost real debugging time and is now pinned in the spike docstring.
- The **primary SMT-4 action** uses AquaCrop's *native* soil-moisture-threshold irrigation
  (`irrigation_method=1`): we mutate `model._param_struct.IrrMngt.SMT` at each decision and step a
  whole cadence-chunk per call. Result: **~0.16 s per season**, ~116 ms per RL episode → thousands of
  episodes in minutes. No subprocess, no monkey-patching (contrast the `rufas-gym` machinery).
- The **direct-depth knob** uses `irrigation_method=5` with a per-day `IrrMngt.depth`.

State is read from `model._init_cond` (`depletion`, `taw`, `canopy_cover`, `biomass`, `dap`,
`z_root`, `growth_stage`); cumulative irrigation from `model._outputs.water_flux` (`IrrDay`).

## Experiment design

- **Field:** Kimberly, Idaho maize on Portneuf silt loam, plant 05/01 (real AgriMet weather 2003–2025,
  23 seasons). Weather year sampled per episode; **stratified train 15 y / eval 8 y held out**
  (balanced across rainfall terciles), so the policy must generalize, not memorize a season.
- **Five policies, three sharing the SMT-4 action space:**
  1. **rainfed** — no irrigation (floor);
  2. **MAD (managed allowable depletion)** — irrigate when depletion exceeds MAD × TAW (MAD=0.5 is
     the conventional default);
  3. **fixed-interval** — apply 20 mm every 7 days regardless of state;
  4. **optimized SMT-4** — 4 constant thresholds tuned on *train* years by differential evolution
     (the fair bar — a *tuned* heuristic, not a naive rule);
  5. **PPO** — same SMT-4 action, but conditions on live state + a **noisy 7-day forecast**. The only
     difference from the optimized-SMT baseline is *adaptivity*, so the profit gap isolates the value
     of adaptivity.
- **Scenarios (the grid — this *is* the experiment):**
  - Rainfall regime: `include_rain` ∈ {True, False}
  - Seasonal irrigation cap `max_irr_season`: {100, 200, 300, 400, uncapped} mm
  - Water price `irr_cost`: {0.5, 1.0, 2.0} $/ha-mm
  - Named convenience points: `default`, `capped`, `zero_rain`, `severe_cap`,
    `moderate_cap`, `cheap_water`, `dear_water`, `capped_dear`
- **Metric:** season-end **profit** = `crop_price·yield − irr_cost·mm − fixed_cost`
  (258.6 $/t DM, 1 $/ha-mm, 1728 $/ha), reported as mean over the 8 held-out years, plus the
  **PPO − optimizedSMT gap** against a **price-sensitivity band** (5×5 crop_price × irr_cost grid).
- **CIs:** multi-seed PPO sweep (seeds 0–4) to distinguish seed luck from true effects.

## Results

Results are currently landing as jobs complete. The table below will be filled from
`results/grid/*.json` and `results/seeds/*.csv` as runs finish.

**Scenario `default` (real rain, uncapped):**

| policy | profit $/ha | ± std | season mm | yield t/ha |
|---|---|---|---|---|
| rainfed | 866.3 | ... | 0.0 | ... |
| MAD (0.5) | ⏳ | ... | ... | ... |
| fixed-interval | ⏳ | ... | ... | ... |
| optimized SMT-4 | 1589.5 | ... | ... | ... |
| PPO (sparse) | 1537.5 | ... | ... | ... |
| PPO (dense) | 1500.9 | ... | ... | ... |

*PPO − optimizedSMT gap: −52.0 $/ha (sparse), −88.6 $/ha (dense).*

## How to run

```bash
# Full experiment (all baselines, one scenario)
uv run python scripts/experiment.py --scenario default --ppo-steps 40000

# Full grid sweep
uv run python scripts/experiment.py --grid --ppo-steps 40000

# Multi-seed PPO sweep
uv run python scripts/seed_sweep.py --scenario default --reward sparse --seeds 0-4

# Forecast-noise ablation
uv run python scripts/ablate_forecast_noise.py --scenario default

# Price-sensitivity band
uv run python scripts/price_sensitivity.py --scenario default

# Sim-to-real validation (requires real dataset)
uv run python scripts/validate_sim.py --dataset /path/to/dataset
# With a dummy dataset for testing:
uv run python scripts/validate_sim.py --dummy
```

## Honest limitations

- **Kimberly is more water-limited than Champion** (median 93 mm rain vs 869 mm ETo), so the
  default scenario should show a non-trivial gap rather than the near-tie at Champion. This is the
  right direction — the site change was deliberate — but early results show PPO still trails the
  tuned heuristic.
- **Demo budgets.** PPO 40k steps and DE maxiter 10 are enough to show the methodology and
  direction, not to make a publication claim. The noise ablation, price sensitivity band, and
  seed CIs are the next step.
- **Sim-to-real validation gate is open.** AquaCrop yield predictions at Kimberly are unverified.
  The `validate_sim.py` script and `realdata.py` adapter are ready but need real field data.
- **Profit uses placeholder fixed_cost.** Any absolute profit number is provisional until the
  U. of Idaho Magic Valley enterprise budget is ingested. Policy *rankings* are far less
  sensitive to fixed costs because they cancel in the PPO − SMT gap, but the gap itself depends on
  crop_price and irr_cost, which is why the price-sensitivity band is essential.
