# aquacrop-os-gym

A reinforcement-learning environment and paper studying **when adaptive irrigation actually pays** on the
validated **AquaCrop-OSPy** crop-water model — escalating from a single field under *imposed* scarcity to
**AquaCrop⇄SWAT+ watershed co-simulation** under *endogenous* scarcity. A methodological redo of
`../agweathernet`; sibling to `../rufas-gym` (RL on the RuFaS dairy simulator), with which it shares a
component decomposition (observer / implementer / rewarder / constrainer).

See `ARCHITECTURE.md` (concepts), `RL_ENVIRONMENT_PLAN.md` (spec), and `EXPERIMENTS.md` (the paper's
three-experiment arc). This repo is at the **structure / planning** stage — no logic is written yet.

## The one fact that shapes everything

**AquaCrop-OSPy steps natively.** `AquaCropModel.run_model(num_steps=1, till_termination=False)`
advances the simulation one day and returns; `model._clock_struct.model_is_finished` says when the
season is over; per-day irrigation is a *supported input* (`IrrigationManagement(irrigation_method=5)`
+ a per-day depth). So the entire RuFaS stepping saga — threaded pause hooks, live-object mutation,
per-lever equivalence spikes, O(T²) replay oracle, subprocess-per-episode — **does not apply here.**
One `AquaCropModel` instance *is* one episode, stepped in-process, using only the model's public API.
Dynamics-preservation is therefore free: we never monkey-patch or edit AquaCrop.

## What this is — two tracks, one question

The question throughout is **when does adaptive irrigation actually pay** (vs. a well-optimized
heuristic). The project is a **methodological redo of `../agweathernet`** (the user's earlier AquaCrop
irrigation RL, which was *inconclusive* because it tested one cheap-water, uncapped regime where RL can
only tie a tuned rule). Two tracks, structured so there is always a shippable result:

- **Track 1 — single-field backbone (imposed scarcity).** A scenario sweep after **Kelly, Foster &
  Schultz (2024)** (the `aquacrop-gym` paper): rainfall on/off × seasonal cap × price, a per-scenario
  **optimized SMT-4 baseline**, a **shared SMT-4 action** so the only variable is adaptivity, and
  held-out weather years. Maps the **crossover** where RL separates from the heuristic — publishable
  whichever way it falls. Reuses `../agweathernet`'s AquaCrop env + weather generator. **Ships even if
  Track 2 never converges.**
- **Track 2 — AquaCrop⇄SWAT+ co-simulation (endogenous scarcity).** *Decided 2026-07-10.* The same
  question with water scarcity and downstream consequences supplied by a **watershed model** instead of
  an imposed cap. AquaCrop drives the field crop-water balance on an agricultural HRU; SWAT+ owns
  routing, groundwater, and water supply; the agent irrigates under real, depletable availability and is
  accountable for return flow / streamflow depletion / nutrient loading. RL *in the loop of* a coupled
  field–watershed model is the open niche (Kelly = single-field RL; He et al. 2025 = SWAT-MODFLOW-AquaCrop
  *scenario* study, no RL, **no released code**). Both models step natively (AquaCrop; SWAT+ via
  `pySWATPlus`), so the co-sim seam is viable — this is *not* the RuFaS batch-stepping problem.

The load-bearing Track-2 design decision is the **state-ownership contract** (a single authority per
daily state variable, so ET/percolation/runoff aren't double-counted). Ownership is **earned, not
assumed**: a pre-coupling step (**Phase B−**) scores AquaCrop and SWAT *standalone* against real data
per quantity and assigns each overlapping variable to the more accurate model (which doubles as the
external-validation leg) — running both fully and keeping both would just re-create the double-count.
The coupling's go/no-go is then a **mass-balance spike before any RL**. Full spec — the staged de-risking
(Phase A ship Track 1 → **B− model-comparison/validation** → B coupling spike → C coupled RL → D
multi-agent/MODFLOW branches), and honest costs (coupled-basin recalibration mandatory; **two datasets
needed — field yield *and* basin streamflow**; basin-minutes per episode) — is in `RL_ENVIRONMENT_PLAN.md`.

## Prior art

- **`aquacrop-gym`** (Kelly et al., *Assessing the value of deep RL for irrigation scheduling*, Ag.
  Water Mgmt. 2024) — the reference environment. Reference clone read at `/tmp/aquacrop-gym-ref`;
  single `CropEnv` class, Nebraska maize, SMT-4 default action, weekly decisions, sparse profit
  reward. Uses the **old** aquacrop API (`IrrMngtClass`, `model.step()`, `InitCond`).
- **MDPI *Mathematics* 2025**, *Optimizing Water Use in Maize Irrigation with RL* — PPO on
  AquaCrop-OSPy, reports ~29% water reduction vs. fixed-threshold.
- **He et al. 2025** (Ag. Water Mgmt.), *coupled SWAT-MODFLOW-AquaCrop* — the field↔watershed coupling
  template Track 2 follows (AquaCrop units aligned to SWAT HRUs, daily timestep). Scenario assessment,
  **no RL, no released code** — the RL-in-the-loop version is our open niche.

## What we build differently from the reference

1. **Current aquacrop API** (`IrrigationManagement`, `run_model`, `get_simulation_results`), not the
   pre-refactor `IrrMngtClass`/`model.step()`.
2. **Gymnasium** 5-tuple (`terminated`/`truncated`), not legacy `gym`.
3. **Swappable components** — the reference hardcodes obs/action/reward in one class; we split them
   into pluggable strategy objects so objective and action space are config, not forks.

## Stack

Python via **uv** (`pyproject.toml`).
- **Track 1:** `aquacrop`, `gymnasium`, `stable-baselines3`, `numpy`, `pandas`, `scipy` (differential-
  evolution optimization of the SMT baseline; `cma`/`optuna` optional).
- **Track 2 (adds):** `pySWATPlus` + a **SWAT+** executable/build (watershed model); coupling glue.

Sources: [aquacrop-gym](https://github.com/aquacropos/aquacrop-gym) ·
[AquaCrop-OSPy docs](https://aquacropos.github.io/aquacrop/) ·
[MDPI 2025](https://www.mdpi.com/2227-7390/13/4/595) ·
[pySWATPlus](https://swat-model.github.io/pySWATPlus/) ·
[SWAT+](https://github.com/swat-model/swatplus)
