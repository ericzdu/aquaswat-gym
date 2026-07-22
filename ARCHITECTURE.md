# Architecture — A Ground-Up Walkthrough

For someone new to the project. The formal spec is `RL_ENVIRONMENT_PLAN.md`; the paper's experiment arc
is `EXPERIMENTS.md`. This file explains *what we're building and why*.

## What we're building, in one breath

The contribution is **RL in the loop of a coupled field–watershed model**: an agent that learns to
irrigate a field whose water supply and downstream consequences are owned by a **watershed simulation**,
so scarcity is *physical and endogenous* rather than a number we impose. That is **Track 2 — co-simulate
**AquaCrop-OSPy** (the field crop-water model) with **SWAT+** (the watershed model)** and it is the whole
point of the project. The open question it answers is **when adaptive irrigation actually pays** over a
well-optimized heuristic, asked under scarcity the agent itself helps create.

This is a **methodological redo of `../agweathernet`** (an earlier AquaCrop irrigation-RL effort that was
inconclusive because it only tested one cheap-water, uncapped regime, where RL can only tie a tuned rule).
The niche is genuinely open: Kelly et al. 2024 did single-field RL; He et al. 2025 did
SWAT-MODFLOW-AquaCrop as a *scenario* study with **no RL and no released code**. Putting RL inside a
coupled field–watershed loop is what nobody has shipped.

**Track 1 exists to serve Track 2.** It is a single-field env under *imposed* scarcity (a seasonal cap,
after Kelly et al. 2024) — cheap, self-contained, and used to (a) establish a **baseline** answer to the
adaptivity question, (b) **de-risk every piece of RL machinery** Track 2 reuses, and (c) **guarantee a
shippable result** while the hard coupling is de-risked. It is the floor, not the ceiling.

## What exists before we start

**AquaCrop-OSPy** is a Python implementation of the FAO **AquaCrop** crop-water model. You give it a
crop, a soil, a weather series for one growing season, an initial soil-water content, and an irrigation
plan. It simulates the field **day by day**: water enters (rain, irrigation), water leaves (evaporation,
transpiration, deep percolation, runoff), the canopy grows, biomass accumulates, and at harvest you get
a **yield**. It is the FAO-validated standard for crop water productivity — that validation is the whole
reason we build on it. Crucially, it **steps natively**: `run_model(num_steps=1, till_termination=False)`
advances one day, so one model instance *is* one episode with no patching.

**SWAT+** is the watershed model, and in Track 2 it is a first-class citizen, not a backdrop. It routes
water and nutrients across subbasins/HRUs, channels, groundwater, and reservoirs — everything *around*
the field that AquaCrop, being field-scale, knows nothing about. It supplies the **depletable water the
agent draws on** and carries the **downstream loads** the agent's drainage and withdrawals create. It
also steps natively (via `pySWATPlus`), which is what makes the co-simulation seam viable.

## What's *easy* here, and what isn't

The difficulty is concentrated in exactly one place, and naming it is half the architecture.

**Easy: stepping either model.** The sibling `rufas-gym` needed a whole apparatus (threaded pause hook,
live-object mutation, replay oracle, subprocess-per-episode) just to advance RuFaS one period. Both of
our models advance one day on a public API call, in-process, with nothing monkey-patched. A whole season
simulates in milliseconds. This is why Track 1 is cheap and why the *stepping* half of Track 2 is not the
worry.

**Hard: coupling AquaCrop to SWAT (all of Track 2's risk lives here).** The difficulty moves from
*stepping* to **coupling and calibration** — a from-scratch coupling, a re-calibrated basin, two datasets
(field yield *and* basin streamflow), and basin-minutes per episode. The load-bearing decision below is
the entire ballgame.

## Track 2 — co-simulation with SWAT+ (the main track)

The field env becomes **one agricultural HRU inside a watershed**. AquaCrop drives that field; SWAT+ owns
routing, groundwater, reservoirs, and the shared water supply. Now scarcity is **endogenous**: the
agent's own withdrawals and upstream users deplete a variable, shared resource, and over-irrigation
carries real downstream cost (return flow, streamflow depletion, nutrient loading). Compared to Track 1's
imposed cap, nothing about scarcity is a free parameter — it emerges from physics the agent is
accountable to.

**The load-bearing decision is the state-ownership contract.** Both models simulate HRU soil water, ET,
percolation, and runoff, so the coupling is *not* "AquaCrop yield → SWAT." It is assigning a **single
authority for each daily state variable** so nothing is double-counted: AquaCrop owns the ag-HRU vertical
water balance + crop + ET; SWAT owns routing/groundwater/supply and consumes AquaCrop's
percolation/runoff/abstraction as fluxes. Running both models fully and keeping both would just re-create
the double-count — hence a single owner per quantity.

**Ownership is earned from data, not assumed.** A pre-coupling step scores AquaCrop and SWAT *standalone*
against real measurements, per quantity, and assigns each overlapping variable to the more accurate
model. That same comparison doubles as the project's **external-validation leg**. Only then is the
coupling stood up, and its go/no-go is a **mass-balance spike before any RL** (water in = water out +
Δstorage across the seam, no unexplained leak).

**The staged de-risking** (full mechanics and honest costs in `RL_ENVIRONMENT_PLAN.md`):

- **Phase A** — ship Track 1 (the baseline; see below).
- **Phase B−** — standalone model comparison vs. real data → earns the ownership assignment + validation.
- **Phase B** — coupling correctness spike, **no RL**, gated on mass balance.
- **Phase C** — RL on the coupled system: agent irrigates the ag-HRU under real, depletable supply;
  compare to optimized-SMT and to the Track-1 policy — does endogenous accountability change the answer?
- **Phase D** — escalation branches where extra novelty lives: multi-HRU **multi-agent shared-water**
  competition, and **MODFLOW groundwater** coupling. Explicit branches, not baseline scope.

New code lives in `cosim/` (`coupling.py` — the ownership contract in code, `swat_driver.py`,
`coupled_env.py`, `basin/`).

## Track 1 — the single-field baseline (de-risks Track 2)

Track 1 answers the adaptivity question under an *imposed* seasonal cap, and in doing so builds and tests
the RL machinery Track 2 inherits wholesale. New code lives in package **`aquacrop_rl/`** (largely
reusing `../agweathernet`'s AquaCrop env and weather generator). The centerpiece is
**`AquaCropEnv(gymnasium.Env)`** with `reset()` and `step(action)`. Inside, four swappable helpers (same
roles as `rufas-gym`, so the codebases read alike — and the same helpers Track 2's coupled env reuses):

| Helper | Job | Plain English |
|---|---|---|
| **implementer** | action → model input | Turn the agent's numbers (a depth, or 4 soil-moisture thresholds) into what AquaCrop consumes each day. |
| **observer** | model state → observation | Read the live model state into the vector the agent sees (root-zone depletion, canopy cover, biomass, days-after-planting, water used, weather window). |
| **rewarder** | model output → score | Season-end profit, water productivity, or a water-capped variant. Swappable across objectives. |
| **constrainer** | model output → limits | Optional. Seasonal irrigation cap as an explicit constraint value, instead of a reward penalty. |

The agent decides on a cadence (default **every 7 days**). Two action styles, a config knob: **SMT-4**
(four soil-moisture thresholds, one per growth stage — the primary, shared with the optimized baseline so
the only variable is adaptivity) and **direct depth** (continuous/discrete/binary — the knob). One
episode = one season on 1 ha; **weather is sampled per `reset()`** from a multi-year (partly synthetic)
series, with a held-out train/eval split, so the policy must generalize rather than memorize a season.
Because this is exactly `../agweathernet`'s production path, Track 1 needs no AquaCrop bring-up spike —
its job is to ship a baseline and hand a proven env, weather generator, and component split up to Track 2.

## The one-sentence version

We put **RL in the loop of an AquaCrop⇄SWAT+ co-simulation** (Track 2, the contribution) to ask **when
adaptive irrigation actually pays** under *endogenous* scarcity — the agent draws on a depletable,
watershed-owned water supply and is accountable for downstream cost — with the coupling governed by a
data-earned **state-ownership contract** and gated by a mass-balance check before any RL; a cheap
single-field env under *imposed* scarcity (Track 1, after Kelly et al. 2024) establishes the baseline,
de-risks the shared RL machinery, and guarantees a result while Track 2 is built.
