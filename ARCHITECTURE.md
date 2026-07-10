# Architecture — A Ground-Up Walkthrough

For someone new to the project. The formal spec is `RL_ENVIRONMENT_PLAN.md`; the paper's experiment arc
is `EXPERIMENTS.md`. This file explains *what we're building and why*.

## What we're building, in one breath

An agent that learns to **irrigate well**, and a study of **when that adaptivity actually pays** over a
well-optimized heuristic. It is a **methodological redo of `../agweathernet`** (an earlier AquaCrop
irrigation-RL effort that was inconclusive because it only tested one cheap-water, uncapped regime, where
RL can only tie a tuned rule). The project runs on **two tracks**, escalating in how water scarcity is
represented:

- **Track 1 — single field, *imposed* scarcity.** A scenario sweep on AquaCrop-OSPy alone (after Kelly
  et al. 2024). Cheap, low-risk, and self-contained — it ships a result on its own and de-risks all the
  RL machinery.
- **Track 2 — field + watershed, *endogenous* scarcity.** Co-simulate AquaCrop with the **SWAT+**
  watershed model so scarcity and downstream consequences are physically real, not imposed. The
  ambitious, novel — and genuinely hard — contribution.

The three experiments (`EXPERIMENTS.md`) walk this ladder: value of adaptivity under imposed scarcity →
validate the models against real data → value of adaptivity under endogenous scarcity.

## What exists before we start

**AquaCrop-OSPy** is a Python implementation of the FAO **AquaCrop** crop-water model. You give it a
crop, a soil, a weather series for one growing season, an initial soil-water content, and an irrigation
plan. It simulates the field **day by day**: water enters (rain, irrigation), water leaves (evaporation,
transpiration, deep percolation, runoff), the canopy grows, biomass accumulates, and at harvest you get
a **yield**. It is the FAO-validated standard for crop water productivity — that validation is the whole
reason we build on it.

**SWAT+** (Track 2) is the watershed model: it routes water and nutrients across subbasins/HRUs,
channels, groundwater, and reservoirs — everything *around* the field that AquaCrop, being field-scale,
knows nothing about.

## What's *easy* here, and what isn't

It's worth being precise, because the sibling `rufas-gym` was hard for a specific reason and this project
is not uniformly easier.

**Easy: stepping AquaCrop.** `rufas-gym` needed a whole apparatus (threaded pause hook, live-object
mutation, replay oracle, subprocess-per-episode) just to make RuFaS advance one period. AquaCrop gives us
that for free:

| RuFaS needed… | AquaCrop provides natively |
|---|---|
| Pause/resume machinery | `run_model(num_steps=1, till_termination=False)` — step one day |
| Live-object action injection | `IrrigationManagement(irrigation_method=5)` + per-day depth — a supported input |
| Replay oracle to prove dynamics unchanged | Unnecessary — we call only the public API; nothing is patched |
| Subprocess-per-episode (in-process leak) | Not required for correctness; used only for throughput |
| "seconds per sim-year" cost worry | A whole season simulates in ~milliseconds |

This is why **Track 1 is cheap** and `../agweathernet` already runs it in production — so Track 1 needs
no AquaCrop bring-up spike.

**Hard: coupling AquaCrop to SWAT (Track 2).** The difficulty moves from *stepping* to *coupling and
calibration* — a from-scratch coupling, a re-calibrated basin, and basin-minutes per episode. So Track 2
is the ambitious part; Track 1 exists partly to guarantee a result while Track 2 is de-risked.

## Track 1 — the single-field env

New code lives in package **`aquacrop_rl/`** (largely reusing `../agweathernet`'s AquaCrop env and
weather generator). The centerpiece is **`AquaCropEnv(gymnasium.Env)`** with `reset()` and
`step(action)`. Inside, four swappable helpers (same roles as `rufas-gym`, so the two read alike):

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

## Track 2 — co-simulation with SWAT+

The field env becomes one agricultural HRU inside a watershed. AquaCrop drives that field; SWAT+ owns
routing, groundwater, reservoirs, and — crucially — the **water supply** the agent draws on and the
**downstream loads** its drainage/withdrawals create. Now scarcity is endogenous: the agent's own
withdrawals and upstream users deplete a shared, variable resource, and over-irrigation has downstream
cost.

**The load-bearing decision is the state-ownership contract.** Both models simulate HRU soil water, ET,
percolation, and runoff, so the coupling is *not* "AquaCrop yield → SWAT." It is assigning a **single
authority for each daily state variable** so nothing is double-counted: AquaCrop owns the ag-HRU vertical
water balance + crop + ET; SWAT owns routing/groundwater/supply and consumes AquaCrop's
percolation/runoff/abstraction as fluxes. Ownership is **earned from data** (a standalone
AquaCrop-vs-SWAT-vs-real-data comparison — the bridge experiment), and the coupling's go/no-go is a
**mass-balance spike before any RL**. New code lives in `cosim/` (`coupling.py`, `swat_driver.py`,
`coupled_env.py`, `basin/`). Full mechanics, costs, and the staged de-risking are in
`RL_ENVIRONMENT_PLAN.md`.

## The one-sentence version

We wrap the natively-steppable, FAO-validated AquaCrop-OSPy model in a standard Gymnasium environment to
ask **when adaptive irrigation actually pays** — first under *imposed* scarcity on a single field
(Track 1, cheap and self-contained, after Kelly et al. 2024), then under *endogenous* scarcity by
**co-simulating AquaCrop with the SWAT+ watershed model** (Track 2, the hard and novel part), with the
coupling governed by a data-earned **state-ownership contract** and gated by a mass-balance check before
any RL.
