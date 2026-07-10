# Plan: Irrigation RL on AquaCrop-OSPy → AquaCrop⇄SWAT+ co-simulation

## Context & purpose

**AquaCrop-OSPy** is the Python port of FAO's validated AquaCrop crop-water model: one field, one crop,
one season, simulated **day by day**, taking daily irrigation as a normal input. We expose it as an RL
environment for irrigation scheduling.

> Companion docs: `ARCHITECTURE.md` (ground-up concepts) and `EXPERIMENTS.md` (the paper's three
> escalating experiments, which map onto the phases in this plan: Exp 1 → Phase A, Exp 2 → Phase B−,
> Exp 3 → Phases B/C).

This started as a **methodological redo of `../agweathernet`** (the user's earlier AquaCrop irrigation
RL), which was inconclusive for a diagnosable reason: it tested a **single** water regime (cheap,
uncapped water) in which RL can only tie a tuned heuristic — RL_PPO beat BestMAD by $5.8/ha (0.24%),
near-identical yield/water. The fix (after Kelly, Foster & Schultz 2024, the `aquacrop-gym` paper) is to
make the experiment a **scenario sweep that maps *when* adaptivity pays**, not a single comparison.

**Decided 2026-07-10:** extend toward **AquaCrop⇄SWAT+ co-simulation**, where water scarcity and its
downstream consequences are **endogenous** to a watershed model rather than imposed by a cap. This is
the same question — *when does adaptive irrigation pay?* — with a physically-grounded source of scarcity
and downstream accountability. It is a stronger, less-trodden contribution: Kelly did single-field
AquaCrop RL; He et al. 2025 did SWAT-MODFLOW-AquaCrop *scenario assessment* (no RL). **RL in the loop of
a coupled field–watershed model is the open niche.**

## Two tracks, one question

The plan is deliberately **two tracks so there is always a shippable result**:

- **Track 1 — single-field backbone (imposed scarcity).** The Kelly-style scenario sweep on AquaCrop
  alone. Cheap, low-risk, and **self-contained**: it answers "when does adaptivity pay?" under an
  imposed cap/price and ships as a result *even if co-simulation never converges*. It also de-risks all
  the RL machinery (env, reward, optimized baseline, held-out evaluation).
- **Track 2 — AquaCrop⇄SWAT+ co-simulation (endogenous scarcity).** The same question with scarcity and
  downstream effects supplied by a watershed model. The ambitious contribution. Built *on top of* Track 1,
  gated by an explicit coupling correctness spike.

Track 2 is **continuity, not replacement.** Track 1 is not a throwaway prototype — it is the guaranteed
outcome and the first paper result.

---

## Track 1 — single-field backbone (the Kelly methodology)

Five commitments, each fixing an agweathernet flaw (full rationale in `../agweathernet` diagnosis):

1. **The experiment is a scenario sweep over water availability**, not one setting — rainfall
   high-variability vs zero (`include_rain`), a **seasonal cap grid** (`max_irr_season`) from generous
   to severe, optionally a water-price sweep. Locate the **crossover** where RL separates from the
   optimized heuristic.
2. **Baseline = a per-scenario OPTIMIZED SMT-4 agent** (4 thresholds tuned by differential evolution /
   CMA-ES), not a naive MAD rule. RL must beat it *in the same scenario*.
3. **Shared SMT-4 action space** for RL and baseline → the only difference is the RL agent conditions on
   live state + a noisy near-term forecast; isolates the value of adaptivity.
4. **70 train / 30 unseen test** generated years; report on held-out years only (blunts the
   pseudo-replication that inflated agweathernet's t-stats).
5. **Objective = profit**, report profit + water + WUE, judge **effect size vs. economic materiality**
   with a crop/water price-sensitivity band (agweathernet's $6/ha "win" was under placeholder prices).

**Deliverable:** the crossover map — RL ties optimized SMT when unconstrained, wins under scarcity — in
the user's setting. Publishable whichever way it falls. Reuses `../agweathernet`'s AquaCrop env + weather
generator (add SMT-4 action + optimized-SMT baseline + sweep harness + held-out eval).

---

## Track 2 — What AquaCrop⇄SWAT+ co-simulation entails

### Why couple

AquaCrop is field-scale: it knows nothing about *where irrigation water comes from* (river, reservoir,
aquifer) or *where drainage/runoff goes* (return flow, downstream nitrate). SWAT+ is watershed-scale: it
routes water and nutrients across subbasins/HRUs, channels, groundwater, and reservoirs. Coupling makes
the agent's irrigation:
- **constrained by real, time-varying water availability** (streamflow / reservoir / aquifer supply that
  the agent's own past withdrawals and upstream users deplete), and
- **accountable for downstream effects** (return flow, streamflow depletion, aquifer drawdown, nutrient
  loading) that can enter the reward.

That endogenous scarcity + accountability is precisely the regime where foresight and adaptivity have
real stakes — the deepest possible fix for the conclusiveness problem.

**Precedent & code status.** He et al. 2025 (Ag. Water Mgmt.) built a **SWAT-MODFLOW-AquaCrop** coupling
(AquaCrop units aligned to SWAT HRUs, daily timestep) for water-saving *scenario* assessment — the
template we follow. **No coupling code is publicly released**, so this is a from-scratch build (a real
cost, and part of the contribution). Both component models are open and, crucially, **both are
steppable**: AquaCrop-OSPy natively (`run_model(num_steps=1, till_termination=False)`); **SWAT+ is
pausable** for co-simulation via `pySWATPlus` and the Tinamït loop-hook framework. So the co-sim seam is
mechanically viable — this is *not* the RuFaS batch-stepping nightmare.

### Architecture

- **SWAT+** owns the watershed: subbasins → HRUs, channel routing, groundwater, reservoirs, and the
  **water-supply accounting** (how much irrigation water is available to a field, from which source,
  today).
- **AquaCrop** replaces SWAT's internal crop module on the **agricultural HRU(s)**: it drives the
  high-fidelity field water balance and crop growth/yield for the land the agent manages.
- **The RL agent** schedules irrigation on the AquaCrop-driven field(s); the water it may apply is
  bounded by SWAT's available supply, and its fluxes feed back into SWAT's routing.

### The load-bearing design decision: the state-ownership contract

Coupling is **not** "AquaCrop yield → SWAT." Both models simulate HRU soil water, ET, percolation, and
runoff, so the real design is assigning a **single authority for each daily state variable** to prevent
double-counting. The contract (following He 2025):

| Daily state variable | Authority | Notes |
|---|---|---|
| Ag-HRU soil-water profile, crop growth, yield | **AquaCrop** | the reason we couple at all — field-scale fidelity |
| Ag-HRU ET / transpiration | **AquaCrop** | must be *removed* from SWAT's HRU balance, not just its crop module |
| Ag-HRU deep percolation, surface runoff, irrigation abstraction | **AquaCrop → SWAT** | AquaCrop computes; SWAT consumes as HRU fluxes to route |
| Channel routing, groundwater/aquifer, reservoirs, non-ag HRUs | **SWAT+** | everything above/around the field |
| Water availability at the field (source, quota, today) | **SWAT+ → AquaCrop** | the scarcity constraint the agent faces |
| Water-table depth / capillary rise (if used) | **SWAT+ → AquaCrop** | antecedent condition into AquaCrop |

**Disabling SWAT's crop module is necessary but not sufficient** — SWAT's runoff and ET are entangled
with its own canopy/soil routines, so the coupling must cleanly excise SWAT's ag-HRU vertical water
balance and substitute AquaCrop's. Getting this handoff right (verified by mass balance) is the whole
ballgame. **How He 2025 handled this handoff is the first thing to reproduce.**

**The ownership assignment above is *earned, not assumed*** — Phase B− (below) scores each model
standalone against real field/basin data and assigns each overlapping variable to whichever model is
more accurate. The expected result (AquaCrop wins field yield/ET/soil-water because it is FAO-validated
for exactly that; SWAT owns routing/streamflow uncontested because AquaCrop cannot produce them) is the
table above — but now evidence-backed rather than copied from He 2025.

### The co-simulation loop

Daily, strict handoff (only one model advances at a time):

1. SWAT+ advances one day (via `pySWATPlus`/Tinamït), pauses, exposes state (weather, source
   availability, water table).
2. The RL agent's current irrigation decision is applied to the AquaCrop field; AquaCrop steps that day
   (`run_model(num_steps=1)`), producing ET, deep percolation, surface runoff, abstraction, crop state.
3. AquaCrop's fluxes are written into SWAT+'s ag-HRU as inputs; SWAT+ resumes.
4. At the decision cadence (weekly), the env returns state + reward to the agent.

`reset()` re-initializes the SWAT+ basin + AquaCrop field(s) for a scenario/year with pinned stochastic
draws so episodes are well-defined.

### The RL problem on the coupled system

- **State** adds **basin context** to the single-field observation: reservoir/aquifer level, streamflow,
  remaining allocation/quota, (optionally) upstream demand — the signals that make water genuinely scarce.
- **Action**: irrigation depth / SMT thresholds as in Track 1, but **bounded by SWAT's available supply**.
- **Reward**: profit as in Track 1, optionally plus **basin externalities** — streamflow depletion,
  aquifer drawdown, downstream nutrient/water-quality load — turning it into a multi-objective problem
  the single-field env structurally cannot pose.

---

## Staged build (the de-risking path)

- **Phase A — Track-1 backbone.** Deliver the single-field crossover map. **Ship it.** Guarantees a
  result and de-risks the RL/reward/baseline machinery. (Reuses `../agweathernet`.)
- **Phase B− — standalone model comparison vs. real data (justifies ownership + validation leg).** Run
  **AquaCrop standalone** and **SWAT standalone** on the *same* field/basin and score each, per quantity,
  against real data: field yield (and soil-moisture / ET if available) for the overlapping field
  variables, and basin streamflow at the outlet for SWAT's routing. Metrics per quantity (RMSE / NRMSE /
  d-index). Two payoffs: (i) it **assigns the ownership contract empirically** — each overlapping
  variable goes to the more accurate model (expected: AquaCrop=field, SWAT=routing) instead of being
  assumed; (ii) it **is the external-validation leg** (does either model reproduce reality here?). Note:
  this is a *comparison/validation* step, **not** a substitute for coupling — running both fully and
  keeping both re-creates the double-count; it only decides *who owns what* inside the coupling.
  `scripts/compare_standalone.py`.
- **Phase B — coupling correctness spike, NO RL.** Stand up AquaCrop⇄SWAT+ on a **small, pre-calibrated
  test basin** with **one representative ag-HRU** driven by AquaCrop and SWAT+ routing, daily exchange
  via `pySWATPlus`. Reproduce a He-2025-style deterministic water-saving scenario. **Go/no-go = an
  explicit mass-balance contract:** water in = water out + Δstorage across the coupling, no
  double-counted ET/percolation/runoff, and the coupled basin re-validates against gauges. This — not
  "the coupling runs" — is the gate.
- **Phase C — RL on the coupled system.** Wrap the coupled sim as a Gym env; agent irrigates the single
  representative HRU under **surface-water allocation** (streamflow/reservoir supply — endogenous
  scarcity *without* the MODFLOW stack). Compare to optimized-SMT and to the Track-1 policy: does basin
  context change the optimal policy? Headline = value of adaptive irrigation under endogenous scarcity.
- **Phase D — escalation branches (where the real novelty *and* scope live; explicit branches, not
  baseline):** multi-HRU / **multi-agent shared-water** competition; **MODFLOW groundwater** coupling
  (conjunctive use, aquifer drawdown); basin-scenario sweeps (water rights, drought years, upstream
  demand); downstream **water-quality** objectives.

---

## Honest costs & risks

- **From-scratch coupling.** No released AquaCrop–SWAT code; we build it to the He-2025 template. The
  state-ownership handoff (above) is the hard part.
- **Calibration is of the *coupled* basin, not SWAT alone.** Swapping AquaCrop in for SWAT's crop breaks
  any standalone SWAT calibration, so re-validation against streamflow/ET/recharge gauges is **mandatory
  before any RL** — another reason Phase B precedes Phase C. Start from a **small, already-calibrated
  test basin** to bound this.
- **Cost per episode is basin-minutes**, not AquaCrop's milliseconds → the Track-1 backbone carries the
  cheap experimentation; co-sim RL is budgeted deliberately (small basin, parallel episodes, caching).
- **Data requirement is now two datasets, not one.** Phase B− and the coupled validation need
  **field-level measured yield** (ideally + soil-moisture / ET) to score the field models *and*
  **basin streamflow gauge data** to score/validate SWAT's routing. Confirm the available farm dataset
  includes *both* — the routing half of Track 2 is validated only by basin discharge, which field-yield
  data cannot supply.
- **Redundancy** (both models do field water) is resolved *only* by the ownership contract — get it
  wrong and results are physically meaningless.
- **Scope discipline:** baseline is one ag-HRU + surface-water allocation. Multi-agent and MODFLOW are
  Phase-D branches; folding them into the baseline is how Phase B never closes.

---

## Architecture (modules)

**Track 1** (`aquacrop_rl/`, largely reusing `../agweathernet`): `env.py`, `implementers.py`
(`SMT4Implementer`), `observers.py`, `rewarders.py`, `constrainers.py`, `scenario.py` (sweep sampler +
held-out split), `baselines.py` (`OptimizedSMTAgent` + MAD/rainfed/fixed).

**Track 2** (new): `cosim/` —
- `coupling.py` — the state-ownership contract in code: the daily exchange, which model owns which
  variable, the flux handoff (AquaCrop → SWAT) and constraint handoff (SWAT → AquaCrop).
- `swat_driver.py` — `pySWATPlus`/Tinamït pause-resume wrapper around SWAT+.
- `coupled_env.py` — `CoupledIrrigationEnv(gymnasium.Env)`: the co-sim loop; basin-context state;
  supply-bounded action; externality-aware reward.
- `basin/` — the small pre-calibrated test basin inputs + calibration/validation scripts.
- `scripts/compare_standalone.py` — Phase-B− standalone AquaCrop vs SWAT vs real data, per-quantity
  scoring → the empirical ownership assignment + validation leg.
- `scripts/spike_coupling.py` — Phase-B mass-balance correctness spike (no RL).

---

## Verification

**Track 1:** (1) optimized-SMT baseline beats naive MAD/rainfed/fixed; (2) held-out discipline, no
train-year leakage; (3) as scarcity tightens, RL−optimizedSMT gap grows to an *economically material*
margin (the crossover); (4) null reproduced in the easy regime; (5) effect size + price-sensitivity band;
(6) forecast value survives realistic forecast noise.

**Track 2 (gates before any coupled RL claim):**
7a. **Ownership earned by data (Phase B−):** each overlapping field variable is assigned to the model
    that scores better against real data (per-quantity RMSE/NRMSE/d-index); the assignment is recorded,
    not assumed. Requires field yield (+ soil-moisture/ET) and basin streamflow data.
7. **Mass balance closes** across the coupling (water in = out + Δstorage; no double-counted ET /
   percolation / runoff between AquaCrop and SWAT).
8. **Coupled-basin re-validation** against streamflow/ET/recharge gauges after AquaCrop is swapped in for
   SWAT's crop module.
9. **No-double-count audit:** SWAT's ag-HRU crop growth and vertical water balance are demonstrably
   disabled where AquaCrop owns them.
10. **Coupled correctness:** a co-sim episode reproduces the deterministic He-style scenario given the
    same irrigation, before RL is added.
11. **Basin context matters (or not):** the coupled-system policy is compared to the Track-1 policy —
    does endogenous scarcity change the optimum? Either answer is a result.
12. **Dynamics untouched in each component:** only public AquaCrop API and supported SWAT+ inputs are
    used; neither model's science is edited.

---

## Related avenue (parked): RuFaS⇄SWAT

Verified in `../RuFaS` source: RuFaS's field unit is *already a full SWAT HRU* (multi-layer soil, SCS
curve-number runoff, layer-to-layer storage-routing percolation, coupled per-layer water/N/P/C — the
code literally calls it an "HRU"), but it has **no watershed routing above the HRU**. So a RuFaS⇄SWAT
coupling would be a clean "RuFaS = farm-HRU → SWAT = router" pairing for a **water-quality / dairy-nutrient**
objective — a *different question* from irrigation, and gated by RuFaS's batch/non-pausable stepping
problem. Parked here as the sibling direction; not part of this irrigation plan.
