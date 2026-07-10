# Paper: Three Escalating Experiments

**Throughline thesis.** *When does adaptive (RL) irrigation actually pay over a well-optimized
heuristic — and does that answer survive when scarcity and its downstream consequences are made
physically endogenous through watershed co-simulation?*

The three experiments escalate along one axis — **how scarcity is represented** — from imposed, to
validated, to endogenous. Each is designed to be **publishable whichever way it falls** (a null is a
result), and each hands the next experiment a concrete artifact it depends on.

Mapping to the plan's two tracks and phases (`RL_ENVIRONMENT_PLAN.md`):

| # | Experiment | Scarcity | Track / Phase | Produces (feeds forward) |
|---|---|---|---|---|
| 1 | Value of adaptivity, single field | **Imposed** (cap/price) | Track 1 / Phase A | trained RL policy + optimized-baseline method + the imposed-scarcity crossover map |
| 2 | Model fidelity & ownership vs real data | — (validation) | Track 1→2 bridge / Phase B− | per-quantity accuracy → **empirical ownership contract** + validation leg |
| 3 | Value of adaptivity, coupled field–basin | **Endogenous** (AquaCrop⇄SWAT) | Track 2 / Phases B, C | the headline: does endogenous scarcity change the value *and* the policy? |

The intellectual payoff is the **cross-experiment test in Exp 3**: transplanting Exp 1's policy into
Exp 3's coupled world asks whether the cheap single-field methodology everyone uses (Kelly included) is
*sufficient* or *misleading* — a question neither experiment can pose alone.

---

## Experiment 1 — The value of adaptivity under *imposed* scarcity (single field)

**Question.** Under what water-availability conditions does a forecast-adaptive RL policy outperform a
per-scenario *optimized* fixed heuristic, on a single field?

**Setup.** AquaCrop-OSPy, one field/crop (the user's crop; maize fallback), synthetic weather with a
**70-train / 30-test** held-out split. Reuses `../agweathernet`'s env + weather generator.

**Independent variables (the sweep — this *is* the experiment).**
- Rainfall regime: high-variability vs zero-rain (`include_rain`).
- Seasonal irrigation cap `max_irr_season`: grid from generous (≈uncapped) → severe restriction.
- (optional) water price.

**Comparisons.** RL (shared **SMT-4** action, observation includes a *noisy* near-term forecast) vs.
**optimized SMT-4** (4 thresholds tuned per scenario by differential evolution) — the fair bar — plus
rainfed, MAD, and fixed-interval as reference floors.

**Metrics (on held-out years).** Net profit, seasonal irrigation (mm), water-use efficiency. **Primary:**
the RL − optimizedSMT **profit gap**, reported with a 95% CI across test years, in **both $/ha and %**,
against a crop/water **price-sensitivity band**.

**Analysis.** Locate the **crossover** in the scenario grid where the gap becomes positive and
*economically material* (larger than price uncertainty). Ablate forecast noise (perfect-forecast bounds
the ceiling).

**Outcomes & meaning (either is publishable).** Expected: gap ≈ 0 when unconstrained (reproduces the
`agweathernet` null — validating the diagnosis, not a bug), growing to a material margin under scarcity.
If RL never separates in the realistic range, that too is a clean result.

**Feeds forward.** The trained RL policy, the optimized-baseline machinery, and the *imposed-scarcity*
answer that Exp 3 will stress-test.

---

## Experiment 2 — Model fidelity & the ownership contract, vs. real data (bridge)

**Question.** How accurately do AquaCrop and SWAT *each* reproduce observed field and basin behavior,
and therefore which model should be the daily authority for each overlapping state variable in a
coupling?

**Setup.** **Standalone** AquaCrop and **standalone (calibrated)** SWAT+ on the *same* real field/basin.
Two datasets: field-level measured yield (+ soil moisture / ET if available) and basin **streamflow**
at the outlet.

**Independent variables.** model (AquaCrop vs SWAT) × quantity (yield, ET, soil moisture, deep
percolation — *field*; streamflow — *basin*, SWAT only).

**Comparisons.** Each model's prediction vs. measured; head-to-head on the **overlapping field
quantities**; SWAT alone vs. gauge for routing.

**Metrics.** RMSE, NRMSE, d-index (Willmott), R², PBIAS per quantity.

**Analysis.** Assign each overlapping variable to the more accurate model → the **ownership contract**
table, now evidence-backed.

**Outcomes & meaning.** Expected: AquaCrop wins field yield/ET/soil-water (it is FAO-validated for
exactly this); SWAT owns routing uncontested. If SWAT unexpectedly matches AquaCrop on the field, the
ownership — and the justification for coupling AquaCrop at all — changes: a genuine finding, not a
formality.

**Depends on Exp 1.** Uses the same crop/field configuration; extends validation from synthetic weather
to real data. **Feeds forward.** The empirically-justified ownership contract and the validated,
calibrated basin that Exp 3's coupling *requires* — plus the paper's external-credibility leg.

> **Guardrail.** This is comparison/validation, **not** a substitute for coupling. Running both models
> fully and keeping both re-creates the double-count; Exp 2 only decides *who owns what* inside Exp 3.

---

## Experiment 3 — The value of adaptivity under *endogenous* scarcity (coupled field–basin)

**Question.** When scarcity and downstream consequences are physically endogenous (AquaCrop⇄SWAT+ on a
real basin), does the value of adaptive irrigation — *and the optimal policy itself* — differ from what
the single-field study concluded under imposed caps?

**Setup.** Coupled AquaCrop⇄SWAT+ on the small calibrated test basin, **one representative ag-HRU**,
**surface-water allocation** (streamflow/reservoir supply — endogenous scarcity without the MODFLOW
stack). Ownership per Exp 2; **mass-balance-verified** first (the Phase-B gate: water in = out + Δstorage,
no double-counted ET/percolation/runoff). Water the agent applies is bounded by SWAT's depletable supply;
its drainage/withdrawals feed SWAT's routing.

**Independent variables.** Basin scarcity conditions: allocation/quota level, streamflow regime, upstream
demand, drought vs. wet years.

**Comparisons (the three-way test that ties the paper together).**
1. **Coupled-RL** — RL trained *in* the coupled env (state includes basin context: reservoir/aquifer
   level, streamflow, remaining quota).
2. **Optimized-SMT** — the heuristic re-optimized *in* the coupled env (the fair bar, as in Exp 1).
3. **Transplanted single-field policy** — Exp 1's policy (trained under an *imposed* cap) dropped into
   the coupled world unchanged. **This is the key comparison:** does an imposed-scarcity policy transfer,
   or does it mis-manage (over-withdraw, ignore downstream cost)?

**Metrics.** Net profit; **basin externalities** — streamflow depletion at the outlet, aquifer drawdown,
return-flow / nutrient load (if the water-quality reward term is on); water use / WUE; and **policy
divergence** (does coupled-RL's schedule differ from the single-field policy's?).

**Analysis.** (a) Does the value-of-adaptivity crossover **shift** under endogenous vs. imposed scarcity?
(b) How much worse is the transplanted single-field policy than the coupled-RL policy — i.e., **what does
ignoring the basin cost you?**

**Outcomes & meaning (both strong).**
- *Endogenous scarcity raises the value of adaptivity and the single-field policy transfers poorly* →
  **imposed-cap studies understate RL's value; the coupled model is necessary.** The headline positive.
- *No meaningful difference* → **single-field studies suffice for the scheduling-value question;
  coupling is not required** — a valuable, publishable negative that saves the field effort.

**Depends on both.** Needs Exp 1's trained policy + baseline method, and Exp 2's validated models +
ownership contract + calibrated basin.

---

## Why this arc is defensible

- **Escalation on one clean axis** (imposed → validated → endogenous scarcity) keeps the paper's story
  linear and each step motivated by the last.
- **A guaranteed result at Exp 1** (ships regardless of whether co-sim converges) protects the paper.
- **Honest framing throughout:** optimized baselines, held-out data, effect sizes vs. economic
  materiality, and every experiment publishable as a null. The goal is the crossover map and the
  transfer test — *not* engineering a win.
- **The Exp-3 transplant test** is the novel intellectual contribution: it directly measures whether the
  entire cheap single-field methodology (the norm in this literature) is sufficient or misleading.
