"""Experiment 1 (demo): value of adaptivity under imposed scarcity, single field.

Compares, on HELD-OUT years, irrigation policies in the AquaCrop env:
  - rainfed             (no irrigation floor)
  - MAD                 (managed allowable depletion — irrigate when depletion > MAD × TAW)
  - fixed-interval      (fixed depth every N days)
  - fixed SMT-4         (ONE set of 4 thresholds tuned on the *default* scenario's train years,
                         then frozen and reused in every scenario — the constant calibrated rule)
  - optimized SMT-4     (per-scenario DE retune — Kelly-style fair bar; secondary)
  - PPO                 (forecast-adaptive RL, shared SMT-4 action space)

Headline gap: PPO − fixedSMT (same opponent across the grid). Per-scenario optimized SMT is kept
so we can still report the Kelly-style adaptivity gap. See EXPERIMENTS.md § Experiment 1.

The scenario grid covers:
  - include_rain          (True / False — rainfed water source)
  - max_irr_season        (seasonal irrigation cap — severe → generous)
  - irr_cost              (water price sensitivity)

Usage:
    python scripts/experiment.py --scenario default --ppo-steps 40000 --out results/grid/
    python scripts/experiment.py --scenario zero_rain --ppo-steps 60000 --out results/grid/
    python scripts/experiment.py --grid                                 # run all named scenarios
    python scripts/experiment.py --backfill-fixed-smt --out results/grid/  # add fixed_smt to existing runs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from aquacrop_rl import AquaCropEnv, EnvConfig
from aquacrop_rl.scenario import WeatherYearSampler

# ---------------------------------------------------------------------------
# Scenario grid
# ---------------------------------------------------------------------------
# Each entry is {kwarg: value} passed to EnvConfig.evolve().
# The grid maps the crossover: where does RL first beat the tuned heuristic,
# and is the gap economically material against a price-sensitivity band?

SCENARIOS = {
    # Kimberly's real climate (median 93 mm season rain vs 869 mm ETo) already supplies the scarcity
    # the retired `zero_rain` regime used to fabricate — while keeping rain variable, so the forecast
    # observation still carries signal. See aquacrop_rl/configs.py for why zero_rain was dropped.
    "default": {},                                  # real Kimberly weather, ~uncapped
    "capped": {"max_irr_season": 200.0},            # water-right style cap (well-watered needs ~380mm)
    "zero_rain": {"include_rain": False},          # irrigation is the only water source
    "severe_cap": {"max_irr_season": 100.0},       # extreme scarcity
    "moderate_cap": {"max_irr_season": 300.0},     # moderate scarcity
    "cheap_water": {"irr_cost": 0.5},              # half-price water
    "dear_water": {"irr_cost": 2.0},               # double-price water
    "capped_dear": {"max_irr_season": 200.0, "irr_cost": 2.0},   # combined
}


def make_scenario_grid():
    """Generate every combination over the core axes.
    
    Returns list of (label, kwargs) for the full factorial grid.
    Use this to map the crossover systematically, then run each with --scenario <label>
    or with ``--grid`` (runs all named SCENARIOS in sequence).
    """
    include_rain_opts = [True, False]
    max_irr_opts = [100.0, 200.0, 300.0, 400.0, 10_000.0]
    irr_cost_opts = [0.5, 1.0, 2.0]
    grid = []
    for rain in include_rain_opts:
        for cap in max_irr_opts:
            for price in irr_cost_opts:
                label = f"{'rain' if rain else 'norain'}_cap{cap:.0f}_cost{price:.1f}"
                kw = {"include_rain": rain, "max_irr_season": cap, "irr_cost": price}
                grid.append((label, kw))
    return grid


def smt_to_action(smt):
    """Map SMT thresholds (%TAW, 0-100) to the env's [-1,1] action."""
    return np.asarray(smt, dtype=np.float32) / 50.0 - 1.0


def make_mad_policy(mad_fraction: float = 0.5):
    """Managed Allowed Depletion: a single SMT threshold applied to all growth stages.
    
    MAD = 0.5 means irrigate when depletion exceeds 50 % of TAW (the conventional
    definition). Returns a policy_fn(obs) -> action.
    """
    smt = float(np.clip(mad_fraction * 100.0, 0.0, 100.0))
    a = smt_to_action([smt] * 4)
    return lambda obs: a


def make_fixed_interval_policy(depth_mm: float = 20.0, interval_days: int = 7,
                               max_irr_event: float = 25.0, cadence_days: int = 7):
    """Fixed-interval baseline: irrigate with a fixed depth every `interval` days.
    
    At each decision step, checks whether the current step (inferred from the
    observation's season_progress) falls on an interval boundary. If yes, applies
    *depth_mm*; if not, applies 0.
    
    Uses the DepthImplementer to generate a valid action for the depth action set.
    For the primary SMT-4 action set, this returns an SMT action of [0,0,0,0] on
    off days and [100,100,100,100] (always-irrigate) on on days, which approximates
    a fixed depth via the native SMT mechanism.
    """
    def policy_fn(obs):
        step = int(obs[0] * 183.0)  # season_progress * season_len
        if step % interval_days < cadence_days:
            return smt_to_action([100.0] * 4)  # irrigate at full depth
        return smt_to_action([0.0] * 4)         # no irrigation
    return policy_fn


def eval_over_years(config, years, policy_fn, seed=0) -> pd.DataFrame:
    """Run policy_fn(obs)->action once per year; return per-year terminal metrics."""
    rows = []
    for y in years:
        env = AquaCropEnv(config, sampler=WeatherYearSampler(config, years=[y]))
        obs, info = env.reset(seed=seed)
        terminated = False
        while not terminated:
            obs, _, terminated, _, info = env.step(policy_fn(obs))
        rows.append({"year": y, **{k: info[k] for k in ("yield", "season_mm", "profit", "wue")}})
    return pd.DataFrame(rows)


def optimize_smt(config, train_years, maxiter=10, popsize=6, seed=0):
    """Differential-evolution tune of 4 constant SMT thresholds to maximize mean train profit."""
    # Use ALL train years. The old `[:10]` chronological subsample was a speed hack from the 26-year
    # Champion series; on Kimberly's 15 stratified train years it would take 2 dry/5 normal/3 wet
    # instead of the balanced 5/5/5 — under-sampling the dry years where irrigation matters most and
    # silently undoing the stratified split (see scripts/make_split.py).
    subset = list(train_years)

    def neg_mean_profit(smt):
        a = smt_to_action(smt)
        df = eval_over_years(config, subset, lambda obs: a)
        return -float(df["profit"].mean())

    res = differential_evolution(
        neg_mean_profit, bounds=[(0.0, 100.0)] * 4, maxiter=maxiter, popsize=popsize,
        seed=seed, tol=1e-2, mutation=(0.5, 1.0), recombination=0.7, polish=False, workers=1,
    )
    return res.x, -res.fun


def resolve_fixed_smt(outdir: Path, de_maxiter: int, explicit: str | None = None):
    """Return the frozen SMT-4 thresholds used as the constant calibrated rule.

    Resolution order:
      1. --fixed-smt "a,b,c,d" or path to a results JSON with optimized_smt_thresholds
      2. outdir/default.json optimized_smt_thresholds (already tuned on default)
      3. freshly DE-tune on EnvConfig() default train years
    """
    if explicit:
        p = Path(explicit)
        if p.exists():
            js = json.loads(p.read_text())
            smt = np.asarray(js["optimized_smt_thresholds"], dtype=float)
            print(f"  fixed SMT loaded from {p}: {np.round(smt, 1)}")
            return smt
        smt = np.asarray([float(x) for x in explicit.split(",")], dtype=float)
        if smt.shape != (4,):
            raise SystemExit("--fixed-smt must be 4 comma-separated %TAW values or a results JSON path")
        print(f"  fixed SMT from CLI: {np.round(smt, 1)}")
        return smt

    default_json = outdir / "default.json"
    if default_json.exists():
        js = json.loads(default_json.read_text())
        smt = np.asarray(js["optimized_smt_thresholds"], dtype=float)
        print(f"  fixed SMT from {default_json}: {np.round(smt, 1)}")
        return smt

    print("  fixed SMT: tuning on default scenario train years (no default.json yet)...")
    cfg = EnvConfig()
    smt, train_profit = optimize_smt(cfg, cfg.train_years, maxiter=de_maxiter)
    print(f"  fixed SMT={np.round(smt, 1)} (default train profit {train_profit:.0f})")
    return smt


def train_ppo(config, steps, seed=0, save_path=None):
    from stable_baselines3 import PPO
    env = AquaCropEnv(config, sampler=WeatherYearSampler(config, eval_mode=False))
    model = PPO("MlpPolicy", env, seed=seed, verbose=0, n_steps=512, batch_size=128,
                gae_lambda=0.95, gamma=0.99, ent_coef=0.0)
    model.learn(total_timesteps=steps)
    if save_path is not None:
        # persist so scripts/plot_soil_water.py --policy ppo can render the learned schedule
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        model.save(save_path)
    return model


def summarize(name, df):
    return {
        "policy": name, "n_years": len(df),
        "profit_mean": round(float(df["profit"].mean()), 1),
        "profit_std": round(float(df["profit"].std()), 1),
        "season_mm_mean": round(float(df["season_mm"].mean()), 1),
        "yield_mean": round(float(df["yield"].mean()), 2),
    }


def _run_one_scenario(scenario, config, args, outdir, fixed_smt):
    """Run rainfed + MAD + fixed-interval + fixed SMT + opt SMT + PPO; write results."""
    eval_years = list(config.eval_years)
    tag = "_dense" if args.dense_reward else ""
    print(f"\n=== scenario={scenario}{tag}  train={len(config.train_years)}y  "
          f"eval={len(eval_years)}y  reward={'dense' if args.dense_reward else 'sparse'} ===")

    # 1) rainfed floor
    rainfed_a = smt_to_action([0, 0, 0, 0])
    rainfed = eval_over_years(config, eval_years, lambda obs: rainfed_a)
    print("  rainfed done:", summarize("rainfed", rainfed))

    # 2) MAD baseline (MAD = 0.5, conventional)
    mad_fn = make_mad_policy(0.5)
    mad = eval_over_years(config, eval_years, mad_fn)
    print("  MAD done:", summarize("mad", mad))

    # 3) fixed-interval baseline (20 mm every 7 days)
    fi_fn = make_fixed_interval_policy(depth_mm=20.0, interval_days=7,
                                       cadence_days=config.cadence_days)
    fi = eval_over_years(config, eval_years, fi_fn)
    print("  fixed-interval done:", summarize("fixed_interval", fi))

    # 4) fixed SMT-4 — same thresholds in every scenario (tuned once on default)
    fix_a = smt_to_action(fixed_smt)
    fixed = eval_over_years(config, eval_years, lambda obs: fix_a)
    print(f"  fixed SMT={np.round(fixed_smt,1)}:", summarize("fixed_smt", fixed))

    # 5) per-scenario optimized SMT-4 (Kelly-style secondary bar)
    best_smt, train_profit = optimize_smt(config, config.train_years, maxiter=args.de_maxiter)
    opt_a = smt_to_action(best_smt)
    optsmt = eval_over_years(config, eval_years, lambda obs: opt_a)
    print(f"  optimized SMT={np.round(best_smt,1)} (train profit {train_profit:.0f}):",
          summarize("optimized_smt", optsmt))

    # 6) PPO (forecast-adaptive) — persist the model so its schedule can be plotted later
    model = train_ppo(config, args.ppo_steps, save_path=str(outdir / "models" / f"{scenario}{tag}_ppo"))
    ppo = eval_over_years(config, eval_years, lambda obs: model.predict(obs, deterministic=True)[0])
    print("  PPO done:", summarize("ppo", ppo))

    # report
    all_policies = [("rainfed", rainfed), ("mad", mad), ("fixed_interval", fi),
                    ("fixed_smt", fixed), ("optimized_smt", optsmt), ("ppo", ppo)]
    summary = [summarize(n, d) for n, d in all_policies]
    by_name = {s["policy"]: s for s in summary}
    gap_fixed = by_name["ppo"]["profit_mean"] - by_name["fixed_smt"]["profit_mean"]
    gap_opt = by_name["ppo"]["profit_mean"] - by_name["optimized_smt"]["profit_mean"]
    result = {
        "scenario": scenario, "reward": "dense" if args.dense_reward else "sparse",
        "site": "kimberly" if config.weather_path else "champion",
        "soil": config.soil_type, "crop_price": config.crop_price,
        "irr_cost": config.irr_cost, "max_irr_season": config.max_irr_season,
        "include_rain": config.include_rain,
        "fixed_smt_thresholds": [round(float(x), 1) for x in fixed_smt],
        "optimized_smt_thresholds": [round(float(x), 1) for x in best_smt],
        "summary": summary,
        "ppo_minus_fixedsmt_profit": round(gap_fixed, 1),
        "ppo_minus_optsmt_profit": round(gap_opt, 1),
    }
    (outdir / f"{scenario}{tag}.json").write_text(json.dumps(result, indent=2))
    for name, d in all_policies:
        d.to_csv(outdir / f"{scenario}_{name}{tag}.csv", index=False)

    print(f"  PPO - fixedSMT profit gap:      {gap_fixed:+.1f} $/ha  (headline)")
    print(f"  PPO - optimizedSMT profit gap:  {gap_opt:+.1f} $/ha  (Kelly-style)")
    print(f"  written to {outdir}/{scenario}{tag}.json")
    return result


def backfill_fixed_smt(outdir: Path, fixed_smt, dense: bool = False):
    """Add fixed_smt eval to existing scenario JSONs without re-training PPO."""
    tag = "_dense" if dense else ""
    names = [s for s in SCENARIOS if (outdir / f"{s}{tag}.json").exists()]
    if not names:
        raise SystemExit(f"no scenario JSON files found in {outdir}/")

    rows = []
    for sc in names:
        path = outdir / f"{sc}{tag}.json"
        js = json.loads(path.read_text())
        config = EnvConfig().evolve(dense_water_cost=dense, **SCENARIOS[sc])
        fix_a = smt_to_action(fixed_smt)
        fixed = eval_over_years(config, list(config.eval_years), lambda obs: fix_a)
        fixed.to_csv(outdir / f"{sc}_fixed_smt{tag}.csv", index=False)
        sm = summarize("fixed_smt", fixed)

        # splice fixed_smt into summary (before optimized_smt if present, else before ppo)
        summary = [s for s in js["summary"] if s["policy"] != "fixed_smt"]
        insert_at = next((i for i, s in enumerate(summary) if s["policy"] == "optimized_smt"),
                         next((i for i, s in enumerate(summary) if s["policy"] == "ppo"), len(summary)))
        summary.insert(insert_at, sm)
        by_name = {s["policy"]: s for s in summary}
        js["summary"] = summary
        js["fixed_smt_thresholds"] = [round(float(x), 1) for x in fixed_smt]
        if "ppo" in by_name:
            js["ppo_minus_fixedsmt_profit"] = round(
                by_name["ppo"]["profit_mean"] - by_name["fixed_smt"]["profit_mean"], 1)
        path.write_text(json.dumps(js, indent=2))
        print(f"  {sc}: fixed SMT profit ${sm['profit_mean']:.0f}  "
              f"gap PPO-fixed={js.get('ppo_minus_fixedsmt_profit', float('nan')):+.1f}")
        rows.append({
            "scenario": sc,
            "fixed_smt": sm["profit_mean"],
            "opt_smt": by_name.get("optimized_smt", {}).get("profit_mean"),
            "ppo": by_name.get("ppo", {}).get("profit_mean"),
            "gap_fixed": js.get("ppo_minus_fixedsmt_profit"),
            "gap_opt": js.get("ppo_minus_optsmt_profit"),
        })

    grid_out = outdir / "scenario_grid_summary.csv"
    if rows:
        pd.DataFrame(rows).to_csv(grid_out, index=False)
        print(f"\nwrote {grid_out}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="default",
                    help="scenario name from SCENARIOS dict (or use --grid for all)")
    ap.add_argument("--grid", action="store_true",
                    help="run ALL named SCENARIOS in sequence")
    ap.add_argument("--ppo-steps", type=int, default=40000)
    ap.add_argument("--de-maxiter", type=int, default=10)
    ap.add_argument("--dense-reward", action="store_true",
                    help="train PPO on the per-step (dense) water cost; same objective, denser credit."
                         " Writes {scenario}_dense.* so the sparse baseline is preserved.")
    ap.add_argument("--fixed-smt", default=None,
                    help="frozen SMT-4: 'a,b,c,d' %%TAW or path to a results JSON. "
                         "Default: load <out>/default.json, else DE-tune on default.")
    ap.add_argument("--backfill-fixed-smt", action="store_true",
                    help="evaluate frozen SMT on existing scenario results (no PPO retrain)")
    ap.add_argument("--out", default="results/grid")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    fixed_smt = resolve_fixed_smt(outdir, args.de_maxiter, explicit=args.fixed_smt)

    if args.backfill_fixed_smt:
        backfill_fixed_smt(outdir, fixed_smt, dense=args.dense_reward)
        return

    scenarios = list(SCENARIOS) if args.grid else [args.scenario]
    if args.grid:
        print(f"Running ALL {len(scenarios)} named scenarios in sequence")
        print(f"Frozen SMT-4 (constant rule): {np.round(fixed_smt, 1)}")

    results = {}
    for sc in scenarios:
        config = EnvConfig().evolve(dense_water_cost=args.dense_reward, **SCENARIOS[sc])
        res = _run_one_scenario(sc, config, args, outdir, fixed_smt)
        results[sc] = res

    # summary table across scenarios
    if len(results) > 1:
        rows = []
        for sc, r in results.items():
            by_name = {s["policy"]: s for s in r["summary"]}
            rows.append({
                "scenario": sc,
                "rainfed": by_name["rainfed"]["profit_mean"],
                "mad": by_name["mad"]["profit_mean"],
                "fixed_int": by_name["fixed_interval"]["profit_mean"],
                "fixed_smt": by_name["fixed_smt"]["profit_mean"],
                "opt_smt": by_name["optimized_smt"]["profit_mean"],
                "ppo": by_name["ppo"]["profit_mean"],
                "gap_fixed": r["ppo_minus_fixedsmt_profit"],
                "gap_opt": r["ppo_minus_optsmt_profit"],
            })
        grid_out = outdir / "scenario_grid_summary.csv"
        pd.DataFrame(rows).to_csv(grid_out, index=False)
        print(f"\n=== SCENARIO GRID SUMMARY ===")
        print(pd.DataFrame(rows).round(1).to_string(index=False))
        print(f"\nwrote {grid_out}")


if __name__ == "__main__":
    main()
