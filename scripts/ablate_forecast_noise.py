"""Forecast-noise ablation — perfect-forecast bounds the ceiling.

EXPERIMENTS.md calls for this analysis: "Ablate forecast noise (perfect-forecast bounds the ceiling)."

PPO's observation includes a noisy 7-day weather forecast (config.forecast_noise). The noise is
multiplicative Gaussian with stdev = forecast_noise (default 0.2). By sweeping forecast_noise ∈
{0.0, 0.2, 0.5} we can separate how much of the PPO-vs-optimized-SMT gap comes from:

  - forecast *quality*      (how noise degrades the signal)
  - forecast *presence*     (the agent gets to see a forecast at all — vs SMT which sees nothing)

At forecast_noise=0.0, the agent sees a perfect forecast — the ceiling for forecast-adaptive
policies. The gap at 0.0 vs 0.2 shows value lost to noise. The gap at 0.0 vs SMT is the total
value-of-forecast (adaptivity + information).

Usage:
    uv run python scripts/ablate_forecast_noise.py --scenario default --ppo-steps 40000
    uv run python scripts/ablate_forecast_noise.py --scenario capped --ppo-steps 60000
    uv run python scripts/ablate_forecast_noise.py --grid  # run all named scenarios
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aquacrop_rl import AquaCropEnv, EnvConfig
from aquacrop_rl.scenario import WeatherYearSampler
from experiment import SCENARIOS, eval_over_years, smt_to_action, optimize_smt, train_ppo, summarize


NOISE_LEVELS = (0.0, 0.2, 0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", default="default", help="scenario name")
    ap.add_argument("--grid", action="store_true", help="run all named SCENARIOS")
    ap.add_argument("--ppo-steps", type=int, default=40000)
    ap.add_argument("--de-maxiter", type=int, default=10)
    ap.add_argument("--out", default="results/grid")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    scenarios = list(SCENARIOS) if args.grid else [args.scenario]

    for sc in scenarios:
        print(f"\n{'='*60}")
        print(f"  scenario: {sc}")
        print(f"{'='*60}")

        config = EnvConfig().evolve(**SCENARIOS[sc])
        eval_years = list(config.eval_years)

        # SMT baseline (noise-free — SMT doesn't use forecasts)
        best_smt, train_profit = optimize_smt(config, config.train_years, maxiter=args.de_maxiter)
        opt_a = smt_to_action(best_smt)
        optsmt = eval_over_years(config, eval_years, lambda obs: opt_a)
        smt_profit = float(optsmt["profit"].mean())
        print(f"  optimized SMT={np.round(best_smt,1)}  profit=${smt_profit:.0f}")

        rows = []
        for noise in NOISE_LEVELS:
            noisy_config = config.evolve(forecast_noise=noise)
            model = train_ppo(noisy_config, args.ppo_steps)
            ppo = eval_over_years(noisy_config, eval_years,
                                  lambda obs: model.predict(obs, deterministic=True)[0])
            p = float(ppo["profit"].mean())
            gap = p - smt_profit
            rows.append({
                "scenario": sc,
                "forecast_noise": noise,
                "ppo_profit": round(p, 1),
                "ppo_season_mm": round(float(ppo["season_mm"].mean()), 1),
                "smt_profit": round(smt_profit, 1),
                "gap": round(gap, 1),
            })
            print(f"  forecast_noise={noise}:  PPO ${p:.0f}  gap {gap:+.1f}")

        df = pd.DataFrame(rows)
        tag = f"{sc}_noise_ablation"
        df.to_csv(outdir / f"{tag}.csv", index=False)

        print(f"\n  --- {tag} ---")
        print(df.round(1).to_string(index=False))
        print(f"  written to {outdir}/{tag}.csv")


if __name__ == "__main__":
    main()
