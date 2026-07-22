"""Price-sensitivity band — report results against a crop/water price band, not point estimates.

EXPERIMENTS.md: the primary metric (RL − optimizedSMT profit gap) must be reported "against a
crop/water price-sensitivity band" — i.e., how much does the gap change if prices are off by 2×?

For a trained policy (PPO model or SMT thresholds), re-evaluate across a grid of:
  - crop_price  ($/t dry matter)
  - irr_cost    ($/ha-mm)

And report the range/min/max of the profit gap. If the gap sign is unstable across the band, the
conclusion is price-sensitive and must be caveated.

Usage:
    # Evaluate the current experiment's trained PPO + SMT across the price grid:
    uv run python scripts/price_sensitivity.py --scenario default --ppo-steps 40000

    # Only re-evaluate from existing results (skip re-training, use saved SMT thresholds):
    uv run python scripts/price_sensitivity.py --scenario default --from-results results/grid/default.json

    # Run for all named scenarios and collate:
    uv run python scripts/price_sensitivity.py --grid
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
from experiment import SCENARIOS, eval_over_years, smt_to_action, optimize_smt, train_ppo


# Price grid: ±2× around the NASS baseline, plus intermediates
CROP_PRICE_GRID = [129.3, 180.0, 258.6, 360.0, 517.2]   # $/t dry matter  [0.5×, 0.7×, 1×, 1.4×, 2×]
IRR_COST_GRID = [0.5, 0.75, 1.0, 1.5, 2.0]               # $/ha-mm


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", default="default", help="scenario name")
    ap.add_argument("--grid", action="store_true", help="run all named SCENARIOS")
    ap.add_argument("--ppo-steps", type=int, default=40000)
    ap.add_argument("--de-maxiter", type=int, default=10)
    ap.add_argument("--from-results", default=None,
                    help="load SMT thresholds from an existing results JSON (skip DE re-tune)")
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

        base_config = EnvConfig().evolve(**SCENARIOS[sc])
        eval_years = list(base_config.eval_years)

        # --- get SMT baseline ---
        if args.from_results:
            src = json.loads(Path(args.from_results).read_text())
            best_smt = src["optimized_smt_thresholds"]
            print(f"  loaded SMT thresholds from {args.from_results}: {best_smt}")
        else:
            best_smt, _ = optimize_smt(base_config, base_config.train_years,
                                       maxiter=args.de_maxiter)
            print(f"  tuned SMT={np.round(best_smt,1)}")

        opt_a = smt_to_action(best_smt)

        # --- train PPO once on the base config ---
        print(f"  training PPO ({args.ppo_steps} steps)...")
        model = train_ppo(base_config, args.ppo_steps)

        rows = []
        for cp in CROP_PRICE_GRID:
            for ic in IRR_COST_GRID:
                price_config = base_config.evolve(crop_price=cp, irr_cost=ic)

                smt_df = eval_over_years(price_config, eval_years, lambda obs: opt_a)
                ppo_df = eval_over_years(price_config, eval_years,
                                         lambda obs: model.predict(obs, deterministic=True)[0])

                smt_p = float(smt_df["profit"].mean())
                ppo_p = float(ppo_df["profit"].mean())
                gap = ppo_p - smt_p

                rows.append({
                    "scenario": sc,
                    "crop_price": cp,
                    "irr_cost": ic,
                    "smt_profit": round(smt_p, 1),
                    "ppo_profit": round(ppo_p, 1),
                    "gap": round(gap, 1),
                    "gap_pct": round(100.0 * gap / abs(smt_p), 2) if abs(smt_p) > 1e-6 else None,
                })

        df = pd.DataFrame(rows)
        tag = f"{sc}_price_sensitivity"
        df.to_csv(outdir / f"{tag}.csv", index=False)

        # summary statistics
        gaps = df["gap"].to_numpy()
        smt_profits = df["smt_profit"].to_numpy()
        ppo_profits = df["ppo_profit"].to_numpy()

        print(f"\n  --- {tag} ---")
        print(f"  price grid: {len(CROP_PRICE_GRID)} crop_prices × {len(IRR_COST_GRID)} irr_costs "
              f"= {len(rows)} points")
        print(f"  SMT profit range:   ${smt_profits.min():.0f} to ${smt_profits.max():.0f}")
        print(f"  PPO profit range:   ${ppo_profits.min():.0f} to ${ppo_profits.max():.0f}")
        print(f"  Gap range:          ${gaps.min():+.1f} to ${gaps.max():+.1f}")
        print(f"  Gap mean ± std:     ${gaps.mean():+.1f} ± ${gaps.std():.1f}")
        print(f"  # positive gaps:    {int((gaps > 0).sum())}/{len(gaps)}")

        n_positive = int((gaps > 0).sum())
        if n_positive == 0:
            print("  → PPO never beats SMT across the full price band")
        elif n_positive == len(gaps):
            print("  → PPO beats SMT at EVERY price point in the band")
        else:
            print(f"  → PPO beats SMT at {n_positive}/{len(gaps)} price points "
                  f"(sign is price-sensitive)")

        print(f"  written to {outdir}/{tag}.csv")


if __name__ == "__main__":
    main()
