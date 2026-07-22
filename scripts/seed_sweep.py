"""Multi-seed PPO sweep — turn single-seed anecdotes into a distribution.

Each `experiment.py` PPO number is ONE training seed. In deep RL, seed-to-seed variance routinely
dwarfs the effects we're reasoning about (Henderson et al. 2018), so a single seed cannot tell us
whether a reward change (sparse -> dense) or seed luck produced an observed shift. This script trains
PPO across N seeds for each reward mode, evaluates each on the held-out years, and reports the
*distribution* of seasonal irrigation and the PPO-minus-SMT profit gap.

It also records a learning curve (eval at checkpoints) so we can distinguish "converged to a
water-averse optimum" from "still descending past the optimum" — a claim the single 40k-step run
cannot support on its own.

The tuned SMT-4 baseline is reward-independent and deterministic (DE seed=0), so it is loaded once
from results/grid/{scenario}.json rather than re-tuned per seed.

Usage:
    uv run python scripts/seed_sweep.py --scenario default --reward sparse --seeds 0-4 --ppo-steps 40000
    uv run python scripts/seed_sweep.py --scenario default --reward dense  --seeds 0-4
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
from experiment import SCENARIOS, eval_over_years  # reuse scenario grid + eval loop


def parse_seeds(spec: str) -> list[int]:
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(s) for s in spec.split(",")]


def train_ppo_checkpointed(config, total_steps, seed, checkpoints, eval_years):
    """Train PPO for `seed`, evaluating on eval_years at each cumulative-step checkpoint.

    Returns (final_model, curve_rows) where curve_rows has one row per checkpoint with mean
    season_mm / yield / profit — the learning curve that tells convergence from drift.
    """
    from stable_baselines3 import PPO
    env = AquaCropEnv(config, sampler=WeatherYearSampler(config, eval_mode=False))
    model = PPO("MlpPolicy", env, seed=seed, verbose=0, n_steps=512, batch_size=128,
                gae_lambda=0.95, gamma=0.99, ent_coef=0.0)
    curve = []
    done = 0
    for ck in checkpoints:
        model.learn(total_timesteps=ck - done, reset_num_timesteps=False)
        done = ck
        df = eval_over_years(config, eval_years, lambda obs: model.predict(obs, deterministic=True)[0])
        curve.append({"seed": seed, "steps": ck, "season_mm": df.season_mm.mean(),
                      "yield": df["yield"].mean(), "profit": df.profit.mean()})
        print(f"    seed {seed} @ {ck:6d} steps: {df.season_mm.mean():6.1f} mm  "
              f"yield {df['yield'].mean():.2f}  profit ${df.profit.mean():.0f}")
    return model, curve


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", default="default", choices=list(SCENARIOS))
    ap.add_argument("--reward", default="sparse", choices=["sparse", "dense"])
    ap.add_argument("--seeds", default="0-4", help="e.g. 0-4 or 0,1,2,3,4")
    ap.add_argument("--ppo-steps", type=int, default=40000)
    ap.add_argument("--results", default="results/grid",
                    help="dir with {scenario}.json for the SMT baseline")
    ap.add_argument("--out", default="results/seeds")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    seeds = parse_seeds(args.seeds)
    config = EnvConfig().evolve(dense_water_cost=(args.reward == "dense"), **SCENARIOS[args.scenario])
    eval_years = list(config.eval_years)
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)

    # reward-independent, deterministic baseline — load, don't re-tune
    base_path = Path(args.results) / f"{args.scenario}.json"
    base = json.loads(base_path.read_text())
    smt_profit = next(s["profit_mean"] for s in base["summary"] if s["policy"] == "optimized_smt")
    smt_mm = next(s["season_mm_mean"] for s in base["summary"] if s["policy"] == "optimized_smt")
    print(f"{args.scenario} / reward={args.reward} / seeds={seeds} / {args.ppo_steps} steps")
    print(f"baseline tuned SMT-4: {smt_mm:.0f} mm, ${smt_profit:.0f} (from {base_path})")

    checkpoints = [int(args.ppo_steps * f) for f in (0.25, 0.5, 0.75, 1.0)]
    all_curves, finals = [], []
    for seed in seeds:
        print(f"  seed {seed}:")
        _, curve = train_ppo_checkpointed(config, args.ppo_steps, seed, checkpoints, eval_years)
        all_curves.extend(curve)
        f = curve[-1]
        finals.append({"seed": seed, "season_mm": f["season_mm"], "yield": f["yield"],
                       "profit": f["profit"], "gap": f["profit"] - smt_profit})

    curve_df = pd.DataFrame(all_curves)
    final_df = pd.DataFrame(finals)
    tag = f"{args.scenario}_{args.reward}"
    curve_df.to_csv(outdir / f"{tag}_curve.csv", index=False)
    final_df.to_csv(outdir / f"{tag}_final.csv", index=False)

    print(f"\n=== {tag}: final-step distribution over {len(seeds)} seeds ===")
    print(final_df.round(1).to_string(index=False))
    mm, gap = final_df.season_mm, final_df.gap
    print(f"\nseason_mm : mean {mm.mean():.1f}  std {mm.std():.1f}  range [{mm.min():.0f}, {mm.max():.0f}]"
          f"   (SMT optimum {smt_mm:.0f})")
    print(f"gap vs SMT: mean {gap.mean():+.1f}  std {gap.std():.1f}  range [{gap.min():+.0f}, {gap.max():+.0f}]")
    print(f"seeds beating SMT (gap>0): {int((gap > 0).sum())}/{len(seeds)}")
    print(f"\nwrote {outdir}/{tag}_final.csv and _curve.csv")


if __name__ == "__main__":
    main()
