"""Train & persist a PPO model per scenario, for plotting the learned irrigation schedule.

The scenario grid (scripts/experiment.py) evaluates PPO but historically did not persist the
trained model, so scripts/plot_soil_water.py had no way to render the RL schedule. This standalone
retrains PPO with the SAME hyperparameters and seed as the grid and saves each model to
results/grid/models/{scenario}_ppo.zip.

NOTE: retrained models are seed-matched to the grid but not guaranteed bit-identical (SB3 / BLAS
nondeterminism), so a plotted RL schedule is representative of, not a replay of, the grid's PPO run.
Grid runs from now on persist their own models directly (see experiment.py train_ppo save_path).

Usage:
    uv run python scripts/train_ppo_models.py                       # all named scenarios
    uv run python scripts/train_ppo_models.py --scenario severe_cap # one scenario
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # allow `import experiment`

from experiment import SCENARIOS, train_ppo  # noqa: E402

from aquacrop_rl import EnvConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", default=None,
                    help="single scenario name from SCENARIOS (default: all)")
    ap.add_argument("--ppo-steps", type=int, default=40000, help="match the grid (40k)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/grid/models")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    names = [args.scenario] if args.scenario else list(SCENARIOS)
    unknown = [n for n in names if n not in SCENARIOS]
    if unknown:
        raise SystemExit(f"unknown scenario(s): {unknown}. Choose from {list(SCENARIOS)}")

    print(f"training PPO ({args.ppo_steps} steps, seed {args.seed}) for: {', '.join(names)}")
    for sc in names:
        config = EnvConfig().evolve(**SCENARIOS[sc])
        path = outdir / f"{sc}_ppo"
        print(f"\n=== {sc} -> {path}.zip ===")
        train_ppo(config, args.ppo_steps, seed=args.seed, save_path=str(path))
        print(f"  saved {path}.zip")

    print(f"\ndone: {len(names)} model(s) in {outdir}/")


if __name__ == "__main__":
    main()
