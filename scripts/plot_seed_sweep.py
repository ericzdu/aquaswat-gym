"""Plot the multi-seed PPO sweep (scripts/seed_sweep.py) — turn seeds into a distribution.

Reads results/seeds/{scenario}_{reward}_final.csv (one row per seed: season_mm, yield, profit, gap)
and _curve.csv (learning curve: seed, steps, ...) and renders:

  1. seed_gap_distribution.png — the headline: per-scenario distribution of the PPO-minus-SMT profit
     gap across seeds (box + individual seed dots), with the y=0 SMT baseline. Answers "does RL beat
     the tuned baseline, and how seed-dependent is the answer?"
  2. seed_learning_curves.png  — profit vs training steps, one line per seed, one panel per scenario,
     with the SMT-4 baseline as a dashed line. Distinguishes "converged" from "still drifting".
  3. seed_water_distribution.png — per-scenario distribution of seasonal irrigation across seeds vs the
     deterministic SMT optimum, showing whether RL reliably finds a similar water budget.

Usage:
    uv run python scripts/plot_seed_sweep.py --reward dense
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCENARIO_ORDER = [
    "default", "capped", "zero_rain", "severe_cap",
    "moderate_cap", "cheap_water", "dear_water", "capped_dear",
]
SCENARIO_LABEL = {
    "default": "default\n(~uncapped)", "capped": "capped\n200mm", "zero_rain": "zero_rain",
    "severe_cap": "severe_cap\n100mm", "moderate_cap": "moderate_cap\n300mm",
    "cheap_water": "cheap_water\n$0.5", "dear_water": "dear_water\n$2.0",
    "capped_dear": "capped_dear\n200mm+$2",
}


def discover(seeds_dir: Path, reward: str) -> list[str]:
    present = {p.name[: -len(f"_{reward}_final.csv")]
               for p in seeds_dir.glob(f"*_{reward}_final.csv")}
    ordered = [s for s in SCENARIO_ORDER if s in present]
    ordered += sorted(present - set(ordered))
    return ordered


def smt_baseline(scenario: str) -> tuple[float, float]:
    """(profit, season_mm) for the deterministic optimized SMT-4 from results/grid/{scenario}.json."""
    js = json.loads(Path(f"results/grid/{scenario}.json").read_text())
    row = next(s for s in js["summary"] if s["policy"] == "optimized_smt")
    return float(row["profit_mean"]), float(row["season_mm_mean"])


def plot_gap_distribution(seeds_dir, scenarios, reward, out: Path):
    fig, ax = plt.subplots(figsize=(max(9, 1.6 * len(scenarios)), 6))
    data, labels, means = [], [], []
    for sc in scenarios:
        df = pd.read_csv(seeds_dir / f"{sc}_{reward}_final.csv")
        data.append(df["gap"].to_numpy())
        labels.append(SCENARIO_LABEL.get(sc, sc))
        means.append(df["gap"].mean())
    x = np.arange(1, len(scenarios) + 1)
    ax.boxplot(data, positions=x, widths=0.5, showmeans=False,
               medianprops={"color": "#1e88e5", "lw": 2})
    for xi, arr in zip(x, data):
        jitter = (np.random.default_rng(0).random(len(arr)) - 0.5) * 0.18
        colors = ["#43a047" if g >= 0 else "#e53935" for g in arr]
        ax.scatter(xi + jitter, arr, c=colors, s=42, zorder=3, edgecolors="white", linewidths=0.6)
    ax.axhline(0, color="#333", lw=1.2, label="optimized SMT-4 (baseline)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("PPO − optimized-SMT profit ($/ha)", fontsize=11)
    ax.set_title(f"Value of adaptivity across seeds — {reward} reward\n"
                 "(box = seed distribution; green dot = seed beats SMT, red = loses)", fontsize=12)
    ax.grid(True, axis="y", color="#e0e0e0", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_learning_curves(seeds_dir, scenarios, reward, out: Path):
    n = len(scenarios)
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.8 * nrow), squeeze=False)
    for i, sc in enumerate(scenarios):
        ax = axes[i // ncol][i % ncol]
        curve = pd.read_csv(seeds_dir / f"{sc}_{reward}_curve.csv")
        for seed, g in curve.groupby("seed"):
            ax.plot(g["steps"], g["profit"], marker="o", ms=3, lw=1.2, label=f"seed {seed}")
        smt_p, _ = smt_baseline(sc)
        ax.axhline(smt_p, color="#333", ls="--", lw=1.4, label="SMT-4")
        ax.set_title(SCENARIO_LABEL.get(sc, sc).replace("\n", " "), fontsize=10)
        ax.set_xlabel("training steps", fontsize=9)
        ax.set_ylabel("held-out profit ($/ha)", fontsize=9)
        ax.grid(True, color="#eee", lw=0.5)
        if i == 0:
            ax.legend(fontsize=7, frameon=False, ncol=2)
    for j in range(n, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle(f"PPO learning curves by seed — {reward} reward (dashed = SMT-4 baseline)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_water_distribution(seeds_dir, scenarios, reward, out: Path):
    fig, ax = plt.subplots(figsize=(max(9, 1.6 * len(scenarios)), 6))
    x = np.arange(1, len(scenarios) + 1)
    for xi, sc in zip(x, scenarios):
        df = pd.read_csv(seeds_dir / f"{sc}_{reward}_final.csv")
        jitter = (np.random.default_rng(1).random(len(df)) - 0.5) * 0.18
        ax.scatter(xi + jitter, df["season_mm"], c="#43a047", s=42, zorder=3,
                   edgecolors="white", linewidths=0.6, label="PPO seeds" if xi == 1 else None)
        _, smt_mm = smt_baseline(sc)
        ax.plot([xi - 0.28, xi + 0.28], [smt_mm, smt_mm], color="#1e88e5", lw=2.4,
                label="optimized SMT-4" if xi == 1 else None)
    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIO_LABEL.get(s, s) for s in scenarios], fontsize=8)
    ax.set_ylabel("Seasonal irrigation (mm)", fontsize=11)
    ax.set_title(f"Water use across seeds — {reward} reward (blue bar = SMT-4 optimum)", fontsize=12)
    ax.grid(True, axis="y", color="#e0e0e0", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, frameon=False)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds-dir", default="results/seeds")
    ap.add_argument("--reward", default="dense", choices=["sparse", "dense"])
    ap.add_argument("--out", default=None, help="plot dir (default: <seeds-dir>/plots)")
    args = ap.parse_args()

    seeds_dir = Path(args.seeds_dir)
    out_dir = Path(args.out) if args.out else seeds_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = discover(seeds_dir, args.reward)
    if not scenarios:
        raise SystemExit(f"no *_{args.reward}_final.csv in {seeds_dir}/ — run seed_sweep.py first")
    print(f"scenarios ({args.reward}): {', '.join(scenarios)}")

    plot_gap_distribution(seeds_dir, scenarios, args.reward, out_dir / f"seed_gap_distribution_{args.reward}.png")
    plot_learning_curves(seeds_dir, scenarios, args.reward, out_dir / f"seed_learning_curves_{args.reward}.png")
    plot_water_distribution(seeds_dir, scenarios, args.reward, out_dir / f"seed_water_distribution_{args.reward}.png")
    for f in ["seed_gap_distribution", "seed_learning_curves", "seed_water_distribution"]:
        print(f"wrote {out_dir / f}_{args.reward}.png")


if __name__ == "__main__":
    main()
