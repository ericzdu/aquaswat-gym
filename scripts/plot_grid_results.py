"""Plot the scenario-grid experiment results (scripts/experiment.py --grid).

Reads the per-scenario JSON summaries and per-year CSVs written to results/grid/ and renders four
figures into results/grid/plots/:

  1. grid_profit_by_policy.png  — grouped bars: mean held-out profit per policy, per scenario
                                  (error bars = std across eval years).
  2. grid_gap_ci.png            — the headline: PPO - fixed-SMT profit gap per scenario, with a
                                  95% CI computed PAIRED across eval years (constant calibrated
                                  rule reused across the grid). Bars colored by sign.
  3. grid_water_use.png         — grouped bars: mean seasonal irrigation (mm) per policy, per scenario.
  4. grid_profit_vs_water.png   — profit vs water scatter, one marker per (policy, scenario): the
                                  economic frontier — who gets the most profit per mm.

Usage:
    uv run python scripts/plot_grid_results.py --results results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Canonical scenario order (mirrors SCENARIOS in scripts/experiment.py) and readable labels.
SCENARIO_ORDER = [
    "default", "capped", "zero_rain", "severe_cap",
    "moderate_cap", "cheap_water", "dear_water", "capped_dear",
]
SCENARIO_LABEL = {
    "default": "default\n(~uncapped)",
    "capped": "capped\n200mm",
    "zero_rain": "zero_rain",
    "severe_cap": "severe_cap\n100mm",
    "moderate_cap": "moderate_cap\n300mm",
    "cheap_water": "cheap_water\n$0.5",
    "dear_water": "dear_water\n$2.0",
    "capped_dear": "capped_dear\n200mm+$2",
}

# One color per policy, consistent across every figure.
POLICY_ORDER = ["rainfed", "mad", "fixed_interval", "fixed_smt", "optimized_smt", "ppo"]
POLICY_LABEL = {
    "rainfed": "rainfed", "mad": "MAD", "fixed_interval": "fixed-interval",
    "fixed_smt": "fixed SMT-4", "optimized_smt": "optimized SMT-4", "ppo": "PPO (RL)",
}
POLICY_COLOR = {
    "rainfed": "#9e9e9e", "mad": "#8d6e63", "fixed_interval": "#ffb300",
    "fixed_smt": "#5e35b1", "optimized_smt": "#1e88e5", "ppo": "#43a047",
}


def discover_scenarios(results_dir: Path) -> list[str]:
    """Scenarios present as {scenario}.json, in canonical order (unknown names appended)."""
    present = {p.stem for p in results_dir.glob("*.json") if not p.stem.endswith("_dense")}
    ordered = [s for s in SCENARIO_ORDER if s in present]
    ordered += sorted(present - set(ordered))
    return ordered


def load_summaries(results_dir: Path, scenarios: list[str]) -> dict[str, dict]:
    """scenario -> {policy -> summary-dict}, plus the top-level scenario meta."""
    out = {}
    for sc in scenarios:
        js = json.loads((results_dir / f"{sc}.json").read_text())
        out[sc] = {"_meta": js, "by_policy": {s["policy"]: s for s in js["summary"]}}
    return out


def paired_gap_ci(results_dir: Path, scenario: str,
                  a: str = "ppo", b: str = "fixed_smt", conf: float = 0.95):
    """Mean and 95% CI of the per-year (a - b) profit difference, paired on year.

    Defaults to PPO − fixed_smt (constant calibrated rule). Falls back to optimized_smt
    if the fixed_smt CSV is missing (older runs).
    Returns (mean_gap, half_width) or (None, None) if the per-year CSVs are missing.
    """
    pa = results_dir / f"{scenario}_{a}.csv"
    pb = results_dir / f"{scenario}_{b}.csv"
    if b == "fixed_smt" and not pb.exists():
        pb = results_dir / f"{scenario}_optimized_smt.csv"
    if not (pa.exists() and pb.exists()):
        return None, None
    da = pd.read_csv(pa).set_index("year")["profit"]
    db = pd.read_csv(pb).set_index("year")["profit"]
    diff = (da - db).dropna()
    n = len(diff)
    if n < 2:
        return float(diff.mean()) if n else None, 0.0
    mean = float(diff.mean())
    sem = float(diff.std(ddof=1) / np.sqrt(n))
    half = float(stats.t.ppf(0.5 + conf / 2, n - 1) * sem)
    return mean, half


def _grouped_bars(ax, scenarios, series, colors, ylabel, title, yerr=None):
    """Generic grouped bar helper: series is {policy -> [value per scenario]}."""
    x = np.arange(len(scenarios))
    policies = list(series)
    width = 0.8 / max(len(policies), 1)
    for i, pol in enumerate(policies):
        off = (i - (len(policies) - 1) / 2) * width
        err = yerr[pol] if yerr else None
        ax.bar(x + off, series[pol], width, label=POLICY_LABEL.get(pol, pol),
               color=colors.get(pol, None), yerr=err, capsize=2,
               error_kw={"elinewidth": 0.8, "alpha": 0.6})
    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIO_LABEL.get(s, s) for s in scenarios], fontsize=8)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, pad=10)
    ax.grid(True, axis="y", color="#e0e0e0", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, ncol=len(policies), loc="upper center",
              bbox_to_anchor=(0.5, -0.12), frameon=False)


def plot_profit_by_policy(summ, scenarios, out: Path):
    policies = [p for p in POLICY_ORDER
                if any(summ[sc]["by_policy"].get(p) for sc in scenarios)]
    fig, ax = plt.subplots(figsize=(13, 6))
    series, yerr = {}, {}
    for pol in policies:
        vals, errs = [], []
        for sc in scenarios:
            s = summ[sc]["by_policy"].get(pol)
            vals.append(s["profit_mean"] if s else np.nan)
            errs.append(s["profit_std"] if s else 0.0)
        series[pol], yerr[pol] = vals, errs
    _grouped_bars(ax, scenarios, series, POLICY_COLOR,
                  "Held-out profit ($/ha)", "Mean profit by policy across scenarios (±1 std)",
                  yerr=yerr)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_water_use(summ, scenarios, out: Path):
    policies = [p for p in POLICY_ORDER
                if any(summ[sc]["by_policy"].get(p) for sc in scenarios)]
    fig, ax = plt.subplots(figsize=(13, 6))
    series = {}
    for pol in policies:
        series[pol] = [
            (summ[sc]["by_policy"].get(pol) or {}).get("season_mm_mean", np.nan)
            for sc in scenarios
        ]
    _grouped_bars(ax, scenarios, series, POLICY_COLOR,
                  "Seasonal irrigation (mm)", "Mean seasonal water use by policy across scenarios")
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_gap_ci(results_dir, scenarios, out: Path):
    means, halves, labels = [], [], []
    for sc in scenarios:
        m, h = paired_gap_ci(results_dir, sc)
        if m is None:
            continue
        means.append(m)
        halves.append(h if h is not None else 0.0)
        labels.append(SCENARIO_LABEL.get(sc, sc))
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(labels))
    colors = ["#43a047" if m >= 0 else "#e53935" for m in means]
    ax.bar(x, means, 0.6, color=colors, yerr=halves, capsize=4,
           error_kw={"elinewidth": 1.0})
    ax.axhline(0, color="#333333", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("PPO − fixed-SMT profit ($/ha)", fontsize=11)
    ax.set_title("Value of adaptivity: PPO minus fixed-SMT profit gap\n"
                 "(same SMT-4 thresholds in every scenario; paired eval years, 95% CI)",
                 fontsize=13, pad=10)
    ax.grid(True, axis="y", color="#e0e0e0", lw=0.6)
    ax.set_axisbelow(True)
    for xi, m in zip(x, means):
        ax.annotate(f"{m:+.0f}", (xi, m), textcoords="offset points",
                    xytext=(0, 6 if m >= 0 else -14), ha="center", fontsize=8)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_profit_vs_water(summ, scenarios, out: Path):
    fig, ax = plt.subplots(figsize=(9, 7))
    for pol in POLICY_ORDER:
        xs, ys = [], []
        for sc in scenarios:
            s = summ[sc]["by_policy"].get(pol)
            if not s:
                continue
            xs.append(s["season_mm_mean"])
            ys.append(s["profit_mean"])
        ax.scatter(xs, ys, s=55, color=POLICY_COLOR.get(pol), label=POLICY_LABEL.get(pol, pol),
                   edgecolors="white", linewidths=0.8, zorder=3)
    ax.set_xlabel("Seasonal irrigation (mm)", fontsize=11)
    ax.set_ylabel("Held-out profit ($/ha)", fontsize=11)
    ax.set_title("Profit vs water use — the economic frontier\n(one marker per policy × scenario)",
                 fontsize=13, pad=10)
    ax.grid(True, color="#e0e0e0", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, frameon=False)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results/grid")
    ap.add_argument("--out", default=None, help="plot dir (default: <results>/plots)")
    args = ap.parse_args()

    results_dir = Path(args.results)
    out_dir = Path(args.out) if args.out else results_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = discover_scenarios(results_dir)
    if not scenarios:
        raise SystemExit(f"no {{scenario}}.json files found in {results_dir}/ — run the grid first")
    print(f"scenarios: {', '.join(scenarios)}")

    summ = load_summaries(results_dir, scenarios)

    plot_profit_by_policy(summ, scenarios, out_dir / "grid_profit_by_policy.png")
    plot_water_use(summ, scenarios, out_dir / "grid_water_use.png")
    plot_gap_ci(results_dir, scenarios, out_dir / "grid_gap_ci.png")
    plot_profit_vs_water(summ, scenarios, out_dir / "grid_profit_vs_water.png")

    for f in ["grid_profit_by_policy.png", "grid_water_use.png",
              "grid_gap_ci.png", "grid_profit_vs_water.png"]:
        print(f"wrote {out_dir / f}")


if __name__ == "__main__":
    main()
