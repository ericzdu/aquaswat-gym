"""Value-of-perfect-foresight ceiling — how much could ANY SMT-4 policy gain from knowing the weather?

Motivation (advisor question): a well-tuned STATIC threshold is not weather-blind — AquaCrop evaluates
it against realized soil moisture every day, so it already reacts to weather. The only thing a
forecast-adaptive policy (PPO, MPC, ...) can add on top is ANTICIPATION. This script upper-bounds that
added value in the SMT-4 action space PPO actually uses:

  For each scenario and each held-out eval year:
    static profit = the reported cross-year optimized SMT-4 (tuned on the 15 train years) run on that year
    oracle profit = SMT-4 tuned on THAT SINGLE eval year with perfect hindsight, SAME DE budget
    ceiling gap   = oracle - static  (>= 0 up to DE noise)

`ceiling gap` is the maximum profit a *constant-per-season* SMT-4 rule could earn from perfectly
knowing the year in advance. Any policy in the SMT-4 class (including PPO) is bounded by it. If the
ceiling is small, weather is not variable enough to beat a well-tuned static threshold — PPO's failure
to win is then a property of the problem, not an RL tuning artifact.

Fairness: static and oracle get the SAME DE budget (--de-maxiter/--de-popsize, defaulting to the grid's
10/6). The only difference is what the optimizer is allowed to know (all train years vs. the realized
eval year). Static thresholds are read from results/grid/{scenario}.json so the baseline is exactly the
number already in the report.

Usage:
    uv run python scripts/foresight_ceiling.py                 # full grid -> results/ceiling/
    uv run python scripts/foresight_ceiling.py --scenarios default severe_cap
    uv run python scripts/foresight_ceiling.py --smoke         # quick 1-scenario sanity check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# reuse the exact machinery the grid used, so numbers are comparable
sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import SCENARIOS, eval_over_years, optimize_smt, smt_to_action  # noqa: E402

from aquacrop_rl import EnvConfig  # noqa: E402


def year_profit(config, year, smt) -> float:
    a = smt_to_action(smt)
    df = eval_over_years(config, [year], lambda obs, a=a: a)
    return float(df["profit"].iloc[0])


def run(args):
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    grid = Path(args.grid_dir)

    scenarios = args.scenarios or list(SCENARIOS)
    peryear = []
    for sc in scenarios:
        jpath = grid / f"{sc}.json"
        if not jpath.exists():
            print(f"  !! skipping {sc}: {jpath} not found")
            continue
        js = json.loads(jpath.read_text())
        static_smt = np.asarray(js["optimized_smt_thresholds"], dtype=float)
        config = EnvConfig().evolve(**SCENARIOS[sc])
        eval_years = list(config.eval_years)
        print(f"\n=== {sc}  static SMT={np.round(static_smt,1)}  eval={len(eval_years)}y ===")
        for y in eval_years:
            sp = year_profit(config, y, static_smt)
            # perfect foresight: tune SMT-4 on THIS year alone, same DE budget as the static optimum
            smt_y, _ = optimize_smt(config, [y], maxiter=args.de_maxiter,
                                    popsize=args.de_popsize, seed=args.seed)
            op = year_profit(config, y, smt_y)
            gap = op - sp
            peryear.append({
                "scenario": sc, "year": y, "static_profit": round(sp, 1),
                "oracle_profit": round(op, 1), "gap": round(gap, 1),
                "gap_pct": round(100.0 * gap / abs(sp), 2) if abs(sp) > 1e-9 else float("nan"),
                "oracle_smt": [round(float(x), 1) for x in smt_y],
            })
            print(f"  {y}: static={sp:8.1f}  oracle={op:8.1f}  gap={gap:+7.1f} "
                  f"({peryear[-1]['gap_pct']:+.1f}%)  oracle_smt={peryear[-1]['oracle_smt']}")

    py = pd.DataFrame(peryear)
    py.to_csv(outdir / "ceiling_per_year.csv", index=False)

    # per-scenario summary, with the PPO gap already on disk for context
    rows = []
    for sc in scenarios:
        sub = py[py["scenario"] == sc]
        if sub.empty:
            continue
        js = json.loads((grid / f"{sc}.json").read_text())
        by = {s["policy"]: s for s in js["summary"]}
        rows.append({
            "scenario": sc,
            "static_mean": round(sub["static_profit"].mean(), 1),
            "oracle_mean": round(sub["oracle_profit"].mean(), 1),
            "ceiling_gap": round(sub["gap"].mean(), 1),
            "ceiling_gap_pct": round(sub["gap_pct"].mean(), 2),
            "ceiling_gap_max_year": round(sub["gap"].max(), 1),
            # what PPO actually achieved vs the same static optimum (negative = lost)
            "ppo_minus_optsmt": js.get("ppo_minus_optsmt_profit"),
            "ppo_mean": by.get("ppo", {}).get("profit_mean"),
        })
    summ = pd.DataFrame(rows)
    summ.to_csv(outdir / "ceiling_summary.csv", index=False)
    print("\n=== FORESIGHT-CEILING SUMMARY (mean over eval years) ===")
    print(summ.to_string(index=False))
    print(f"\nwrote {outdir/'ceiling_summary.csv'} and {outdir/'ceiling_per_year.csv'}")
    return summ, py


def plot(outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summ = pd.read_csv(outdir / "ceiling_summary.csv")
    py = pd.read_csv(outdir / "ceiling_per_year.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    x = np.arange(len(summ))
    w = 0.38
    ax1.bar(x - w / 2, summ["ceiling_gap"], w, label="foresight ceiling (max any SMT-4 policy could gain)",
            color="#2a9d8f")
    ax1.bar(x + w / 2, summ["ppo_minus_optsmt"], w, label="PPO actual (vs same static optimum)",
            color="#e76f51")
    ax1.axhline(0, color="k", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(summ["scenario"], rotation=45, ha="right")
    ax1.set_ylabel("profit vs static optimum ($/ha)")
    ax1.set_title("Value of perfect foresight vs. what PPO achieved")
    ax1.legend(fontsize=9)
    ax1.grid(axis="y", alpha=0.3)

    # per-year gap distribution
    scs = list(summ["scenario"])
    data = [py[py["scenario"] == s]["gap"].values for s in scs]
    ax2.boxplot(data, showmeans=True)  # matplotlib>=3.9 renamed labels->tick_labels; set ticks below
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xticks(np.arange(1, len(scs) + 1))
    ax2.set_xticklabels(scs, rotation=45, ha="right")
    ax2.set_ylabel("per-year ceiling gap ($/ha)")
    ax2.set_title("Per-year value of perfect foresight (oracle − static)")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = outdir / "ceiling.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="*", default=None, help="subset of scenarios (default: all)")
    ap.add_argument("--grid-dir", default="results/grid", help="dir with {scenario}.json static optima")
    ap.add_argument("--out", default="results/ceiling")
    ap.add_argument("--de-maxiter", type=int, default=10, help="DE budget (match the grid's optimize_smt)")
    ap.add_argument("--de-popsize", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="quick check: default scenario, tiny DE budget")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    if args.smoke:
        args.scenarios = ["default"]
        args.de_maxiter = 3
        args.de_popsize = 4

    run(args)
    if not args.no_plot:
        plot(Path(args.out))


if __name__ == "__main__":
    main()
