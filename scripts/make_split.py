"""Regenerate the stratified train/eval year split, and report its balance.

WHY STRATIFY: with only 23 real seasons, a chronological split is a lottery on climate. At Kimberly
a 2003-18/2019-25 split leaves the eval set dry-skewed (median 73 mm vs 94 mm train; 4 dry/1 normal/
2 wet), so a policy would be judged on systematically drier years than it trained on — confounding
"does adaptivity pay?" with "was eval harder?". Stratifying on season rainfall terciles removes that.

METHOD: bin the seasons into rainfall terciles (dry/normal/wet), sort each bin by rainfall, and take
every 3rd year (offset 1) for eval. Sorting by rainfall rather than year means the eval picks spread
across each stratum's range instead of clustering. Fully deterministic — no seed, no shuffling.

The printed tuples are pasted into aquacrop_rl/configs.py as KIMBERLY_TRAIN_YEARS/KIMBERLY_EVAL_YEARS
(kept as literals so EnvConfig stays pure data and the split can't silently drift).

Usage:
    uv run python scripts/make_split.py
"""

from __future__ import annotations

import argparse

import pandas as pd

from aquacrop_rl.configs import EnvConfig
from aquacrop_rl.scenario import load_weather


def season_rain(config: EnvConfig) -> pd.Series:
    """Total season (season_start..season_end) precipitation per year, mm."""
    w = load_weather(config).copy()
    w["Date"] = pd.to_datetime(w["Date"])
    md = w["Date"].dt.strftime("%m-%d")
    s = w[(md >= config.season_start.replace("/", "-")) & (md <= config.season_end.replace("/", "-"))]
    return s.groupby(s["Date"].dt.year)["Precipitation"].sum()


def stratified_split(rain: pd.Series, every: int = 3, offset: int = 1):
    lo, hi = rain.quantile(1 / 3), rain.quantile(2 / 3)
    strata = {
        "dry": rain[rain <= lo],
        "normal": rain[(rain > lo) & (rain < hi)],
        "wet": rain[rain >= hi],
    }
    train, evl = [], []
    for name, ser in strata.items():
        years = list(ser.sort_values().index)      # sort by rainfall -> even coverage of the range
        ev = years[offset::every]
        tr = [y for y in years if y not in ev]
        train += tr
        evl += ev
        print(f"  {name:7s} n={len(years):2d}  rain {ser.min():3.0f}-{ser.max():3.0f} mm"
              f"  eval={sorted(ev)}")
    return sorted(train), sorted(evl), strata


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--every", type=int, default=3, help="take every Nth year of each stratum for eval")
    ap.add_argument("--offset", type=int, default=1)
    args = ap.parse_args()

    config = EnvConfig()
    rain = season_rain(config)
    print(f"site weather: {config.weather_path}")
    print(f"{len(rain)} seasons {rain.index.min()}-{rain.index.max()}  "
          f"rain median {rain.median():.0f} mm ({rain.min():.0f}-{rain.max():.0f})\n")

    train, evl, strata = stratified_split(rain, args.every, args.offset)

    tr_r, ev_r = rain[train], rain[evl]
    print(f"\ntrain n={len(train)}  rain median {tr_r.median():.0f} mm ({tr_r.min():.0f}-{tr_r.max():.0f})")
    print(f"eval  n={len(evl)}  rain median {ev_r.median():.0f} mm ({ev_r.min():.0f}-{ev_r.max():.0f})")
    counts = {k: sum(1 for y in evl if y in s.index) for k, s in strata.items()}
    print(f"eval stratum balance: {counts}")
    try:
        from scipy import stats
        p = stats.mannwhitneyu(tr_r, ev_r, alternative="two-sided").pvalue
        print(f"Mann-Whitney train vs eval rain: p={p:.3f}  (large p = balanced, which is what we want)")
    except Exception:
        pass

    print("\n# paste into aquacrop_rl/configs.py")
    print(f"KIMBERLY_TRAIN_YEARS = {tuple(train)}")
    print(f"KIMBERLY_EVAL_YEARS = {tuple(evl)}")


if __name__ == "__main__":
    main()
