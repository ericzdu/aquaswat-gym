"""Phase-1 sim-to-real validation (Leg 1). See RL_ENVIRONMENT_PLAN.md § Positioning.

This is *the gate*: if AquaCrop does not reproduce the site's measured yields, the RL "value of
adaptivity" claim in Leg 2 rests on an unvalidated model.

For each real season in the user's dataset:
  1. Build AquaCrop from the real inputs (observed weather, soil, planting date, applied irrigation).
  2. Run to termination (with the farmer's irrigation schedule replayed as extra precipitation on the
     days it was applied — the standard approach when the schedule is known but the method is not).
  3. Compare simulated yield (and optionally canopy / biomass) to the measured values.
  4. Report standard AquaCrop validation metrics: RMSE, NRMSE, Willmott d-index, R², PBIAS.

Usage:
    # With real data:
    uv run python scripts/validate_sim.py --dataset /path/to/dataset_root

    # With a dummy dataset for bring-up / CI:
    uv run python scripts/validate_sim.py --dataset /tmp/dummy_val_dataset --dummy
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from aquacrop.utils import prepare_weather

from aquacrop import AquaCropModel, Crop, InitialWaterContent, IrrigationManagement
from aquacrop_rl.soils import make_soil


def _read_aquacrop_weather(path: str | Path) -> pd.DataFrame:
    """Read and standardize a weather file via AquaCrop's own parser."""
    return prepare_weather(str(path))


def _load_irrigation(path: str | Path) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["date"])
    df["depth_mm"] = df["depth_mm"].astype(float)
    return df.set_index("date")["depth_mm"]


def _build_and_run(season_id: str, weather_path: str | Path, irr_path: str | Path,
                   planting_date: str, soil_type: str = "Portneuf",
                   crop_name: str = "Maize") -> dict:
    """Build AquaCrop model for one season, run to termination, return terminal outputs."""
    weather = _read_aquacrop_weather(weather_path)
    irr = _load_irrigation(irr_path)

    weather_dates = pd.to_datetime(weather["Date"])
    sim_start = weather_dates.iloc[0].strftime("%Y/%m/%d")
    sim_end = weather_dates.iloc[-1].strftime("%Y/%m/%d")

    weather = weather.copy()
    irr_aligned = pd.Series(0.0, index=range(len(weather)))
    for idx, d in weather_dates.items():
        if d in irr.index:
            irr_aligned[idx] = irr[d]
    weather["Precipitation"] = weather["Precipitation"].fillna(0.0) + irr_aligned.values

    model = AquaCropModel(
        sim_start, sim_end, weather,
        make_soil(soil_type),
        Crop(crop_name, planting_date=planting_date),
        InitialWaterContent(value=["FC"]),
        irrigation_management=IrrigationManagement(irrigation_method=0),
    )
    model.run_model(till_termination=True)

    if model._outputs is None or model._outputs.water_flux is None:
        return {"season_id": season_id, "sim_yield_t_ha": float("nan"),
                "sim_season_mm": float("nan"), "sim_biomass": float("nan"),
                "error": "model did not produce outputs"}

    results = model.get_simulation_results()
    if results is None or results.empty:
        return {"season_id": season_id, "sim_yield_t_ha": float("nan"),
                "sim_season_mm": float("nan"), "sim_biomass": float("nan"),
                "error": "empty simulation results"}

    r = results.iloc[0]
    return {
        "season_id": season_id,
        "sim_yield_t_ha": float(r.get("Dry yield (tonne/ha)", float("nan"))),
        "sim_season_mm": float(r.get("Seasonal irrigation (mm)", 0.0)),
        "sim_biomass": float(r.get("Total biomass (tonne/ha)", float("nan"))),
        "error": None,
    }


def _metrics(y_obs: np.ndarray, y_sim: np.ndarray) -> dict:
    """Standard sim-to-real metrics in the style of the AquaCrop validation literature."""
    valid = ~(np.isnan(y_obs) | np.isnan(y_sim))
    n = int(valid.sum())
    if n < 3:
        return {"n": n, "rmse": float("nan"), "nrmse": float("nan"),
                "r2": float("nan"), "d_index": float("nan"), "pbias": float("nan")}

    obs, sim = y_obs[valid], y_sim[valid]
    diff = sim - obs
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    nrmse = float(rmse / np.mean(obs)) if np.mean(obs) > 1e-10 else float("nan")
    # Willmott d-index (1981): 1 - sum(diff^2) / sum((|sim-mean_obs| + |obs-mean_obs|)^2)
    mean_obs = np.mean(obs)
    d_num = float(np.sum(diff ** 2))
    d_den = float(np.sum((np.abs(sim - mean_obs) + np.abs(obs - mean_obs)) ** 2))
    d_index = float(1.0 - d_num / d_den) if d_den > 1e-10 else float("nan")
    # R²
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((obs - mean_obs) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-10 else float("nan")
    # PBIAS
    pbias = float(100.0 * np.sum(diff) / np.sum(obs)) if np.sum(obs) > 1e-10 else float("nan")

    return {"n": n, "rmse": round(rmse, 3), "nrmse": round(nrmse, 3),
            "r2": round(r2, 3), "d_index": round(d_index, 3), "pbias": round(pbias, 2)}


def _load_dataset(root: str) -> tuple[pd.DataFrame, list[dict]]:
    """Load the dataset and return (seasons_df, list of run specs)."""
    root = Path(root)
    seasons = pd.read_csv(root / "seasons.csv")
    specs = []
    for _, row in seasons.iterrows():
        sid = row["season_id"]
        wpath = root / "weather" / f"{sid}.csv"
        ipath = root / "irrigation" / f"{sid}.csv"
        if not wpath.exists():
            print(f"  WARNING: weather file missing for {sid}, skipping")
            continue
        if not ipath.exists():
            print(f"  WARNING: irrigation file missing for {sid}, skipping")
            continue
        specs.append({
            "season_id": sid,
            "weather_path": str(wpath),
            "irrigation_path": str(ipath),
            "planting_date": str(row["planting_date"]),
            "soil_type": row.get("soil_type", "Portneuf"),
            "crop_name": row.get("crop", "Maize"),
            "year": int(row["year"]),
        })
    return seasons, specs


def _write_dummy_dataset(root: str) -> None:
    """Write a test dataset for bring-up / CI."""
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    (root / "weather").mkdir(parents=True, exist_ok=True)
    (root / "irrigation").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    rows = []
    measured = []
    for i, year in enumerate(range(2003, 2023)):
        sid = f"{year}_01"
        planting = "05/01"
        rows.append({"season_id": sid, "year": year, "planting_date": planting,
                     "soil_type": "Portneuf", "crop": "Maize"})

        dates = pd.date_range(f"{year}-05-01", periods=183, freq="D")
        weather = pd.DataFrame({
            "Day": dates.day,
            "Month": dates.month,
            "Year": dates.year,
            "Tmin(C)": np.maximum(-5.0, rng.normal(10.0, 5.0, size=183)),
            "Tmax(C)": np.maximum(0.0, rng.normal(25.0, 5.0, size=183)),
            "Prcp(mm)": np.maximum(0, rng.normal(0.5, 2.0, size=183)),
            "Et0(mm)": np.maximum(1.0, rng.normal(5.0, 1.5, size=183)),
        })
        weather.to_csv(root / "weather" / f"{sid}.csv", index=False, sep=" ")

        irr = pd.DataFrame({
            "date": dates[::7],
            "depth_mm": rng.uniform(10, 25, size=len(dates[::7])),
        })
        irr.to_csv(root / "irrigation" / f"{sid}.csv", index=False)

        measured.append({"season_id": sid, "yield_t_ha": round(rng.uniform(10, 15), 2),
                         "season_mm": round(irr["depth_mm"].sum(), 1)})

    pd.DataFrame(rows).to_csv(root / "seasons.csv", index=False)
    pd.DataFrame(measured).to_csv(root / "measured.csv", index=False)
    print(f"dummy dataset written to {root}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=None, help="path to dataset root")
    ap.add_argument("--dummy", action="store_true",
                    help="create and validate against a dummy dataset for bring-up / CI")
    ap.add_argument("--out", default="results/validation_report.json",
                    help="path for the validation report JSON")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    if args.dummy:
        _write_dummy_dataset("/tmp/aquacrop_validation_dummy")
        args.dataset = "/tmp/aquacrop_validation_dummy"

    if args.dataset is None:
        ap.print_help()
        print("\nERROR: either --dataset or --dummy is required")
        raise SystemExit(1)

    print(f"loading dataset from {args.dataset}")
    root = Path(args.dataset)
    if not root.exists():
        raise SystemExit(f"dataset root not found: {args.dataset}")

    measured_df = pd.read_csv(root / "measured.csv", index_col="season_id")
    seasons_df, specs = _load_dataset(str(root))
    print(f"  {len(seasons_df)} seasons in index, {len(specs)} with weather+irrigation files")

    results = []
    for spec in specs:
        sid = spec["season_id"]
        print(f"  running {sid} ({spec['year']}) ... ", end="", flush=True)
        out = _build_and_run(
            sid, spec["weather_path"], spec["irrigation_path"],
            spec["planting_date"], spec["soil_type"], spec["crop_name"],
        )
        if out["error"]:
            print(f"ERROR: {out['error']}")
        else:
            m = measured_df.loc[sid]
            out["obs_yield_t_ha"] = float(m["yield_t_ha"])
            out["obs_season_mm"] = float(m["season_mm"])
            diff = out["sim_yield_t_ha"] - out["obs_yield_t_ha"]
            print(f"obs={out['obs_yield_t_ha']:.2f}  sim={out['sim_yield_t_ha']:.2f}  "
                  f"Δ={diff:+.2f} t/ha")
        results.append(out)

    df = pd.DataFrame(results)
    valid = df.dropna(subset=["sim_yield_t_ha", "obs_yield_t_ha"])
    valid = valid[valid["error"].isna()]

    yield_metrics = _metrics(
        valid["obs_yield_t_ha"].to_numpy(),
        valid["sim_yield_t_ha"].to_numpy(),
    )

    report = {
        "n_seasons": int(len(specs)),
        "n_valid": int(len(valid)),
        "n_failed": int(len(results) - len(valid)),
        "yield": yield_metrics,
        "per_season": results,
        "dataset": str(args.dataset),
        "note": "The gate: if NRMSE > 0.30 or d_index < 0.70, the model needs calibration before RL.",
    }
    (Path(args.out).parent).mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nwrote {args.out}")
    print(f"  valid seasons: {yield_metrics['n']}")
    print(f"  RMSE:       {yield_metrics['rmse']} t/ha")
    print(f"  NRMSE:      {yield_metrics['nrmse']}")
    print(f"  R²:         {yield_metrics['r2']}")
    print(f"  d-index:    {yield_metrics['d_index']}")
    print(f"  PBIAS:      {yield_metrics['pbias']}%")

    if valid["error"].notna().any():
        failed = valid[valid["error"].notna()]
        print(f"\n  WARNING: {len(failed)} season(s) had errors:")
        for _, r in failed.iterrows():
            print(f"    {r['season_id']}: {r['error']}")


if __name__ == "__main__":
    main()
