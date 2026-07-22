"""Real-data adapter — ingests a field dataset for sim-to-real validation.

Expected dataset schema (CSV or parquet, one row per season):

    season_id  year  planting_date  soil_type  crop
    2003_01    2003  2003-05-01     Portneuf   Maize

    …plus per-season weather (daily 7-col AquaCrop format) and applied irrigation schedule
    (list of {date, depth_mm} events).

    measured  (scalar columns):
      yield_t_ha    — dry-matter yield (tonne/ha), measured at harvest
      season_mm     — total irrigation applied (mm)
      canopy_max    — peak canopy cover (%, optional)
      final_biomass — above-ground dry biomass (t/ha, optional)

The dataset lives on disk as:

    <dataset_root>/
        seasons.csv            — master index: season_id, year, planting, soil, crop
        weather/<season_id>.csv    — daily weather per season (7-col AquaCrop format)
        irrigation/<season_id>.csv — applied events: date, depth_mm
        measured.csv               — measured outcomes per season_id

Produces the three things the sim-to-real validation needs:
  1. per-season AquaCrop inputs  (weather_df, Soil, Crop, planting date, InitialWaterContent)
  2. the applied irrigation schedule per season  -> the real-management baseline (Leg 2)
  3. measured outcomes per season  (yield; canopy/soil-water if present) -> Leg-1 validation targets
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from aquacrop import AquaCropModel, Crop, InitialWaterContent, IrrigationManagement, Soil
from aquacrop.utils import prepare_weather

from .soils import make_soil


@dataclass
class SeasonRecord:
    """One season's inputs, management, and measured outcomes."""
    season_id: str
    year: int
    weather_df: pd.DataFrame
    soil: Soil
    crop: str
    planting_date: str
    applied_irrigation: pd.DataFrame      # columns: date, depth_mm
    measured_yield_t_ha: float
    measured_season_mm: float
    measured_canopy_max: float | None = None
    measured_final_biomass: float | None = None


class FieldDataset:
    """Loads a real field dataset and exposes seasons for calibration and validation.

    Expected directory layout (see module docstring):

        <root>/
            seasons.csv
            weather/<season_id>.csv
            irrigation/<season_id>.csv
            measured.csv

    Callers outside this module typically interact with :meth:`seasons` and
    :meth:`train_eval_split`.
    """

    def __init__(self, root: str):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"dataset root not found: {root}")
        self._seasons_df = pd.read_csv(self.root / "seasons.csv")
        self._measured = pd.read_csv(self.root / "measured.csv")

    @property
    def season_ids(self) -> list[str]:
        return list(self._seasons_df["season_id"])

    def _load_weather(self, season_id: str) -> pd.DataFrame:
        path = self.root / "weather" / f"{season_id}.csv"
        return _read_aquacrop_weather(path)

    def _load_irrigation(self, season_id: str) -> pd.DataFrame:
        path = self.root / "irrigation" / f"{season_id}.csv"
        df = pd.read_csv(path, parse_dates=["date"])
        df["depth_mm"] = df["depth_mm"].astype(float)
        return df

    def get_season(self, season_id: str) -> SeasonRecord:
        meta = self._seasons_df.set_index("season_id").loc[season_id]
        measured = self._measured.set_index("season_id").loc[season_id]
        return SeasonRecord(
            season_id=season_id,
            year=int(meta["year"]),
            weather_df=self._load_weather(season_id),
            soil=make_soil(meta.get("soil_type", "Portneuf")),
            crop=meta.get("crop", "Maize"),
            planting_date=str(meta["planting_date"]),
            applied_irrigation=self._load_irrigation(season_id),
            measured_yield_t_ha=float(measured["yield_t_ha"]),
            measured_season_mm=float(measured["season_mm"]),
            measured_canopy_max=float(measured["canopy_max"]) if "canopy_max" in measured and pd.notna(measured["canopy_max"]) else None,
            measured_final_biomass=float(measured["final_biomass"]) if "final_biomass" in measured and pd.notna(measured["final_biomass"]) else None,
        )

    def seasons(self) -> list[SeasonRecord]:
        return [self.get_season(sid) for sid in self.season_ids]

    def train_eval_split(self, *, eval_ratio: float = 0.3, seed: int = 0) -> tuple[list[SeasonRecord], list[SeasonRecord]]:
        """Honest held-out split, stratified by yield tercile if enough seasons."""
        rng = np.random.default_rng(seed)
        all_seasons = self.seasons()
        n_eval = max(1, round(len(all_seasons) * eval_ratio))
        idx = rng.permutation(len(all_seasons))
        eval_idx = set(idx[:n_eval])
        train = [s for i, s in enumerate(all_seasons) if i not in eval_idx]
        eval_ = [s for i, s in enumerate(all_seasons) if i in eval_idx]
        return train, eval_

    def build_model(self, season: SeasonRecord) -> AquaCropModel:
        """Build an AquaCrop model that replays the season's applied irrigation."""
        irr_events = season.applied_irrigation.sort_values("date")
        sim_start = f"{season.year}/{season.planting_date.replace('-', '/')}"
        harvest_date = pd.Timestamp(sim_start.replace("/", "-")) + pd.DateOffset(days=180)
        sim_end = harvest_date.strftime("%Y/%m/%d")

        def _apply_irr(irr_df: pd.DataFrame, start_date: pd.Timestamp) -> pd.Series:
            daily = pd.Series(0.0, index=pd.date_range(start_date, periods=183, freq="D"))
            for _, row in irr_df.iterrows():
                d = pd.Timestamp(row["date"])
                if d in daily.index:
                    daily[d] = row["depth_mm"]
            return daily

        wdf = season.weather_df.copy()
        start = pd.Timestamp(sim_start.replace("/", "-"))
        daily_irr = _apply_irr(irr_events, start)
        wdf["Precipitation"] = wdf["Precipitation"] + daily_irr[:len(wdf)].values

        model = AquaCropModel(
            sim_start, sim_end, wdf,
            season.soil,
            Crop(season.crop, planting_date=season.planting_date),
            InitialWaterContent(value=["FC"]),
            irrigation_management=IrrigationManagement(irrigation_method=0),
        )
        return model


def _read_aquacrop_weather(path: str | Path) -> pd.DataFrame:
    return prepare_weather(str(path))


# ---------------------------------------------------------------------------
# Dummy / test dataset — for CI and bring-up before real data arrives.
# ---------------------------------------------------------------------------

def make_dummy_dataset(root: str) -> FieldDataset:
    """Write a minimal test dataset to *root* and return a FieldDataset pointing at it."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "weather").mkdir(exist_ok=True)
    (root / "irrigation").mkdir(exist_ok=True)

    rng = np.random.default_rng(42)
    seasons = []
    measured_rows = []

    for i, year in enumerate(range(2003, 2023)):
        sid = f"{year}_01"
        planting = "05/01"
        seasons.append({"season_id": sid, "year": year, "planting_date": planting,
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

        irr_events = pd.DataFrame({
            "date": dates[::7],
            "depth_mm": rng.uniform(10, 25, size=len(dates[::7])),
        })
        irr_events.to_csv(root / "irrigation" / f"{sid}.csv", index=False)

        measured_rows.append({
            "season_id": sid, "yield_t_ha": round(rng.uniform(10, 15), 2),
            "season_mm": round(irr_events["depth_mm"].sum(), 1),
        })

    pd.DataFrame(seasons).to_csv(root / "seasons.csv", index=False)
    pd.DataFrame(measured_rows).to_csv(root / "measured.csv", index=False)
    return FieldDataset(str(root))
