"""Scenario sampler: per-reset() draws that force generalization.

First-class from day one (unlike rufas-gym, where scenario sampling is a Phase-3 add-on) because
AquaCrop seasons are cheap. Each reset() draws a weather YEAR from a real observed series
(Kimberly, Idaho / USBR AgriMet TWFI station, 2003-2025 — 23 seasons), sliced to the season
window, with a stratified train/eval split (15 train, 8 eval, balanced across rainfall terciles)
so the policy must generalize rather than memorize a season.

SITE: Kimberly, Idaho — real observed weather. Replaces AquaCrop's bundled champion_climate.txt
(Champion, Nebraska) demo series, which is a different site ~1500 km away and far wetter.
champion_climate.txt is still loadable via config.weather_path=None for reproducibility of older runs.

Rain can optionally be zeroed (config.include_rain=False), but this also zeros the forecast
observation dimensions, deleting the signal a forecast-adaptive policy is supposed to exploit.
Real scarcity (Kimberly's median 93 mm rain vs 869 mm ETo) beats fabricated scarcity, so
zero_rain is retained only for back-compat.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from aquacrop.utils import prepare_weather, get_filepath


def load_weather(config) -> pd.DataFrame:
    """Load the site's weather series.

    `config.weather_path` points at a real observed series in AquaCrop's 7-column format (default:
    Kimberly, Idaho / AgriMet TWFI — see scripts/fetch_kimberly_weather.py). None falls back to
    AquaCrop's bundled champion_climate.txt demo series, retained only to reproduce older runs.
    """
    path = getattr(config, "weather_path", None)
    if path is None:
        return prepare_weather(get_filepath("champion_climate.txt"))
    if not Path(path).exists():
        raise FileNotFoundError(
            f"weather file not found: {path}\n"
            "Fetch it with: uv run python scripts/fetch_kimberly_weather.py"
        )
    return prepare_weather(str(path))


@dataclass
class Scenario:
    weather_df: pd.DataFrame
    sim_start: str
    sim_end: str
    year: int
    precip: np.ndarray
    eto: np.ndarray


class WeatherYearSampler:
    """Samples a season's weather per reset(). Holds the train/eval split."""

    def __init__(self, config, eval_mode: bool = False, weather_df: pd.DataFrame | None = None,
                 years: list[int] | None = None):
        self.c = config
        self.eval_mode = eval_mode
        self.wdf = weather_df if weather_df is not None else load_weather(config)
        # explicit `years` overrides the train/eval split (used to pin a single eval year)
        self.years = list(years) if years is not None else list(
            config.eval_years if eval_mode else config.train_years
        )
        avail = set(pd.to_datetime(self.wdf["Date"]).dt.year.unique())
        self.years = [y for y in self.years if y in avail]
        if not self.years:
            raise ValueError("no requested years present in the weather series")

    def sample(self, rng: np.random.Generator) -> Scenario:
        year = int(rng.choice(self.years))
        sim_start = f"{year}/{self.c.season_start}"
        sim_end = f"{year}/{self.c.season_end}"
        start = pd.Timestamp(sim_start.replace("/", "-"))
        end = pd.Timestamp(sim_end.replace("/", "-"))
        dates = pd.to_datetime(self.wdf["Date"])
        df = self.wdf.loc[(dates >= start) & (dates <= end)].copy().reset_index(drop=True)
        if not self.c.include_rain:
            df["Precipitation"] = 0.0
        return Scenario(
            weather_df=df, sim_start=sim_start, sim_end=sim_end, year=year,
            precip=df["Precipitation"].to_numpy(dtype=float),
            eto=df["ReferenceET"].to_numpy(dtype=float),
        )
