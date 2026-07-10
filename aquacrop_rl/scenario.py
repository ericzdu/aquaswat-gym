"""Scenario sampler: per-reset() draws that force generalization.

First-class from day one (unlike rufas-gym, where scenario sampling is a Phase-3 add-on) because
AquaCrop seasons are cheap. Draws per episode:
  - a weather year from a multi-year (stochastically generated) climate series, with a train/eval split
  - optional rainfall on/off, start-day shift (dayshift), and seasonal-cap randomization

Weather series generation (reference uses climate-generator .dat files, e.g. CLWG/CPWG) lives here.
"""

from __future__ import annotations


class WeatherYearSampler:
    """Samples a season's weather_df (and cap/dayshift) per reset(). Holds the train/eval split."""

    def __init__(self, weather_df, year_range, eval_mode=False):
        raise NotImplementedError("Phase 1")

    def sample(self, rng):
        raise NotImplementedError
