"""Real-data adapter — ingests the user's field dataset (see RL_ENVIRONMENT_PLAN.md § Real-data adapter).

Produces the three things the sim-to-real validation needs:
  1. per-season AquaCrop inputs  (weather_df observed, Soil, Crop, planting date, InitialWaterContent)
  2. the applied irrigation schedule per season  -> the real-management baseline (Leg 2)
  3. measured outcomes per season  (yield; canopy/soil-water if present) -> Leg-1 validation targets

Expected dataset schema is TBD until the user supplies specifics (crop, soil, #seasons, recorded
variables, planting dates, file format). Until then this is a stub documenting the interface.
"""

from __future__ import annotations


class FieldDataset:
    """Loads a real field dataset and exposes seasons for calibration, baselines, and sampling."""

    def __init__(self, path):
        raise NotImplementedError("Phase 1 — schema pending user's dataset")

    def seasons(self):
        """Iterable of season records: (inputs, applied_schedule, measured_outcomes)."""
        raise NotImplementedError

    def train_eval_split(self):
        """Honest held-out split of real seasons for RL train vs. evaluation."""
        raise NotImplementedError
