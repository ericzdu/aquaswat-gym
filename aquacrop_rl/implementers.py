"""Implementers: agent action -> irrigation setting written to the live AquaCropModel.

Two encodings (config knob), both from the reference gym:

- SMT4Implementer (primary): action Box(4) in [-1,1] -> soil-moisture thresholds (a+1)*50 in [0,100]
  %TAW, one per growth stage. Uses AquaCrop's NATIVE SMT (irrigation_method=1): we set
  `model._param_struct.IrrMngt.SMT` at each decision and let AquaCrop apply it daily. This lets us
  step a whole decision-chunk per call (fast).
- DepthImplementer (knob): action Box(1) in [0,1] -> a fixed depth a*max_irr_event mm, applied each
  day of the chunk via `model._param_struct.IrrMngt.depth` (irrigation_method=5).

Both expose `irrigation_method` (so the env builds the right IrrigationManagement) and `action_space`.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces


class SMT4Implementer:
    """Soil-moisture-threshold (4 growth stages). Primary encoding. AquaCrop irrigation_method=1."""

    irrigation_method = 1

    @property
    def action_space(self):
        return spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

    def initial_kwargs(self):
        return {"SMT": [70.0] * 4}

    def apply(self, model, action):
        smt = (np.asarray(action, dtype=float) + 1.0) * 50.0   # [-1,1] -> [0,100] %TAW
        model._param_struct.IrrMngt.SMT = np.clip(smt, 0.0, 100.0)


class DepthImplementer:
    """Direct depth (continuous mm). The knob. AquaCrop irrigation_method=5."""

    irrigation_method = 5

    def __init__(self, max_irr_event: float = 25.0):
        self.max_irr_event = max_irr_event

    @property
    def action_space(self):
        return spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)

    def initial_kwargs(self):
        return {}

    def apply(self, model, action):
        depth = float(np.clip(action, 0.0, 1.0)) * self.max_irr_event
        model._param_struct.IrrMngt.depth = depth


def make_implementer(config):
    if config.action_set == "smt4":
        return SMT4Implementer()
    if config.action_set == "depth":
        return DepthImplementer(max_irr_event=config.max_irr_event)
    raise ValueError(f"unknown action_set: {config.action_set!r}")
