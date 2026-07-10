"""Observers: live AquaCropModel state -> observation vector.

DefaultObserver reproduces the reference's ~18-dim set:
  day, month, root-zone depletion (Depletion/TAW), DAP, cumulative irrigation, canopy cover (CC),
  biomass (B), remaining seasonal water budget, a weather window (mean/sum recent precip & ETo,
  yesterday, optional N-day forecast), and a growth-stage one-hot(4).

Optional running mean/std normalization (reference computes it from random rollouts).
"""

from __future__ import annotations


class DefaultObserver:
    """~18-dim reference observation set. Optionally normalized."""

    def observe(self, model):
        raise NotImplementedError("Phase 1")
