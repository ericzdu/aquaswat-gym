"""Rewarders: model output -> scalar reward. Sparse at season end by default.

Presets (RL_ENVIRONMENT_PLAN.md § Reward):
  ProfitRewarder            crop_price*yield - irr_cost*season_mm - fixed_cost   (default)
  WaterProductivityRewarder yield / seasonal water ("crop per drop")
  profit_water_capped       profit with seasonal-cap violation via the constrainer

All objectives are reported at eval regardless of the training reward.
"""

from __future__ import annotations


class ProfitRewarder:
    """Season-end profit. Reference defaults: 180 $/t, 1 $/ha-mm, 1728 fixed."""

    def reward(self, model, terminated):
        raise NotImplementedError("Phase 1")


class WaterProductivityRewarder:
    """Yield per unit water."""

    def reward(self, model, terminated):
        raise NotImplementedError("Phase 1")
