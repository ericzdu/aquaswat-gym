"""Rewarders: model output -> scalar reward. Sparse at season end by default.

Presets (RL_ENVIRONMENT_PLAN.md § Reward):
  ProfitRewarder            crop_price*yield - irr_cost*season_mm - fixed_cost   (default)
  DenseProfitRewarder       same total, but the water cost is paid per step, not at season end
  WaterProductivityRewarder yield / seasonal water ("crop per drop")

A ProfitRewarder(cap_penalty>0) gives the water-capped variant (penalize mm over max_irr_season).
All objectives are reported at eval regardless of the training reward (see env.info).

reward() signature: reward(model, terminated, cum_irr, step_irr) — step_irr is the irrigation (mm)
applied during THIS step (the decision chunk just simulated). Sparse rewarders ignore it.
"""

from __future__ import annotations


def _season_outputs(model):
    r = model.get_simulation_results().iloc[0]
    return float(r["Dry yield (tonne/ha)"]), float(r["Seasonal irrigation (mm)"])


class ProfitRewarder:
    """Season-end profit ($/ha), fully sparse. Reference defaults: 180 $/t, 1 $/ha-mm, 1728 fixed."""

    def __init__(self, config, cap_penalty: float = 0.0):
        self.c = config
        self.cap_penalty = cap_penalty

    def reward(self, model, terminated, cum_irr, step_irr=0.0) -> float:
        if not terminated:
            return 0.0
        yld, season_mm = _season_outputs(model)
        profit = self.c.crop_price * yld - self.c.irr_cost * season_mm - self.c.fixed_cost
        if self.cap_penalty:
            profit -= self.cap_penalty * max(0.0, season_mm - self.c.max_irr_season)
        return float(profit)


class DenseProfitRewarder:
    """Identical episode-total to ProfitRewarder, but the water cost is charged as it is incurred.

    Motivation: with the fully sparse reward, the water cost (~$56/ha of the difference between a
    tuned and an over-watering policy) arrives once at season end, buried under season-to-season
    yield/weather variance ~5-6x larger. The differential-evolution SMT baseline sees water cost as a
    stable 15-year *mean* and tunes against it; PPO sees it as per-episode noise. This shifts *when*
    PPO is told about the cost, not *what* it is charged:

        each step:      -irr_cost * step_irr          (the water bought this decision)
        terminal step:  -irr_cost * step_irr + crop_price*yield - fixed_cost - cap_penalty*over

    Summed over the episode this telescopes to exactly crop_price*yield - irr_cost*season_mm -
    fixed_cost, so the *objective* is unchanged and the SMT-vs-PPO comparison stays fair (both are
    still scored on the same profit; only PPO's learning signal is reshaped). Yield stays terminal —
    AquaCrop only realises it at harvest — so this is credit assignment for the water term alone.
    """

    def __init__(self, config, cap_penalty: float = 0.0):
        self.c = config
        self.cap_penalty = cap_penalty

    def reward(self, model, terminated, cum_irr, step_irr=0.0) -> float:
        r = -self.c.irr_cost * float(step_irr)          # water cost, paid at the moment it is spent
        if terminated:
            yld, season_mm = _season_outputs(model)
            r += self.c.crop_price * yld - self.c.fixed_cost
            if self.cap_penalty:
                r -= self.cap_penalty * max(0.0, season_mm - self.c.max_irr_season)
        return float(r)


class WaterProductivityRewarder:
    """Yield per unit irrigation water (tonne/ha per mm). Sparse at season end."""

    def __init__(self, config):
        self.c = config

    def reward(self, model, terminated, cum_irr, step_irr=0.0) -> float:
        if not terminated:
            return 0.0
        yld, season_mm = _season_outputs(model)
        return float(yld / season_mm) if season_mm > 1e-6 else float(yld)


def make_rewarder(config):
    if getattr(config, "dense_water_cost", False):
        return DenseProfitRewarder(config)
    return ProfitRewarder(config)
