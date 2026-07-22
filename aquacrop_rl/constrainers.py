"""Constrainers (optional): model output -> constraint values in info, for constrained/safe RL.

Primary constraint: seasonal irrigation cap (max_irr_season). Report cumulative-vs-cap so a
constrained algorithm (e.g. Lagrangian PPO) can enforce a hard water budget instead of folding it
into a reward penalty. The env also uses `over_cap` to hard-clip irrigation once the cap is hit.
"""

from __future__ import annotations


class SeasonalCapConstrainer:
    """Seasonal irrigation cap as an explicit constraint value."""

    def __init__(self, config):
        self.cap = config.max_irr_season

    def constraint(self, cum_irr: float) -> dict:
        return {
            "cap": self.cap,
            "cum_irr": float(cum_irr),
            "remaining": float(max(0.0, self.cap - cum_irr)),
            "over_cap": bool(cum_irr >= self.cap),
        }
