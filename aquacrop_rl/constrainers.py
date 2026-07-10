"""Constrainers (optional): model output -> constraint values in info, for constrained/safe RL.

Primary constraint: seasonal irrigation cap (max_irr_season). Report cumulative-vs-cap so a
constrained algorithm (e.g. Lagrangian PPO) can enforce a hard water budget instead of folding it
into a reward penalty.
"""

from __future__ import annotations


class SeasonalCapConstrainer:
    """Seasonal irrigation cap as an explicit constraint value."""

    def constraint(self, model):
        raise NotImplementedError("Phase 2 (optional)")
