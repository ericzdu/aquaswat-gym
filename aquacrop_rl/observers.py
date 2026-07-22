"""Observers: live AquaCropModel state (+ weather context) -> observation vector.

DefaultObserver returns a fixed 14-dim vector (reference's ~18-dim set, trimmed to what the current
API exposes cleanly):

  [ season_progress, root-zone depletion fraction, canopy cover, biomass(scaled), root depth(scaled),
    remaining seasonal water-budget fraction,
    recent precip sum, recent ETo sum, NOISY forecast precip sum, NOISY forecast ETo sum,
    growth-stage one-hot(4) ]

The noisy forecast is the signal a forecast-adaptive policy can exploit that a fixed heuristic cannot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from gymnasium import spaces

OBS_DIM = 14
# scale constants (rough maxima to keep obs ~O(1); not normalization, just conditioning)
_BIOMASS_SCALE = 2000.0
_ZROOT_SCALE = 2.5
_PRECIP_SCALE = 50.0
_ETO_SCALE = 50.0


@dataclass
class ObsContext:
    step: int                 # days since season start
    season_len: int           # total season days
    precip: np.ndarray        # full-season daily precip (mm), len == season_len
    eto: np.ndarray           # full-season daily ETo (mm)
    cum_irr: float            # cumulative irrigation applied so far (mm)
    cap: float                # seasonal irrigation cap (mm)
    cadence: int              # decision cadence (days) — recent window length
    forecast_lead: int        # forecast horizon (days)
    forecast_noise: float     # multiplicative noise stdev
    rng: np.random.Generator


class DefaultObserver:
    """14-dim reference-style observation set."""

    @property
    def observation_space(self):
        return spaces.Box(low=-5.0, high=5.0, shape=(OBS_DIM,), dtype=np.float32)

    def observe(self, model, ctx: ObsContext) -> np.ndarray:
        ic = model._init_cond
        taw = float(ic.taw) if ic.taw else 1e-9

        depletion_frac = float(ic.depletion) / taw
        cc = float(ic.canopy_cover)
        biomass = float(ic.biomass) / _BIOMASS_SCALE
        zroot = float(ic.z_root) / _ZROOT_SCALE
        budget_frac = np.clip(1.0 - ctx.cum_irr / max(ctx.cap, 1e-9), 0.0, 1.0)

        s, n = ctx.step, ctx.season_len
        lo = max(0, s - ctx.cadence)
        recent_p = float(ctx.precip[lo:s].sum()) / _PRECIP_SCALE
        recent_e = float(ctx.eto[lo:s].sum()) / _ETO_SCALE

        hi = min(n, s + ctx.forecast_lead)
        fp = float(ctx.precip[s:hi].sum())
        fe = float(ctx.eto[s:hi].sum())
        noise = 1.0 + ctx.rng.normal(0.0, ctx.forecast_noise, size=2)
        fp = max(0.0, fp * noise[0]) / _PRECIP_SCALE
        fe = max(0.0, fe * noise[1]) / _ETO_SCALE

        stage = int(getattr(ic, "growth_stage", 1) or 1)
        onehot = np.zeros(4, dtype=np.float32)
        onehot[int(np.clip(stage - 1, 0, 3))] = 1.0

        vec = np.array([
            s / max(n, 1), depletion_frac, cc, biomass, zroot, float(budget_frac),
            recent_p, recent_e, fp, fe,
        ], dtype=np.float32)
        return np.concatenate([vec, onehot]).astype(np.float32)
