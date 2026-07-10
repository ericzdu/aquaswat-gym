"""Implementers: action -> per-day irrigation depth(s) written to the live AquaCropModel.

Two encodings (config knob), both from the reference gym:

- SMT4Implementer (primary): action Box(4) in [-1,1] -> thresholds (a+1)*50 (% of TAW), one per growth
  stage. Each day: irrigate to refill clip(Depletion, 0, max_irr) if 1 - Depletion/TAW < smt[stage]/100.
- DepthImplementer (knob): action -> a fixed mm applied at the decision (continuous / discrete menu /
  binary on-off).

Both set the model's per-day depth field (current-API analog of the reference's
model.ParamStruct.IrrMngt.depth) before each run_model(num_steps=1) call. Exact field pinned by the
bring-up spike.
"""

from __future__ import annotations


class SMT4Implementer:
    """Soil-moisture-threshold (4 growth stages) irrigation. Primary encoding."""

    def apply_daily(self, model, action):
        raise NotImplementedError("Phase 1")


class DepthImplementer:
    """Direct depth (continuous / discrete / binary). The knob."""

    def apply_daily(self, model, action):
        raise NotImplementedError("Phase 1")
