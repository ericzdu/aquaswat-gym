"""Scenario configs — the reference's `nebraska_maize_config` analog.

A config bundles: crop, soil, planting_date, sim year, days_to_irr (cadence), max_irr (per event),
max_irr_season (cap), init water content, prices/costs, observation_set, action_set, forecast lead
time, train/eval year range. Keep as plain dicts/dataclasses so scenarios are data, not code.
"""

from __future__ import annotations

# Planned default (from aquacrop-gym, modernized): Nebraska maize, SiltClayLoam, plant 05/01,
# days_to_irr=7, max_irr=25 mm/event, cap 10_000 mm, crop_price=180, irr_cost=1, fixed=1728,
# action_set='smt4', observation_set='default'.
NEBRASKA_MAIZE: dict = {}  # filled in Phase 1
