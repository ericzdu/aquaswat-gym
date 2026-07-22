"""Scenario configs — the study-site (Kimberly, Idaho) config.

An EnvConfig bundles everything that defines a scenario: crop, soil, planting/season window,
decision cadence, per-event and seasonal irrigation limits, initial water content, prices/costs,
and the action/observation knobs. Kept as a dataclass so scenarios are data, not code.

SITE: Kimberly, Idaho — real observed weather from USBR AgriMet station TWFI, 2003-2025
(23 seasons; observed reference ET does not exist before 2003). Fetched by
scripts/fetch_kimberly_weather.py. This replaces AquaCrop's bundled champion_climate.txt
(Champion, Nebraska) demo series, which is a different site ~1500 km away and far wetter.

WHY THE SITE MATTERS: Kimberly's median season gets 93 mm of rain against 869 mm ETo — its median
season is drier than Champion's worst drought on record (2012, 70 mm). On the eval years irrigation
buys ~3.3 t/ha (rainfed ~10.03 vs ~13.37 well-watered, ~372 mm), versus ~1.5 t/ha at Champion where
rainfed nearly sufficed. Crucially rain is still real and variable (46-185 mm), so a weather forecast
carries information. That combination is what the old synthetic `zero_rain` regime could never
provide: zeroing precip also zeroed the forecast observation dims (measured: exactly zero variance on
`recent_P` and `fcst_P`), deleting the very signal a forecast-adaptive policy is supposed to exploit.
Real scarcity beats fabricated scarcity — `zero_rain` is retired.

DO NOT over-claim on profit SIGN: at the real NASS price below, rainfed is comfortably profitable on
the eval years. Whether rainfed is actually unprofitable at Kimberly turns on `fixed_cost`, which is
still an unverified placeholder (see below) — so lead with irrigation's *marginal* value (robust,
because fixed_cost cancels in a difference), never with the profit sign.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
KIMBERLY_WEATHER = str(_REPO_ROOT / "data" / "weather" / "kimberly_twfi_2003_2025.txt")

# Stratified train/eval split over the 23 real seasons, balanced across rainfall terciles
# (dry <=78mm / normal / wet >=101mm) so neither set is climate-skewed. Regenerate with:
#     uv run python scripts/make_split.py
# Balance check: train rain median 93 mm vs eval 91 mm, Mann-Whitney p=0.95.
# (A chronological 2003-18/2019-25 split would leave eval dry-skewed: median 73 mm, 4 dry/1/2 wet.)
KIMBERLY_TRAIN_YEARS = (2003, 2004, 2005, 2007, 2008, 2009, 2010, 2011,
                        2013, 2014, 2015, 2018, 2020, 2024, 2025)
KIMBERLY_EVAL_YEARS = (2006, 2012, 2016, 2017, 2019, 2021, 2022, 2023)  # 3 dry / 2 normal / 3 wet


@dataclass(frozen=True)
class EnvConfig:
    # --- field / crop / soil ---
    crop_name: str = "Maize"
    # Kimberly's mapped soil is Portneuf silt loam (the NWISRL benchmark series). "Portneuf" builds
    # the real 3-layer profile from USDA-NRCS SSURGO horizon data — see aquacrop_rl/soils.py.
    # AquaCrop's built-in "SiltLoam" is available as a single-layer approximation: it matches the
    # topsoil (0.33/0.13 vs the real 0.343/0.139) but overstates subsoil wilting point (0.13 vs
    # 0.086), hiding ~45 mm/m of plant-available water.
    soil_type: str = "Portneuf"
    planting_date: str = "05/01"            # MM/DD
    season_start: str = "05/01"             # MM/DD sim window within a sampled year
    season_end: str = "10/30"               # MM/DD; bounds episode length (post-harvest days trimmed)
    init_wc: str = "FC"                     # InitialWaterContent value keyword
    weather_path: str | None = KIMBERLY_WEATHER  # None -> AquaCrop's champion_climate.txt demo

    # --- decision process ---
    cadence_days: int = 7                   # agent acts every N days (reference default 7)
    action_set: str = "smt4"               # "smt4" (primary) | "depth" (knob)
    max_irr_event: float = 25.0             # mm per day cap (depth action / SMT refill clip)
    max_irr_season: float = 10_000.0        # mm seasonal cap (≈uncapped by default)

    # --- economics ---
    # crop_price is applied to AquaCrop's "Dry yield (tonne/ha)", which is DRY MATTER (0% moisture).
    # Corn is *marketed* by the bushel, defined as 56 lb at 15.5% moisture, so a $/bu quote must be
    # converted onto a dry-matter basis or revenue is understated by ~18%:
    #     1 bu   = 25.4012 kg @ 15.5% moisture = 21.464 kg dry matter
    #     1 t DM = 1000 / 21.464 = 46.59 bu
    #     $5.55/bu x 46.59 bu/t = $258.6 / t dry matter
    # $5.55/bu = Idaho corn-for-grain price received, USDA NASS 2025 State Agriculture Overview
    # (nass.usda.gov/Quick_Stats/Ag_Overview/stateOverview.php?state=IDAHO; same table reports the
    # Idaho state-average yield as 209 bu/ac). A single fixed real price is used deliberately rather
    # than a per-year price series: letting price co-vary with year would confound weather-adaptivity
    # (the thing under test) with price adaptivity.
    crop_price: float = 258.6               # $ / tonne DRY MATTER  [NASS ID 2025, $5.55/bu]
    # !! NOT YET VERIFIED AGAINST A REAL SOURCE — carried over from the reference gym. The U. of
    # Idaho Magic Valley field-corn enterprise budget (the right source for Twin Falls County) is
    # published as a zip archive that blocks automated download. Until it is ingested, treat any
    # absolute profit number as provisional; policy *rankings* are far less sensitive to these two.
    irr_cost: float = 1.0                   # $ / ha-mm      [PLACEHOLDER ~ $10/ac-in ~= $0.97/ha-mm]
    fixed_cost: float = 1728.0              # $ / ha / season [PLACEHOLDER ~ $700/ac]

    # --- reward ---
    dense_water_cost: bool = False          # True -> DenseProfitRewarder: charge water per step (same
                                            # episode total, but immediate credit for the water term).
                                            # Only affects a LEARNING policy (PPO); eval reads profit
                                            # from info, so the SMT-vs-PPO comparison stays fair.

    # --- observation ---
    forecast_lead: int = 7                  # days of (noisy) near-term weather in the obs
    forecast_noise: float = 0.2             # multiplicative noise stdev on the forecast window

    # --- scenario sampling ---
    include_rain: bool = True               # False -> zero precip. Retired: it also zeroes the
                                            # forecast obs dims, deleting the signal under test.
                                            # Kept only so old runs remain reproducible.
    train_years: tuple[int, ...] = field(default_factory=lambda: KIMBERLY_TRAIN_YEARS)
    eval_years: tuple[int, ...] = field(default_factory=lambda: KIMBERLY_EVAL_YEARS)

    def evolve(self, **kw) -> "EnvConfig":
        """Return a copy with overrides — for building a scenario grid."""
        return replace(self, **kw)


# The study site: Kimberly, Idaho maize on Portneuf silt loam, real AgriMet weather.
KIMBERLY_MAIZE = EnvConfig()

# Back-compat alias. The old Champion, Nebraska demo config, for reproducing pre-2026-07-16 results.
NEBRASKA_MAIZE = EnvConfig(
    soil_type="SiltClayLoam",
    weather_path=None,                       # -> champion_climate.txt
    crop_price=180.0,
    train_years=tuple(range(1982, 2008)),
    eval_years=tuple(range(2008, 2019)),
)
