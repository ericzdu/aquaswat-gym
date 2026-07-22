# ARCHIVED — invalid, do not cite

These results predate 2026-07-16 and are superseded on **every** axis:

- **Wrong site**: Champion, Nebraska (AquaCrop's bundled demo series), not the Kimberly, Idaho study
  site. Champion's median season gets 338 mm of rain vs Kimberly's 93 mm.
- **Wrong price**: `crop_price=180` $/t, a placeholder. The real NASS Idaho price on AquaCrop's
  dry-matter basis is $258.6/t — the old figure understated revenue ~44%.
- **Wrong soil**: `SiltClayLoam` rather than the site's real layered Portneuf silt loam.
- **Leaky cap**: the `capped_*` files violated their own 200 mm cap in 11/11 years (up to 237 mm)
  because `env.step()` only checked the cap at 7-day decision boundaries.
- **Invalid scenario**: `zero_rain_*` used `include_rain=False`, which also zeroes the forecast
  observation dims — deleting the signal the experiment claims to test.

Kept only for provenance. Reproduce with `aquacrop_rl.configs.NEBRASKA_MAIZE`.
