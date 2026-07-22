"""Site soils — the real Portneuf silt loam at Kimberly, Idaho.

Kimberly's mapped soil is the **Portneuf silt loam**, benchmark series of the USDA-ARS Northwest
Irrigation & Water Quality Research Lab. We parameterise it from real SSURGO horizon data rather than
reaching for AquaCrop's generic `SiltLoam`, which materially misstates the subsoil (see below).

SOURCE: USDA-NRCS SSURGO via Soil Data Access (sdmdataaccess.sc.egov.usda.gov), component
`Portneuf`, survey area `ID702`, table `chorizon` representative values:

    hz    depth(cm)  wthirdbar_r  wfifteenbar_r  dbthirdbar_r  awc_r  ksat_r(um/s)  silt%  clay%
    Ap      0-23        26.4          10.7           1.30       0.20      9.00       69.3   17.0
    Bk     23-33        26.4          10.7           1.30       0.20      9.00       69.3   17.0
    Bkq1   33-69        21.8           6.2           1.38       0.18      2.82       69.3    9.5
    Bkq2   69-107       21.8           6.2           1.38       0.18      2.82       69.3    9.5
    C     107-163       19.8           4.7           1.30       0.20     28.23       69.9    8.5

UNIT CONVERSIONS (easy to get wrong):
  - `wthirdbar_r`/`wfifteenbar_r` are **gravimetric** (% by weight); AquaCrop wants **volumetric**:
        theta_v = (theta_gravimetric / 100) * bulk_density
    Cross-check: Ap -> 0.343 - 0.139 = 0.204 vs SSURGO's own awc_r of 0.20. Agrees.
  - `ksat_r` is um/s; AquaCrop wants mm/day: * 86.4
  - Saturation isn't in SSURGO; estimated as porosity from bulk density at a 2.65 g/cm3 particle
    density: th_s = 1 - db/2.65.

!! WHY A SINGLE LAYER, NOT THE REAL 3-HORIZON PROFILE !!
AquaCrop-OSPy 3.1.0 cannot be trusted with multi-layer soils. Verified: three custom layers with
*byte-identical* properties still collapse root growth to Crop.Zmin (0.3 m) and yield 0.00 t/ha,
while the same soil as one layer roots to 2.30 m and yields 11.09 t/ha. Mechanism: AquaCropModel
rescales the compartment `dz` at init (e.g. a 1.2 m profile is stretched to 2.4 m, dz 0.1 -> 0.3 at
depth) but does **not** remap the `Layer` column, which `Soil.add_layer` assigned against the
*original* dz. Intended 0.3/0.8/0.5 m layers silently become 0.3/0.9/1.2 m, and in
`solution/root_development.py` the starting-layer loop (`while round(Zsoil,2) <= Crop.Zmin`) then
mis-selects the horizon and root expansion degenerates. Rather than depend on that, we collapse the
real profile to one equivalent layer.

AGGREGATION: depth-weighted arithmetic means of th_wp/th_fc/th_s over the 1.6 m described pedon; Ksat
uses the **harmonic** mean, which is the correct averaging for vertical flow through layers in series
(the slow Bkq horizon should dominate, and an arithmetic mean would wrongly let the fast C horizon
hide it). Resulting AWC 0.207 preserves SSURGO's reported ~0.20.

The series is "deep and very deep" and taxonomically **Durinodic** Xeric Haplocalcid — durinodes are
weakly-cemented nodules, NOT a continuous root-restricting duripan — so no `z_res` restriction is
imposed and penetrability stays 100%.
"""

from __future__ import annotations

from aquacrop import Soil

PARTICLE_DENSITY = 2.65  # g/cm3, standard mineral-soil assumption for porosity
PROFILE_DEPTH = 1.6      # m, the SSURGO-described pedon depth (to 163 cm)

# (label, thickness_m, gravimetric_fc_%, gravimetric_wp_%, bulk_density, ksat_um_s)
# Adjacent horizons with identical SSURGO values merged: Ap+Bk, Bkq1+Bkq2.
PORTNEUF_HORIZONS = [
    ("Ap+Bk",     0.3, 26.4, 10.7, 1.30, 9.00),
    ("Bkq1+Bkq2", 0.8, 21.8, 6.2, 1.38, 2.82),
    ("C",         0.5, 19.8, 4.7, 1.30, 28.23),
]


def _theta_v(gravimetric_pct: float, bulk_density: float) -> float:
    return gravimetric_pct / 100.0 * bulk_density


def _porosity(bulk_density: float) -> float:
    return 1.0 - bulk_density / PARTICLE_DENSITY


def _ksat_mm_day(ksat_um_s: float) -> float:
    return ksat_um_s * 86.4


def portneuf_properties() -> dict:
    """Depth-weighted single-layer equivalent of the real Portneuf profile."""
    total = sum(h[1] for h in PORTNEUF_HORIZONS)
    wp = sum(h[1] * _theta_v(h[3], h[4]) for h in PORTNEUF_HORIZONS) / total
    fc = sum(h[1] * _theta_v(h[2], h[4]) for h in PORTNEUF_HORIZONS) / total
    s = sum(h[1] * _porosity(h[4]) for h in PORTNEUF_HORIZONS) / total
    # harmonic mean: correct for vertical flow through layers in series
    ksat = total / sum(h[1] / _ksat_mm_day(h[5]) for h in PORTNEUF_HORIZONS)
    return {"th_wp": round(wp, 3), "th_fc": round(fc, 3), "th_s": round(s, 3),
            "Ksat": round(ksat, 1)}


def portneuf_silt_loam(dz: float = 0.1) -> Soil:
    """Build the Portneuf silt loam as a single equivalent layer (see module docstring)."""
    p = portneuf_properties()
    n = int(round(PROFILE_DEPTH / dz))
    soil = Soil("custom", dz=[dz] * n)
    soil.add_layer(thickness=PROFILE_DEPTH, thWP=p["th_wp"], thFC=p["th_fc"],
                   thS=p["th_s"], Ksat=p["Ksat"], penetrability=100)
    return soil


def make_soil(soil_type: str) -> Soil:
    """Resolve a config `soil_type` to a Soil. 'Portneuf' -> the real site profile."""
    if soil_type == "Portneuf":
        return portneuf_silt_loam()
    return Soil(soil_type)
