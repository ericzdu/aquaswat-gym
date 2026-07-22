"""Field Soil Water Content, Rain & Irrigation — the AgWeatherNet "checkbook" chart.

Runs one AquaCrop season day-by-day for a chosen policy and renders the classic soil-water
band chart: the root-zone water balance (Full / First Stress / Empty-Dead bands) with the actual
Soil Water line weaving through it, plus per-day irrigation (green squares) and rain (blue squares).

Semantic mapping (all per simulated day, root-zone depth-weighted over the growing root):
    Empty/Dead  = theta_wp * Zroot           wilting-point water held in the current root zone
    Full        = theta_fc * Zroot           field-capacity water in the root zone
    First Stress= Full - MAD * TAW           readily-available-water threshold (MAD default 0.5)
    Soil Water  = Full - Dr                  actual root-zone water (Dr = ic.depletion)
Bands rise then plateau because the root zone deepens to maturity — exactly the reference shape.

Daily Dr/TAW are NOT persisted to model._outputs; they live only on model._init_cond, so we step
the season at cadence_days=1 and snapshot state each day (see scripts/spike_stepping.py contract).

Usage:
    uv run python scripts/plot_soil_water.py --scenario default --policy optimized_smt --year 2012
    uv run python scripts/plot_soil_water.py --policy rainfed --year 2012 --units mm
    uv run python scripts/plot_soil_water.py --policy fixed --smt 60,60,40,20 --year 2014
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write a PNG
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from aquacrop_rl import AquaCropEnv, EnvConfig
from aquacrop_rl.scenario import WeatherYearSampler

SCENARIOS = {
    "default": {},                          # real Kimberly weather, ~uncapped
    "capped": {"max_irr_season": 200.0},     # water-right style cap (well-watered needs ~380mm)
    "zero_rain": {"include_rain": False},   # irrigation is the only water source
    "severe_cap": {"max_irr_season": 100.0},
    "moderate_cap": {"max_irr_season": 300.0},
    "cheap_water": {"irr_cost": 0.5},
    "dear_water": {"irr_cost": 2.0},
    "capped_dear": {"max_irr_season": 200.0, "irr_cost": 2.0},
}
MM_PER_IN = 25.4

# Reference AgWeatherNet palette
C_FULL = "#b9b100"        # olive/dark-yellow  — Full (field capacity)
C_STRESS = "#8b1a1a"      # dark red           — First Stress (RAW threshold)
C_EMPTY = "#4d3b26"       # brown              — Empty/Dead (wilting point)
C_SOIL = "#7ec4e0"        # light blue         — actual Soil Water
C_IRR = "#4caf2f"         # green              — irrigation events
C_RAIN = "#1f2f8f"        # navy blue          — rain events
FILL_FULL = "#f3f2cf"     # pale yellow  (Stress→Full)
FILL_STRESS = "#e2ead2"   # pale green   (Empty→Stress)
FILL_EMPTY = "#cfc6b6"    # tan          (0→Empty)
PAGE_BG = "#ececec"


def smt_to_action(smt) -> np.ndarray:
    """Map SMT thresholds (%TAW, 0-100) to the env's [-1,1] action (mirrors experiment.py)."""
    return np.asarray(smt, dtype=np.float32) / 50.0 - 1.0


def rootzone_water(profile: pd.DataFrame, z_root: float) -> tuple[float, float]:
    """Depth-weighted field-capacity and wilting-point water (mm) over depth 0..z_root.

    Integrates theta_fc / theta_wp compartment by compartment, taking a partial slice of the
    compartment the root front sits in. Reduces to theta * z_root for a homogeneous profile.
    """
    dz = profile["dz"].to_numpy(dtype=float)
    th_fc = profile["th_fc"].to_numpy(dtype=float)
    th_wp = profile["th_wp"].to_numpy(dtype=float)
    remaining = float(z_root)
    fc = wp = 0.0
    for i in range(len(dz)):
        if remaining <= 1e-9:
            break
        seg = min(dz[i], remaining)
        fc += th_fc[i] * seg
        wp += th_wp[i] * seg
        remaining -= seg
    return fc * 1000.0, wp * 1000.0  # m of water -> mm


def run_season(config: EnvConfig, year: int, policy_fn, seed: int = 0) -> pd.DataFrame:
    """Step one season at daily cadence, snapshotting the root-zone water balance each day."""
    daily = config.evolve(cadence_days=1)
    env = AquaCropEnv(daily, sampler=WeatherYearSampler(daily, years=[year]))
    obs, _ = env.reset(seed=seed)
    profile = env.model._param_struct.Soil.profile
    precip = env.scenario.precip
    start = pd.Timestamp(env.scenario.sim_start.replace("/", "-"))

    rows = []
    prev_cum = 0.0

    def snap(day: int, irr_mm: float):
        ic = env.model._init_cond
        full, empty = rootzone_water(profile, float(ic.z_root))
        taw = float(ic.taw)
        dr = float(ic.depletion)
        rows.append({
            "date": start + pd.Timedelta(days=day),
            "full": full, "empty": empty, "taw": taw,
            "soil_water": full - dr,
            "irr_mm": irr_mm,
            "rain_mm": float(precip[day]) if day < len(precip) else 0.0,
        })

    snap(0, env.cum_irr - prev_cum)  # day 0 (ran during reset with the initial SMT)
    prev_cum = env.cum_irr

    day = 0
    terminated = False
    while not terminated:
        obs, _, terminated, _, _ = env.step(policy_fn(obs))
        day += 1
        irr_today = env.cum_irr - prev_cum
        prev_cum = env.cum_irr
        snap(day, irr_today)

    return pd.DataFrame(rows)


def plot_checkbook(df: pd.DataFrame, *, title: str, units: str, mad: float, out: Path) -> None:
    """Render the AgWeatherNet-style band chart from a daily-trajectory DataFrame."""
    scale = 1.0 if units == "mm" else 1.0 / MM_PER_IN
    ylabel = "Inches" if units == "in" else "mm"

    dates = df["date"].to_numpy()
    full = df["full"].to_numpy() * scale
    empty = df["empty"].to_numpy() * scale
    stress = (df["full"] - mad * df["taw"]).to_numpy() * scale
    soil = df["soil_water"].to_numpy() * scale

    fig, ax = plt.subplots(figsize=(12, 6.5))
    fig.patch.set_facecolor(PAGE_BG)
    ax.set_facecolor("white")

    # stacked shaded bands (bottom -> top): 0→Empty, Empty→Stress, Stress→Full
    ax.fill_between(dates, 0, empty, color=FILL_EMPTY, zorder=0)
    ax.fill_between(dates, empty, stress, color=FILL_STRESS, zorder=0)
    ax.fill_between(dates, stress, full, color=FILL_FULL, zorder=0)

    # band boundary lines
    ax.plot(dates, full, color=C_FULL, lw=2.0, zorder=3, label="Full")
    ax.plot(dates, stress, color=C_STRESS, lw=2.0, zorder=3, label="First Stress")
    ax.plot(dates, empty, color=C_EMPTY, lw=2.0, zorder=3, label="Empty/Dead")
    # actual soil water
    ax.plot(dates, soil, color=C_SOIL, lw=1.6, zorder=4, label="Soil Water")

    # event markers, plotted at y = event depth (like the reference)
    irr = df[df["irr_mm"] > 1e-6]
    rain = df[df["rain_mm"] > 1e-6]
    ax.scatter(irr["date"], irr["irr_mm"] * scale, marker="s", s=34, facecolors="none",
               edgecolors=C_IRR, linewidths=1.4, zorder=5, label="Irrigation")
    ax.scatter(rain["date"], rain["rain_mm"] * scale, marker="s", s=30, color=C_RAIN,
               zorder=5, label="Rain")

    ax.set_title("Field Soil Water Content, Rain & Irrigation",
                 fontsize=14, family="monospace", pad=12)
    ax.set_ylabel(ylabel, fontsize=12, family="monospace")
    ax.set_ylim(0, float(np.nanmax(full)) * 1.12)
    ax.set_xlim(dates[0], dates[-1])
    ax.margins(x=0)
    ax.grid(True, color="#d9d9d9", lw=0.6, zorder=1)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=17))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    for spine in ax.spines.values():
        spine.set_color("#888888")

    # bottom legend in reference order
    handles = [
        Line2D([], [], color=C_FULL, lw=2, label="Full"),
        Line2D([], [], color=C_SOIL, lw=2, label="Soil Water"),
        Line2D([], [], color=C_STRESS, lw=2, label="First Stress"),
        Line2D([], [], color=C_EMPTY, lw=2, label="Empty/Dead"),
        Patch(facecolor="none", edgecolor=C_IRR, label="Irrigation"),
        Patch(facecolor=C_RAIN, edgecolor=C_RAIN, label="Rain"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              ncol=6, frameon=False, prop={"family": "monospace"})

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=PAGE_BG)
    plt.close(fig)


# Policy -> plot subfolder, so SMT and RL schedules land in separate directories.
POLICY_SUBDIR = {"fixed_smt": "smt", "optimized_smt": "smt", "ppo": "rl"}


def build_policy(policy: str, scenario: str, smt_arg: str | None, results_dir: Path,
                 models_dir: Path, cadence: int = 7):
    """Return a policy_fn(obs)->action and a human label."""
    if policy == "rainfed":
        a = smt_to_action([0, 0, 0, 0])
        return (lambda obs: a), "rainfed"
    if policy in ("fixed_smt", "optimized_smt"):
        path = results_dir / f"{scenario}.json"
        if not path.exists():
            raise SystemExit(
                f"{path} not found. Tuned thresholds are site-specific — re-run the experiment on the\n"
                f"current (Kimberly) config first:  uv run python scripts/experiment.py --scenario {scenario}"
            )
        js = json.loads(path.read_text())
        if js.get("site") != "kimberly":
            raise SystemExit(
                f"{path} was produced on a different site ('{js.get('site', 'champion/unknown')}').\n"
                "Its SMT thresholds do not transfer — re-run scripts/experiment.py on the current config."
            )
        key = "fixed_smt_thresholds" if policy == "fixed_smt" else "optimized_smt_thresholds"
        # Older JSONs only have per-scenario optimized thresholds; fall back for fixed_smt.
        if key not in js and policy == "fixed_smt":
            default_js = results_dir / "default.json"
            if not default_js.exists():
                raise SystemExit(f"{path} has no fixed_smt_thresholds; run "
                                 "`--backfill-fixed-smt` or point at results/grid/default.json")
            smt = json.loads(default_js.read_text())["optimized_smt_thresholds"]
        else:
            smt = js[key]
        a = smt_to_action(smt)
        return (lambda obs: a), f"{policy} {list(np.round(smt, 1))}"
    if policy == "fixed":
        if not smt_arg:
            raise SystemExit("--policy fixed requires --smt a,b,c,d (%TAW, 0-100)")
        smt = [float(x) for x in smt_arg.split(",")]
        a = smt_to_action(smt)
        return (lambda obs: a), f"fixed SMT {smt}"
    if policy == "ppo":
        from stable_baselines3 import PPO
        path = models_dir / f"{scenario}_ppo"
        if not (path.with_suffix(".zip").exists() or path.exists()):
            raise SystemExit(
                f"{path}.zip not found. Train the models first:\n"
                f"  uv run python scripts/train_ppo_models.py --scenario {scenario}"
            )
        model = PPO.load(str(path))
        # The env is stepped daily here (to snapshot soil water each day), but the policy was TRAINED
        # to decide every `cadence` days — so re-decide only every `cadence`-th day and hold the
        # thresholds in between, reproducing the evaluated 7-day decision schedule.
        state = {"n": 0, "action": None}

        def policy_fn(obs):
            if state["n"] % cadence == 0:
                state["action"] = model.predict(obs, deterministic=True)[0]
            state["n"] += 1
            return state["action"]

        return policy_fn, "PPO (learned, forecast-adaptive)"
    raise SystemExit(f"unknown policy {policy!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", default="default", choices=list(SCENARIOS))
    ap.add_argument("--policy", default="optimized_smt",
                    choices=["rainfed", "fixed_smt", "optimized_smt", "fixed", "ppo"])
    ap.add_argument("--smt", default=None, help="4 thresholds a,b,c,d for --policy fixed")
    ap.add_argument("--year", type=int, default=2012)
    ap.add_argument("--units", default="in", choices=["in", "mm"])
    ap.add_argument("--mad", type=float, default=0.5, help="depletion fraction for First Stress line")
    ap.add_argument("--results", default="results/grid")
    ap.add_argument("--models", default="results/grid/models",
                    help="dir with saved PPO models ({scenario}_ppo.zip) for --policy ppo")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    results_dir = Path(args.results)
    models_dir = Path(args.models)
    config = EnvConfig().evolve(**SCENARIOS[args.scenario])
    policy_fn, label = build_policy(args.policy, args.scenario, args.smt, results_dir,
                                    models_dir, cadence=config.cadence_days)

    df = run_season(config, args.year, policy_fn)

    total_irr = df["irr_mm"].sum()
    total_rain = df["rain_mm"].sum()
    print(f"{args.scenario} / {label} / {args.year}: "
          f"{len(df)} days, irrigation {total_irr:.0f} mm, rain {total_rain:.0f} mm, "
          f"final soil water {df['soil_water'].iloc[-1]:.0f} mm")

    # SMT and RL schedules go to separate subfolders (results/grid/plots/smt, .../rl)
    out = Path(args.out) if args.out else \
        results_dir / "plots" / POLICY_SUBDIR.get(args.policy, "") / \
        f"{args.scenario}_{args.policy}_{args.year}.png"
    plot_checkbook(df, title=label, units=args.units, mad=args.mad, out=out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
