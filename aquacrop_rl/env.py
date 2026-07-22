"""AquaCropEnv — the Gymnasium environment.

One episode == one growing season on 1 ha, one crop, one soil. Holds a single AquaCropModel and drives
it in `cadence_days` chunks with the native stepping API. The agent acts every `cadence_days`; between
decisions AquaCrop applies the current setting (SMT thresholds or a fixed depth) itself.

STEPPING CONTRACT (pinned in scripts/spike_stepping.py, aquacrop 3.1.0):
  - init:      run_model(num_steps=1, initialize_model=True)
  - resume:    run_model(num_steps=cadence, initialize_model=False)   # initialize_model MUST be False
  - finished:  model._clock_struct.model_is_finished
  - cum irr:   sum of water_flux[:, IRRDAY_COL] up to the current step

IRRIGATION LIMITS are owned by AquaCrop, not by us. IrrigationManagement.MaxIrrSeason (mm/season)
and .MaxIrr (mm/event) are enforced natively, every simulated day, and bind EXACTLY. We previously
zeroed the irrigation setting in step() when cum_irr crossed the cap, but that check only ran at
decision boundaries, so a cadence-day chunk could overshoot freely (measured: 11/11 eval years over
a 200 mm cap, up to 237 mm). Passing the limits at construction fixes this at the source.

Delegates to swappable strategy objects: observer / implementer / rewarder / constrainer / scenario.
See RL_ENVIRONMENT_PLAN.md § Architecture.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from aquacrop import AquaCropModel, Soil, Crop, InitialWaterContent, IrrigationManagement

from .configs import EnvConfig, KIMBERLY_MAIZE
from .constrainers import SeasonalCapConstrainer
from .implementers import make_implementer
from .observers import DefaultObserver, ObsContext
from .rewarders import make_rewarder
from .scenario import WeatherYearSampler
from .soils import make_soil

IRRDAY_COL = 6  # index of IrrDay in model._outputs.water_flux (see spike/get_water_flux columns)


class AquaCropEnv(gym.Env):
    """Within-season irrigation MDP over AquaCrop-OSPy."""

    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig = KIMBERLY_MAIZE, *, observer=None, implementer=None,
                 rewarder=None, constrainer=None, sampler=None, eval_mode: bool = False):
        super().__init__()
        self.config = config
        self.implementer = implementer or make_implementer(config)
        self.observer = observer or DefaultObserver()
        self.rewarder = rewarder or make_rewarder(config)
        self.constrainer = constrainer or SeasonalCapConstrainer(config)
        self.sampler = sampler or WeatherYearSampler(config, eval_mode=eval_mode)

        self.action_space = self.implementer.action_space
        self.observation_space = self.observer.observation_space

        self.model = None
        self.scenario = None
        self.cum_irr = 0.0

    # ------------------------------------------------------------------ helpers
    def _build_model(self, scenario):
        irr = IrrigationManagement(
            irrigation_method=self.implementer.irrigation_method,
            # native limits: enforced daily by AquaCrop, bind exactly (see module docstring)
            MaxIrrSeason=self.config.max_irr_season,
            MaxIrr=self.config.max_irr_event,
            **self.implementer.initial_kwargs(),
        )
        return AquaCropModel(
            scenario.sim_start, scenario.sim_end, scenario.weather_df,
            make_soil(self.config.soil_type),
            Crop(self.config.crop_name, planting_date=self.config.planting_date),
            InitialWaterContent(value=[self.config.init_wc]),
            irrigation_management=irr,
        )

    def _cum_irr(self):
        tsc = self.model._clock_struct.time_step_counter
        wf = self.model._outputs.water_flux
        # ndarray mid-season; AquaCrop converts it to a DataFrame at termination
        col = wf["IrrDay"].to_numpy() if hasattr(wf, "columns") else wf[:, IRRDAY_COL]
        return float(np.nansum(col[:tsc]))

    def _obs(self):
        ctx = ObsContext(
            step=min(self.model._clock_struct.time_step_counter, len(self.scenario.precip)),
            season_len=len(self.scenario.precip),
            precip=self.scenario.precip, eto=self.scenario.eto,
            cum_irr=self.cum_irr, cap=self.config.max_irr_season,
            cadence=self.config.cadence_days, forecast_lead=self.config.forecast_lead,
            forecast_noise=self.config.forecast_noise, rng=self._rng,
        )
        return self.observer.observe(self.model, ctx)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._rng = np.random.default_rng(seed)
        self.scenario = self.sampler.sample(self._rng)
        self.model = self._build_model(self.scenario)
        self.model.run_model(num_steps=1, initialize_model=True)  # init + day 0
        self.cum_irr = self._cum_irr()
        self._charged_irr = 0.0  # mm already charged to the reward (day-0 irr is billed on step 1)
        return self._obs(), {"year": self.scenario.year}

    def step(self, action):
        # the seasonal/event caps are enforced natively by AquaCrop (MaxIrrSeason/MaxIrr, set in
        # _build_model), so the decision is applied unclipped here
        self.implementer.apply(self.model, action)
        self.model.run_model(num_steps=self.config.cadence_days,
                             till_termination=False, initialize_model=False)
        self.cum_irr = self._cum_irr()
        terminated = bool(self.model._clock_struct.model_is_finished)
        truncated = False

        # irrigation applied during this step (for dense rewards); sums to season_mm over the episode
        step_irr = self.cum_irr - self._charged_irr
        self._charged_irr = self.cum_irr
        reward = self.rewarder.reward(self.model, terminated, self.cum_irr, step_irr)
        obs = self._obs()

        info = {"cum_irr": self.cum_irr, **self.constrainer.constraint(self.cum_irr)}
        if terminated:
            r = self.model.get_simulation_results().iloc[0]
            yld = float(r["Dry yield (tonne/ha)"])
            season_mm = float(r["Seasonal irrigation (mm)"])
            profit = self.config.crop_price * yld - self.config.irr_cost * season_mm - self.config.fixed_cost
            info.update({
                "year": self.scenario.year, "yield": yld, "season_mm": season_mm,
                "profit": profit, "wue": (yld / season_mm if season_mm > 1e-6 else float("nan")),
            })
        return obs, reward, terminated, truncated, info
