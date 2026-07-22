"""aquacrop_rl — an RL environment for irrigation scheduling on AquaCrop-OSPy.

Public surface:
    AquaCropEnv        — gymnasium.Env wrapping one AquaCropModel season per episode.
    implementers       — action -> per-day irrigation depth(s) (SMT-4 or direct depth).
    observers          — live model state -> observation vector.
    rewarders          — model output -> scalar reward (profit / water productivity / ...).
    constrainers       — optional seasonal water-cap constraint values.
    scenario           — per-reset() weather-year sampler.
"""

from .configs import EnvConfig, NEBRASKA_MAIZE
from .env import AquaCropEnv

__all__ = ["AquaCropEnv", "EnvConfig", "NEBRASKA_MAIZE"]
