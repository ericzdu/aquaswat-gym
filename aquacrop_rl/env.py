"""AquaCropEnv — the Gymnasium environment.

One episode == one growing season on 1 ha, one crop, one soil. Holds a single AquaCropModel and drives
it with the native day-by-day API (run_model(num_steps=1, till_termination=False)). No subprocess, no
monkey-patch, no pause/resume machinery — AquaCrop steps natively, so this is a plain wrapper.

Delegates to swappable strategy objects: observer / implementer / rewarder / constrainer / scenario.
See RL_ENVIRONMENT_PLAN.md § Architecture. NOTE: exact current-API attribute paths (per-day depth
field, init-cond/clock accessors) are pinned by scripts/spike_stepping.py before this is filled in.
"""

from __future__ import annotations


class AquaCropEnv:  # (gymnasium.Env) — base added once gymnasium is a dep
    """Within-season irrigation MDP over AquaCrop-OSPy.

    Args (planned): observer, implementer, rewarder, constrainer, scenario, config
    (crop/soil/planting_date/days_to_irr/max_irr/max_irr_season/costs).
    """

    def __init__(self, config, observer=None, implementer=None, rewarder=None,
                 constrainer=None, scenario=None):
        raise NotImplementedError("Phase 1 — see RL_ENVIRONMENT_PLAN.md")

    def reset(self, *, seed=None, options=None):
        """Sample a weather year (scenario), build+initialize a fresh AquaCropModel, return (obs, info)."""
        raise NotImplementedError

    def step(self, action):
        """Apply the decision via implementer, advance days_to_irr days, return
        (obs, reward, terminated, truncated, info). Reward is sparse at season end by default."""
        raise NotImplementedError
