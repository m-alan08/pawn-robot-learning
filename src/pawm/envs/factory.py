"""Creates the Gymnasium-Robotics environment. Origin: see PROVENANCE.md."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import gymnasium_robotics

gym.register_envs(gymnasium_robotics)


@dataclass(frozen=True)
class EnvConfig:
    """Environment settings stored in a base-policy checkpoint (the subset used at
    evaluation time)."""

    env_id: str = "FetchReach-v4"
    max_episode_steps: int | None = None
    obs_clip: float = 200.0
    normalized_clip: float = 5.0
    normalizer_eps: float = 0.01


def make_env(
    env_config: EnvConfig,
    render_mode: str | None = None,
    render_width: int = 480,
    render_height: int = 480,
) -> gym.Env:
    kwargs: dict[str, Any] = {}
    if render_mode is not None:
        kwargs.update(render_mode=render_mode, width=render_width, height=render_height)
    if env_config.max_episode_steps is not None:
        kwargs["max_episode_steps"] = env_config.max_episode_steps
    return gym.make(env_config.env_id, **kwargs)
