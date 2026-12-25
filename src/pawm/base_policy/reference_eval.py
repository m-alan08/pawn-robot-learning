"""The episode loop these policies were originally evaluated with, kept verbatim. It knows
nothing about the rest of this package, so nominal rollouts can be checked against it.
Origin: see PROVENANCE.md."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from pawm.base_policy.normalizer import GoalObservationNormalizer

PolicyFunction = Callable[[np.ndarray], np.ndarray]


@dataclass
class EpisodeOutcome:
    seed: int
    success: float
    episode_return: float
    final_distance: float


def run_episode(
    env: gym.Env,
    policy: PolicyFunction,
    normalizer: GoalObservationNormalizer,
    seed: int,
) -> EpisodeOutcome:
    observation, _ = env.reset(seed=seed)
    episode_return = 0.0
    info: dict = {}
    terminated = truncated = False
    while not (terminated or truncated):
        inputs = normalizer(observation["observation"], observation["desired_goal"])
        action = policy(inputs[None])[0]
        observation, reward, terminated, truncated, info = env.step(action)
        episode_return += float(reward)
    final_distance = float(
        np.linalg.norm(observation["achieved_goal"] - observation["desired_goal"])
    )
    return EpisodeOutcome(seed, float(info["is_success"]), episode_return, final_distance)
