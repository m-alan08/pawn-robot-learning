"""Collects transition datasets with a frozen SAC+HER policy or uniform random actions.

The policy sees only the observation and goal, never the dynamics or the delay queue. Optional
Gaussian exploration noise is added to its action and the sum is clipped, so the recorded
``commanded_action`` includes the noise. Episodes cycle through the listed checkpoints.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pawm.base_policy.checkpoint import deterministic_policy_function, load_policy
from pawm.base_policy.normalizer import FrozenNormalizer
from pawm.dataset import (
    NODE_FIELDS,
    PUSH_STEP_FIELDS,
    STEP_FIELDS,
    DatasetWriter,
    Episode,
    split_header,
)
from pawm.env import ACTION_DIM, ENV_ID, ShiftedDynamicsEnv, make_pawm_env
from pawm.envs.observation_layout import OBJECT, validate_layout
from pawm.paths import checkpoint_path
from pawm.provenance import collect_provenance
from pawm.splits import DEFAULT_SPLITS, ROOT, load_splits, rollout_rng
from pawm.state import joint_layout, read_physics

# (observation, desired goal, generator) -> commanded action, float32
Actor = Callable[[np.ndarray, np.ndarray, np.random.Generator], np.ndarray]
RANDOM_LIMITATION = (
    "Uniform random actions rarely move the object. This data tests the pipeline; it is not "
    "sufficient for learning manipulation dynamics."
)


class CollectionError(ValueError):
    pass


@dataclass(frozen=True)
class PolicyConfig:
    kind: str  # "sac_her" or "random"
    checkpoints: tuple[str, ...] = ()
    exploration_std: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("sac_her", "random"):
            raise CollectionError(f"policy kind must be sac_her or random, got {self.kind!r}")
        if (self.kind == "sac_her") != bool(self.checkpoints):
            raise CollectionError("sac_her needs checkpoints, and random takes none")
        if not 0 <= self.exploration_std <= 1:
            raise CollectionError("exploration_std must be between 0 and 1")
        if self.kind == "random" and self.exploration_std:
            raise CollectionError("random actions take no exploration_std")


@dataclass(frozen=True)
class CollectionConfig:
    name: str
    split: str
    episodes_per_config: int
    policy: PolicyConfig
    splits: str = str(DEFAULT_SPLITS.relative_to(ROOT))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CollectionConfig:
        required = {"name", "splits", "split", "episodes_per_config", "policy"}
        if set(raw) != required:
            raise CollectionError(f"collection config needs exactly {sorted(required)}")
        policy = dict(raw["policy"])
        unknown = set(policy) - {"kind", "checkpoints", "exploration_std"}
        if unknown or "kind" not in policy:
            raise CollectionError(f"policy needs a kind and has unknown keys {sorted(unknown)}")
        policy["checkpoints"] = tuple(policy.get("checkpoints", ()))
        return cls(**{**raw, "policy": PolicyConfig(**policy)})

    @classmethod
    def load(cls, path: str | Path) -> CollectionConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))


def random_actor(observation: np.ndarray, goal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, ACTION_DIM).astype(np.float32)


def sac_actor(checkpoint_id: str, exploration_std: float) -> tuple[Actor, dict[str, Any]]:
    """A hash-verified frozen policy; missing checkpoints raise, they are never substituted."""
    policy = load_policy(checkpoint_path(checkpoint_id))
    if policy.env_config.env_id != ENV_ID:
        raise CollectionError(f"{checkpoint_id} was trained on {policy.env_config.env_id}")
    function = deterministic_policy_function(policy.actor)
    normalizer = FrozenNormalizer(policy.normalizer)

    def act(observation: np.ndarray, goal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        action = function(normalizer(observation, goal)[None])[0]
        if exploration_std:
            noisy = action + exploration_std * rng.standard_normal(ACTION_DIM)
            action = np.clip(noisy, -1.0, 1.0)
        return np.asarray(action, dtype=np.float32)

    return act, {
        "checkpoint_id": checkpoint_id,
        "sha256": policy.sha256,
        "training_seed": policy.training_seed,
    }


def run_episode(
    env: ShiftedDynamicsEnv, actor: Actor, env_seed: int, rng: np.random.Generator,
    policy_index: int = 0,
) -> Episode:  # fmt: skip
    """With an environment that records contact vectors, the steps also hold those."""
    vectors = ("robot_force", "table_force", "robot_contact_point") if env.contacts.vectors else ()
    nodes: dict[str, list[Any]] = {n: [] for n in NODE_FIELDS}
    steps: dict[str, list[Any]] = {n: [] for n in (*STEP_FIELDS, *vectors)}

    def record_node(observation: dict[str, np.ndarray]) -> None:
        physics = read_physics(env.raw)
        for name in ("observation", "achieved_goal", "desired_goal"):
            nodes[name].append(np.array(observation[name], dtype=np.float64))
        nodes["qpos"].append(physics.qpos)
        nodes["qvel"].append(physics.qvel)
        nodes["qacc_warmstart"].append(physics.qacc_warmstart)
        nodes["delay_buffer"].append(env.delay.buffer())
        nodes["contact"].append(env.contacts.read(env.raw.data))

    observation, _ = env.reset(seed=env_seed)
    validate_layout(env.raw, observation["observation"], OBJECT)
    record_node(observation)
    terminated = truncated = False
    while not (terminated or truncated):
        command = actor(observation["observation"], observation["desired_goal"], rng)
        observation, reward, terminated, truncated, info = env.step(command)
        values = {
            "timestep": len(steps["timestep"]),
            "commanded_action": info["commanded_action"],
            "executed_action": info["executed_action"],
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "is_success": bool(info["is_success"]),
            "step_contact": info["step_contact"],
            **{n: info[n] for n in vectors},
        }
        for name, value in values.items():
            steps[name].append(value)
        record_node(observation)
    return Episode(
        env_seed,
        policy_index,
        {n: np.asarray(v, dtype=NODE_FIELDS[n][0]) for n, v in nodes.items()},
        {
            n: np.asarray(v, dtype={**STEP_FIELDS, **PUSH_STEP_FIELDS}[n][0])
            for n, v in steps.items()
        },
    )


def collect(
    config: CollectionConfig, out: str | Path, allow_heldout: bool = False
) -> dict[str, Any]:
    """Collect every configuration of one split into a new dataset; returns its manifest."""
    splits = load_splits(config.splits)
    split = splits[config.split]
    if split.name == "heldout" and not allow_heldout:
        raise CollectionError(
            "the heldout split is for final evaluation only; pass allow_heldout=True "
            "(--allow-heldout) once models and hyperparameters are fixed"
        )
    actors: list[Actor] = [random_actor]
    sources: list[dict[str, Any]] = []
    if config.policy.kind == "sac_her":
        loaded = [sac_actor(c, config.policy.exploration_std) for c in config.policy.checkpoints]
        actors, sources = [a for a, _ in loaded], [s for _, s in loaded]
    env = make_pawm_env()
    header = {
        "name": config.name,
        "collection_config": asdict(config),
        "split": split_header(split),
        "splits": {"file": config.splits, "version": splits.version, "digest": splits.digest},
        "seeds": {
            "env_seed_block": list(split.env_seed_block),
            "env_seed_allocation": split.seed_allocation,
            "rollout_seed": split.rollout_seed,
            "data_sampling_seed": split.data_sampling_seed,
        },
        "policy": {
            "kind": config.policy.kind,
            "exploration_std": config.policy.exploration_std,
            "sources": sources,
            "limitation": RANDOM_LIMITATION if config.policy.kind == "random" else None,
        },
        "joint_layout": joint_layout(env.raw.model),
        "provenance": collect_provenance(env, split.rollout_seed),
    }
    writer = DatasetWriter(Path(out), header)
    try:
        for index, entry in enumerate(split.configs):
            env.set_dynamics(entry.params)
            episodes = []
            for number, seed in enumerate(split.env_seeds(index, config.episodes_per_config)):
                policy_index = number % len(actors)
                rng = rollout_rng(split.rollout_seed, seed, policy_index)
                episodes.append(run_episode(env, actors[policy_index], seed, rng, policy_index))
            writer.add(
                {
                    "disturbance_id": entry.disturbance_id,
                    "group": entry.group,
                    "dynamics": entry.params.to_dict(),
                    "effective_sliding_friction": env.patch.effective_friction(),
                    "final_success_rate": float(
                        np.mean([e.steps["is_success"][-1] for e in episodes])
                    ),
                },
                episodes,
            )
        return writer.finish()
    except BaseException:
        writer.abort()
        raise
    finally:
        env.close()
