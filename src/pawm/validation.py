"""Checks a finished dataset against the benchmark's rules and against the simulator."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from pawm.dataset import read_manifest, read_shard
from pawm.dynamics import DynamicsParams
from pawm.env import DelayLine, ShiftedDynamicsEnv, apply_gain, make_pawm_env
from pawm.envs.observation_layout import OBJECT
from pawm.splits import Splits, load_splits
from pawm.state import PhysicsState, write_physics
from pawm.sustained import DESIGN, SustainedDesign, actuation, push_problems


def _episodes(a: dict[str, np.ndarray]) -> list[tuple[slice, slice]]:
    """(node rows, step rows) of each episode."""
    starts = np.concatenate([[0], np.cumsum(a["length"])]).tolist()
    return [
        (slice(low + k, high + k + 1), slice(low, high))
        for k, (low, high) in enumerate(pairwise(starts))
    ]


def expected_actions(
    commanded: np.ndarray, params: DynamicsParams
) -> tuple[np.ndarray, np.ndarray]:
    """Executed actions and delay buffers implied by one episode's commands."""
    line = DelayLine(params.action_delay_steps)
    executed, buffers = [], [line.buffer()]
    for command in commanded:
        executed.append(apply_gain(line.push(np.clip(command, -1.0, 1.0)), params.action_gain))
        buffers.append(line.buffer())
    return np.array(executed), np.array(buffers)


def _shard_problems(
    a: dict[str, np.ndarray], params: DynamicsParams, horizon: int, threshold: float
) -> list[str]:
    problems = []
    distance = np.linalg.norm(a["achieved_goal"] - a["desired_goal"], axis=1)
    for nodes, steps in _episodes(a):
        executed, buffers = expected_actions(a["commanded_action"][steps], params)
        after = distance[nodes][1:]
        last = np.zeros(steps.stop - steps.start, dtype=bool)
        last[-1] = True
        checks = {
            "episode length is not the horizon": len(last) == horizon,
            "truncation is not exactly at the last step": np.array_equal(
                a["truncated"][steps], last
            ),
            "an episode terminated": not a["terminated"][steps].any(),
            "executed actions do not follow from the commands, delay and gain": np.array_equal(
                a["executed_action"][steps], executed
            ),
            "delay buffers do not follow from the commands": np.array_equal(
                a["delay_buffer"][nodes], buffers
            ),
            "the goal changes within an episode": bool(
                np.all(a["desired_goal"][nodes] == a["desired_goal"][nodes.start])
            ),
            "rewards are not the sparse reward": np.array_equal(
                a["reward"][steps], -(after > threshold).astype(np.float32)
            ),
            "success flags disagree with the distance": np.array_equal(
                a["is_success"][steps], after < threshold
            ),
        }  # fmt: skip
        problems += [name for name, passed in checks.items() if not passed]
    if not np.array_equal(
        a["achieved_goal"], a["observation"][:, OBJECT.slices["object_position"]]
    ):
        problems.append("achieved goals are not the observed object position")
    return sorted(set(problems))


def dataset_problems(path: str | Path, splits: Splits | None = None) -> list[str]:
    """Every broken rule. Raises ``DatasetError`` if the files themselves are damaged."""
    manifest = read_manifest(path)
    splits = splits or load_splits(manifest["splits"]["file"])
    problems = []
    if manifest["splits"]["digest"] != splits.digest:
        problems.append("the dataset was collected with a different version of the splits")
    push = manifest.get("design") == DESIGN
    if push:
        design = SustainedDesign.load(manifest["design_file"], splits)
        role = design.role(manifest["role"])
        scenarios = design.scenarios(role, manifest["scenarios"])
        uses, configs = role.uses, role.configs
        if manifest["design_digest"] != design.digest:
            problems.append("the dataset was collected with a different version of the design")
    else:
        split = splits[manifest["split"]["name"]]
        uses, configs = split.uses, split.configs
    if manifest["split"]["uses"] != list(uses):
        problems.append("the recorded uses differ from the split's")
    if [c["disturbance_id"] for c in manifest["configs"]] != [c.disturbance_id for c in configs]:
        return [*problems, "the configurations differ from the split's"]
    total = 0
    commands: dict[tuple[float, int], np.ndarray] = {}
    for index, entry in enumerate(manifest["configs"]):
        params = DynamicsParams.from_dict(entry["dynamics"])
        a = read_shard(Path(path), entry)
        total += len(a["timestep"])
        found = _shard_problems(
            a, params, manifest["provenance"]["max_episode_steps"],
            manifest["provenance"]["success_threshold_m"],
        )  # fmt: skip
        if params != configs[index].params:
            found.append("the dynamics differ from the split's")
        if push:
            found += push_problems(a, scenarios)
            first = commands.setdefault(actuation(params), a["commanded_action"])
            if not np.array_equal(first, a["commanded_action"]):
                found.append("commands differ between configurations that share gain and delay")
        elif a["env_seed"].tolist() != split.env_seeds(index, len(a["env_seed"])):
            found.append("the environment seeds are not the ones the split assigns")
        problems += [f"{entry['disturbance_id']}: {problem}" for problem in found]
    if total != manifest["transitions"]:
        problems.append("the transition count differs from the manifest")
    return problems


def _largest_difference(pairs: list[tuple[np.ndarray, np.ndarray]]) -> float:
    return max(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))) for x, y in pairs)


def replay(path: str | Path, episodes_per_config: int = 1) -> dict[str, Any]:
    """Re-simulate recorded episodes and report the largest absolute differences.

    - ``episode``: reset with the recorded environment seed and dynamics, issue the recorded
      commands, and compare every state. Checks that seeds and parameters reproduce the data.
    - ``one_step``: restart from every recorded physics state and apply the executed action.
      Checks that the recorded state, action and dynamics determine the next state.
    - ``one_step_without_warmstart``: the same from ``(qpos, qvel)`` alone, the documented
      Markov state.

    Zero is expected for the first two on the same machine and package versions.
    """
    manifest = read_manifest(path)
    env = make_pawm_env(max_episode_steps=manifest["provenance"]["max_episode_steps"])
    result = {"episode": 0.0, "one_step": 0.0, "one_step_without_warmstart": 0.0, "episodes": 0}
    try:
        for entry in manifest["configs"]:
            a = read_shard(Path(path), entry)
            env.set_dynamics(DynamicsParams.from_dict(entry["dynamics"]))
            for k, (nodes, steps) in enumerate(_episodes(a)[:episodes_per_config]):
                node = {n: a[n][nodes] for n in ("observation", "qpos", "qvel", "qacc_warmstart")}
                goal = a["desired_goal"][nodes.start]
                result["episode"] = max(
                    result["episode"],
                    _replay_episode(env, int(a["env_seed"][k]), node, a["commanded_action"][steps]),
                )
                for key, warm in (("one_step", True), ("one_step_without_warmstart", False)):
                    error = _replay_steps(env, node, goal, a["executed_action"][steps], warm)
                    result[key] = max(result[key], error)
                result["episodes"] += 1
    finally:
        env.close()
    return result


def _replay_episode(
    env: ShiftedDynamicsEnv, seed: int, node: dict[str, np.ndarray], commands: np.ndarray
) -> float:
    observation, _ = env.reset(seed=seed)
    pairs = [(observation["observation"], node["observation"][0])]
    for t, command in enumerate(commands):
        observation, *_ = env.step(command)
        pairs += [
            (observation["observation"], node["observation"][t + 1]),
            (env.raw.data.qpos.copy(), node["qpos"][t + 1]),
            (env.raw.data.qvel.copy(), node["qvel"][t + 1]),
        ]
    return _largest_difference(pairs)


def _replay_steps(
    env: ShiftedDynamicsEnv, node: dict[str, np.ndarray], goal: np.ndarray,
    executed: np.ndarray, use_warmstart: bool,
) -> float:  # fmt: skip
    env.reset(seed=0)  # applies the dynamics; the state is overwritten below
    pairs = []
    for t, action in enumerate(executed):
        warm = node["qacc_warmstart"][t]
        write_physics(
            env.raw,
            PhysicsState(node["qpos"][t], node["qvel"][t], warm if use_warmstart else 0 * warm),
        )
        env.raw.goal = goal.copy()
        observation, *_ = env.raw.step(action)
        pairs += [
            (observation["observation"], node["observation"][t + 1]),
            (env.raw.data.qpos.copy(), node["qpos"][t + 1]),
            (env.raw.data.qvel.copy(), node["qvel"][t + 1]),
        ]
    return _largest_difference(pairs)
