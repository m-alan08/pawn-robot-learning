"""The second pilot: do sustained pushes make mass more identifiable if a model may use the
gripper force? Also chooses the size of the full datasets.

Differences from the first pilot (``identifiability``):

- Both datasets get the gripper force as a vector, as a wrist sensor gives it. The existing
  rollouts did not record it, so it is recovered by exact re-simulation, in memory only.
- Three ways of reading the mass are used: a linear and a network probe on short windows, and
  ``force_balance``, which fits Newton's and Coulomb's laws to one episode. Pushes must beat the
  best that any probe gets out of the existing data.
- The force change with mass is compared with how much the force differs between contacts for
  other reasons, instead of with the effect of moving the start.

``RULE`` was fixed before the second pilot was run.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pawm.collect import run_episode
from pawm.dynamics import DynamicsParams
from pawm.env import make_pawm_env
from pawm.identifiability import (
    CONTROL_PERIOD,
    NOISE,
    REFERENCE_FRICTION,
    REFERENCE_MASS,
    Arrays,
    Contact,
    Probe,
    Windows,
    _bootstrap,
    _public,
    contact_force,
    contacts,
    cross_predict,
    describe,
    distinguishability,
    load_shards,
    noisy_force,
    object_shift_windows,
    ridge_predict,
    score,
    sensitivity,
    thin,
)
from pawm.sustained import replay_actor

Shards = list[tuple[DynamicsParams, Arrays]]
HISTORY = 8  # the first pilot showed no gain from longer windows
GRAVITY = 9.81
MIN_PACE = 0.04  # m/s; slower steps say nothing about sliding
RULE: dict[str, Any] = {
    "sensors": "motion and gripper force vector, both with sensor noise",
    # 1. windows of 8 steps, equal data: with either probe, mass R2 from pushes minus the best mass
    #    R2 from rollouts (either probe, any history up to 32 steps, equal data or all of it)
    "window_r2_gain": 0.15,
    # 2. one episode, force balance with a calibration fitted on other scenarios: the same gain
    "episode_r2_gain": 0.15,
    # 3. change of the log force for mass 2.0 -> 1.5 kg over its spread between contacts (exact
    #    forces, because this asks about the contacts and not about the sensor)
    "force_ratio_gain": 2.0,
    # 4. lower end of the 95% interval of mass R2 from pushes, windows, both probes
    "least_r2": 0.3,
    # and the 95% interval of every gain must exclude zero (for 3: the intervals must not overlap)
}
CURVE_TOLERANCE = 0.05
VALIDATION_STANDARD_ERROR = 0.05


def with_force_vectors(shards: Shards) -> Shards:
    """Object-shift configurations with ``robot_force``. Rollouts are re-simulated for it, and the
    motion must repeat bit for bit."""
    result = []
    rng = np.random.default_rng(0)
    for params, a in shards:
        if (params.action_gain, params.action_delay_steps) != (1.0, 0):
            continue
        if "robot_force" not in a:
            env = make_pawm_env(params, int(a["length"][0]), contact_vectors=True)
            forces = []
            ends = np.cumsum(a["length"])
            for episode, end in enumerate(ends.tolist()):
                begin = end - int(a["length"][episode])
                commands = replay_actor(a["commanded_action"][begin:end])
                again = run_episode(env, commands, int(a["env_seed"][episode]), rng)
                nodes = slice(begin + episode, end + episode + 1)
                if not np.array_equal(again.nodes["qpos"], a["qpos"][nodes]):
                    raise RuntimeError("a recorded episode did not repeat exactly")
                forces.append(again.steps["robot_force"])
            env.close()
            a = {**a, "robot_force": np.concatenate(forces)}
        result.append((params, a))
    return result


# --- One episode, by physics ---------------------------------------------------------------------


def force_balance(shards: Shards, noise_seed: int | None = 1) -> Windows:
    """Mass and friction from one episode's sliding contact steps, by fitting

        push force along the motion = friction * (mass * g + downward press) + mass * acceleration

    on a grid over the training ranges. Returns one row per episode whose ``values`` hold the
    estimated log mass and log friction."""
    log_mass, log_friction = np.meshgrid(
        np.linspace(0, np.log(2.4), 45), np.linspace(np.log(0.7), np.log(1.15), 35), indexing="ij"
    )
    mass, friction = np.exp(log_mass)[..., None], np.exp(log_friction)[..., None]
    rows, targets, groups = [], [], []
    for k, (params, a) in enumerate(shards):
        noise = None if noise_seed is None else np.random.default_rng([noise_seed, k, 2])
        force, speed = noisy_force(a, noise), a["qvel"][:, 15:17].copy()
        height = a["achieved_goal"][:, 2].copy()
        if noise is not None:
            speed += NOISE["velocity"] * noise.standard_normal(speed.shape)
            height += NOISE["position"] * noise.standard_normal(height.shape)
        ends = np.cumsum(a["length"])
        group = a["scenario"] if "scenario" in a else a["env_seed"]
        for episode, end in enumerate(ends.tolist()):
            begin = end - int(a["length"][episode])
            nodes = slice(begin + episode, end + episode + 1)
            f = force[begin:end]
            # The direction of motion comes from the speeds: over 40 ms the noise of two positions
            # would hide it.
            moving = (speed[nodes][1:] + speed[nodes][:-1]) / 2
            pace = np.linalg.norm(moving, axis=1)
            sliding = (
                (np.linalg.norm(f[:, :2], axis=1) > 3)
                & (pace > MIN_PACE)
                & (height[nodes][1:] > 0.41)
            )
            estimate = np.array([log_mass.mean(), log_friction.mean()])
            if sliding.any():
                along = moving[sliding] / pace[sliding, None]
                push = np.sum(f[sliding, :2] * along, axis=1)
                press = -f[sliding, 2]
                faster = np.sum(np.diff(speed[nodes], axis=0)[sliding] * along, axis=1)
                expected = (
                    friction * np.maximum(mass * GRAVITY + press, 0)
                    + mass * faster / CONTROL_PERIOD
                )
                scale = 2 + 0.15 * np.abs(push) + 0.1 * np.abs(press)
                misfit = np.minimum(((expected - push) / scale) ** 2, 9).sum(-1)
                weight = np.exp(-0.5 * (misfit - misfit.min()))
                weight /= weight.sum()
                estimate = np.array([(weight * log_mass).sum(), (weight * log_friction).sum()])
            rows.append(estimate)
            targets.append(np.log([params.object_mass_kg, params.table_friction]))
            groups.append(int(group[episode]))
    count = len(rows)
    return Windows(
        np.array(rows)[:, None], np.ones((count, 1), bool), np.array(targets), np.array(groups),
        np.arange(count),
    )  # fmt: skip


def calibrated(estimates: Windows, seed: int = 0) -> np.ndarray:
    """The estimates after a linear correction fitted on other scenarios."""
    groups = np.unique(estimates.group)
    fold = np.random.default_rng(seed).permutation(len(groups)) % 5
    part = fold[np.searchsorted(groups, estimates.group)]
    x = np.hstack([estimates.values[:, 0], np.ones((len(estimates), 1))])
    predicted = np.zeros_like(estimates.target)
    for k in range(5):
        fit = part != k
        weights, *_ = np.linalg.lstsq(x[fit], estimates.target[fit], rcond=None)
        predicted[~fit] = x[~fit] @ weights
    return np.clip(predicted, estimates.target.min(0), estimates.target.max(0))


# --- Force between contacts ----------------------------------------------------------------------


def _ratio(before: np.ndarray, after: np.ndarray) -> float:
    spread = 1.4826 * np.median(np.abs(before - np.median(before)))
    return float(abs(np.median(after - before)) / spread)


def force_ratio(shards: Shards, limit: int = 400) -> dict[str, Any]:
    pool: list[Contact] = [
        c
        for params, a in shards
        if (params.object_mass_kg, params.table_friction) == (REFERENCE_MASS, REFERENCE_FRICTION)
        for c in contacts(a)
    ]
    rows = np.random.default_rng(2).permutation(len(pool))[:limit]
    chosen = [pool[i] for i in rows]
    before = contact_force(chosen, DynamicsParams())
    after = contact_force(chosen, DynamicsParams(1.5))
    return {
        "contacts": len(chosen),
        "log_force_change_for_mass_1.5": float(np.median(after - before)),
        "ratio_to_spread_between_contacts": _ratio(before, after),
        "interval": _bootstrap([before, after], _ratio),
    }


# --- Study ---------------------------------------------------------------------------------------


def _limited(windows: Windows, predicted: np.ndarray) -> np.ndarray:
    return np.clip(predicted, windows.target.min(0), windows.target.max(0))


def _probes(windows: Windows, sensors: str, history: int = HISTORY) -> dict[str, np.ndarray]:
    return {
        "linear": ridge_predict(windows, sensors, history),
        "network": _limited(windows, cross_predict(Probe(sensors, history), windows)),
    }


def _gain(new: dict[str, Any], old: dict[str, Any]) -> dict[str, Any]:
    gap = new["_r2_samples"][:, 0] - old["_r2_samples"][:, 0]
    return {
        "mass_r2_gain": new["mass"]["r2"] - old["mass"]["r2"],
        "interval": [float(v) for v in np.quantile(gap, [0.025, 0.975])],
    }


def confirm(pushes: Sequence[str | Path], rollouts: Sequence[str | Path]) -> dict[str, Any]:
    raw = {"pushes": load_shards(pushes), "rollouts": load_shards(rollouts)}
    shards = {name: with_force_vectors(s) for name, s in raw.items()}
    windows = {
        name: object_shift_windows(s, 32, noise_seed=1, vectors=True) for name, s in shards.items()
    }
    equal = min(len(w) for w in windows.values())
    parts = {name: thin(w, equal) for name, w in windows.items()}
    result: dict[str, Any] = {
        "windows": {n: len(w) for n, w in windows.items()} | {"compared": equal},
        "description": {"pushes": describe(pushes), "rollouts": describe(rollouts)},
    }

    window_scores: dict[str, dict[str, Any]] = {}
    for name, part in parts.items():
        window_scores[name] = {}
        for probe, predicted in _probes(part, "vector").items():
            scored = score(part, predicted)
            scored["distinguishability"] = distinguishability(part, predicted)
            window_scores[name][probe] = scored
    window_scores["all rollouts"] = {
        probe: score(windows["rollouts"], predicted)
        for probe, predicted in _probes(windows["rollouts"], "vector").items()
    }
    candidates = [*window_scores["rollouts"].values(), *window_scores["all rollouts"].values()]
    history: dict[str, dict[str, Any]] = {}
    for name, part in parts.items():
        for sensors in ("motion", "vector"):
            for length in (1, 2, 4, 8, 16, 32):
                scored = {k: score(part, p) for k, p in _probes(part, sensors, length).items()}
                history.setdefault(f"{name}, {sensors}", {})[str(length)] = {
                    k: {"mass_r2": s["mass"]["r2"], "friction_r2": s["friction"]["r2"]}
                    for k, s in scored.items()
                }
                if name == "rollouts":
                    candidates += scored.values()
    result["history"] = history
    best = max(candidates, key=lambda s: s["mass"]["r2"])
    result["window_probes"] = {
        name: {probe: _public(s) for probe, s in scores.items()}
        for name, scores in window_scores.items()
    }
    result["best_rollout_probe_mass_r2"] = best["mass"]["r2"]
    result["window_gain_over_best_rollout_probe"] = {
        probe: _gain(s, best) for probe, s in window_scores["pushes"].items()
    }

    episode_scores = {}
    for name, s in shards.items():
        estimates = force_balance(s)
        predicted = calibrated(estimates)
        episode_scores[name] = score(estimates, predicted)
        episode_scores[name]["distinguishability"] = distinguishability(estimates, predicted)
    result["force_balance_per_episode"] = {n: _public(s) for n, s in episode_scores.items()}
    result["episode_gain"] = _gain(episode_scores["pushes"], episode_scores["rollouts"])
    result["force_ratio"] = {name: force_ratio(s) for name, s in raw.items()}
    result["rule"] = apply_rule(result)

    # For information; the rule does not use these.
    result["sensitivity"] = {
        "pushes": sensitivity(pushes, 400), "rollouts": sensitivity(rollouts, 400),
    }  # fmt: skip
    return result


def apply_rule(result: dict[str, Any]) -> dict[str, Any]:
    gains = result["window_gain_over_best_rollout_probe"].values()
    episode = result["episode_gain"]
    new, old = (result["force_ratio"][n] for n in ("pushes", "rollouts"))
    lowest = [s["mass"]["r2_interval"][0] for s in result["window_probes"]["pushes"].values()]
    growth = new["ratio_to_spread_between_contacts"] / old["ratio_to_spread_between_contacts"]
    checks = {
        "1. windows: both probes beat the best rollout probe by 0.15": all(
            g["mass_r2_gain"] >= RULE["window_r2_gain"] and g["interval"][0] > 0 for g in gains
        ),
        "2. one episode: the force balance gains 0.15": bool(
            episode["mass_r2_gain"] >= RULE["episode_r2_gain"] and episode["interval"][0] > 0
        ),
        "3. the force change stands out twice as clearly between contacts": bool(
            growth >= RULE["force_ratio_gain"] and new["interval"][0] > old["interval"][1]
        ),
        "4. mass R2 from pushes is at least 0.3 beyond doubt": min(lowest) >= RULE["least_r2"],
    }
    return {"checks": checks, "force_ratio_gain": growth, "proceed": all(checks.values())}


# --- Dataset size --------------------------------------------------------------------------------


def _errors(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((predicted - target) ** 2, axis=0))


def smallest_sufficient(sizes: Sequence[int], gains: Sequence[float]) -> int | None:
    """The first size from which on every doubling gains less than the tolerance."""
    answer = None
    for size, gain in zip(reversed(sizes[:-1]), reversed(gains), strict=True):
        if gain >= CURVE_TOLERANCE:
            break
        answer = size
    return answer


def learning_curve(
    pushes: Sequence[str | Path], sizes: Sequence[int], test_scenarios: int, repeats: int = 4
) -> dict[str, Any]:
    """Probe errors on fixed unseen scenarios against the number of scenarios learned from.

    Chosen for training: the smallest size from which on no doubling improves any error (mass or
    friction, linear or network) by ``CURVE_TOLERANCE`` or more; none if the last one still does.
    Chosen for validation: the smallest size that gives those errors a standard error of at most
    5%.
    """
    windows = object_shift_windows(
        with_force_vectors(load_shards(pushes)), HISTORY, noise_seed=1, vectors=True
    )
    groups = np.unique(windows.group)
    pool, test = groups[:-test_scenarios], groups[-test_scenarios:]
    if max(sizes) > len(pool):
        raise ValueError(f"{len(pool)} scenarios are available for fitting, not {max(sizes)}")
    unseen = windows.take(np.isin(windows.group, test))
    curve: dict[str, Any] = {}
    squares: dict[str, np.ndarray] = {}
    for size in sizes:
        errors: dict[str, list[np.ndarray]] = {"linear": [], "network": []}
        for repeat in range(repeats):
            chosen = np.random.default_rng([size, repeat]).permutation(pool)[:size]
            fit = windows.take(np.isin(windows.group, chosen))
            predictions = {
                "linear": ridge_predict(fit, "vector", HISTORY, score_on=unseen),
                "network": np.clip(
                    Probe("vector", HISTORY).fit_predict(fit, unseen, seed=repeat),
                    fit.target.min(0), fit.target.max(0),
                ),
            }  # fmt: skip
            for name, predicted in predictions.items():
                errors[name].append(_errors(predicted, unseen.target))
                squares[name] = (predicted - unseen.target) ** 2
        curve[str(size)] = {
            f"{name} {what}": {
                "log_error": float(np.mean([e[k] for e in values])),
                "standard_error": float(np.std([e[k] for e in values]) / np.sqrt(repeats)),
            }
            for name, values in errors.items()
            for k, what in enumerate(("mass", "friction"))
        }
    steps: dict[str, dict[str, float]] = {}
    for small, large in zip(sizes[:-1], sizes[1:], strict=True):
        gain = {
            k: 1 - curve[str(large)][k]["log_error"] / curve[str(small)][k]["log_error"]
            for k in curve[str(small)]
        }
        steps[f"{small} -> {large}"] = gain
    chosen_size = smallest_sufficient(sizes, [max(g.values()) for g in steps.values()])
    _, index = np.unique(unseen.group, return_inverse=True)
    counts = np.bincount(index).astype(float)
    rng = np.random.default_rng(0)
    precision: dict[str, list[float]] = {}
    for size in (12, 24, 48, 72, 96, 144, 192):
        rows = rng.integers(0, len(counts), (2000, size))
        values = []
        for square in squares.values():
            sums = np.stack([np.bincount(index, square[:, k]) for k in (0, 1)], axis=1)
            estimates = np.sqrt(sums[rows].sum(1) / counts[rows].sum(1)[:, None])
            values += (estimates.std(0) / estimates.mean(0)).tolist()
        precision[str(size)] = [float(v) for v in values]
    enough = [int(s) for s, v in precision.items() if max(v) <= VALIDATION_STANDARD_ERROR]
    return {
        "tolerance": CURVE_TOLERANCE,
        "test_scenarios": test_scenarios,
        "errors_by_scenarios": curve,
        "improvement_per_doubling": steps,
        "chosen_training_scenarios": chosen_size,
        "relative_standard_error_by_validation_scenarios": precision,
        "chosen_validation_scenarios": min(enough) if enough else None,
    }
