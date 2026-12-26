"""How well can mass and friction be told from recorded contacts?

Two independent measurements, both applied in the same way to any PAWM dataset:

- ``sensitivity`` re-simulates recorded contacts with one thing changed (mass, friction, or the
  cube's starting position) and compares the effects. It involves no learning.
- ``Probe`` fits a small network that reads mass and friction off a window of recent steps, and
  is scored on scenarios it has not seen. It estimates parameters. It does not predict motion, so
  it is not a world model.

Sensors. ``motion`` is what the robot sees of itself and the cube. ``force`` adds the gripper's
contact with the cube, as a wrist force sensor would give it. The force between cube and table is
never used: at rest it equals the cube's weight and would give the mass away.

``GATE`` was fixed before the pilot was run.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pawm.dataset import DatasetUseError, read_manifest, read_shard
from pawm.dynamics import DynamicsParams
from pawm.env import make_pawm_env
from pawm.push import PROFILES
from pawm.state import STEP_CONTACT_NAMES, PhysicsState, write_physics

Arrays = dict[str, np.ndarray]
SENSORS = ("motion", "force")
HISTORY = 16  # steps in a window unless stated otherwise
AFTER_CONTACT = 3  # windows also end up to this many steps after a contact, while the cube slides
CONTROL_PERIOD = 0.04
ROBOT = STEP_CONTACT_NAMES.index("object_robot_fraction")
REFERENCE_MASS, REFERENCE_FRICTION = 2.0, 1.0
# Values inside the training ranges only.
CHANGES: dict[str, tuple[DynamicsParams, float]] = {
    "start moved 0.1 mm": (DynamicsParams(), 1e-4),
    "start moved 0.5 mm": (DynamicsParams(), 5e-4),
    "mass 1.0": (DynamicsParams(1.0), 0.0),
    "mass 1.5": (DynamicsParams(1.5), 0.0),
    "mass 2.4": (DynamicsParams(2.4), 0.0),
    "friction 0.7": (DynamicsParams(table_friction=0.7), 0.0),
    "friction 0.85": (DynamicsParams(table_friction=0.85), 0.0),
    "friction 1.15": (DynamicsParams(table_friction=1.15), 0.0),
}
# Assumed sensor noise (standard deviations) for the noisy variants.
NOISE = {"position": 1e-3, "velocity": 1e-2, "rotation": 1e-2, "spin": 5e-2,
         "force_n": 0.5, "force_share": 0.05}  # fmt: skip
GATE: dict[str, Any] = {
    "sensors": "force",
    # |median signed change for mass 2.0 -> 1.5| over the spread caused by a 0.5 mm start shift
    "signal_to_noise_gain": 2.0,
    # mass R2 of the probe on unseen scenarios, with sensor noise, equal numbers of windows
    "r2_gain": 0.15,
}
# Learning curve: stop where doubling the scenarios improves both errors by less than this.
CURVE_TOLERANCE = 0.05
VALIDATION_STANDARD_ERROR = 0.05


# --- Recorded contacts --------------------------------------------------------------------------


@dataclass(frozen=True)
class Contact:
    shard: Arrays
    first_node: int
    first_step: int
    length: int
    steps_after: int  # steps after the contact that are free of robot contact, at most 10


def load_shards(
    paths: Sequence[str | Path], uses: frozenset[str] = frozenset({"training", "smoke"})
) -> list[tuple[DynamicsParams, Arrays]]:
    """Training and pilot data only, unless the caller names other uses."""
    shards = []
    for path in paths:
        manifest = read_manifest(path)
        if not set(manifest["split"]["uses"]) <= uses:
            raise DatasetUseError(f"{path} holds the {manifest['split']['name']!r} split")
        for entry in manifest["configs"]:
            params = DynamicsParams.from_dict(entry["dynamics"])
            shards.append((params, read_shard(Path(path), entry)))
    return shards


def _spans(touching: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.concatenate([[0], touching.astype(int), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))


def contacts(shard: Arrays) -> list[Contact]:
    """Every unbroken robot-cube contact that begins with the cube on the table."""
    found = []
    ends = np.cumsum(shard["length"])
    for episode, end in enumerate(ends.tolist()):
        begin = end - int(shard["length"][episode])
        spans = _spans(shard["step_contact"][begin:end, ROBOT] > 0)
        for k, (low, high) in enumerate(spans):
            node = begin + episode + low
            if shard["achieved_goal"][node, 2] < 0.4:
                continue
            limit = spans[k + 1][0] if k + 1 < len(spans) else end - begin
            after = min(limit - high, 10)
            found.append(Contact(shard, node, begin + int(low), int(high - low), int(after)))
    return found


# --- Sensitivity ---------------------------------------------------------------------------------


def _bootstrap(values: Sequence[np.ndarray], statistic: Any, draws: int = 2000) -> list[float]:
    """95% interval of ``statistic(*resampled values)``; all values share their first axis."""
    rng = np.random.default_rng(0)
    count = len(values[0])
    results = []
    for _ in range(draws):
        rows = rng.integers(0, count, count)
        results.append(statistic(*[v[rows] for v in values]))
    return [float(x) for x in np.quantile(results, [0.025, 0.975])]


def _signal_to_noise(change: np.ndarray, noise: np.ndarray) -> float:
    spread = 1.4826 * np.median(np.abs(noise - np.median(noise)))
    return float(abs(np.median(change)) / max(spread, 1e-12))


def sensitivity(paths: Sequence[str | Path], limit: int, seed: int = 0) -> dict[str, Any]:
    """Replay up to ``limit`` recorded contacts at reference mass and friction with one change.

    For each change: the median distance between the cube's final positions; the signed change of
    the cube's travel along the original direction and of the mean gripper force; and, for both
    signed changes, the ratio to the scatter that a 0.5 mm shift of the start causes.
    """
    pool = [
        c
        for params, shard in load_shards(paths)
        if (params.object_mass_kg, params.table_friction) == (REFERENCE_MASS, REFERENCE_FRICTION)
        for c in contacts(shard)
    ]
    rng = np.random.default_rng(seed)
    chosen = [pool[i] for i in rng.permutation(len(pool))[:limit]]
    angles = rng.uniform(0, 2 * np.pi, len(chosen))
    env = make_pawm_env()

    def simulate(params: DynamicsParams, shift: float) -> tuple[np.ndarray, np.ndarray]:
        env.set_dynamics(params)
        env.reset(seed=0)
        final, force = [], []
        for contact, angle in zip(chosen, angles, strict=True):
            a, node = contact.shard, contact.first_node
            qpos = a["qpos"][node].copy()
            qpos[15:17] += shift * np.array([np.cos(angle), np.sin(angle)])
            write_physics(env.raw, PhysicsState(qpos, a["qvel"][node], a["qacc_warmstart"][node]))
            env.raw.goal = a["desired_goal"][node].copy()
            env.contacts.clear()
            impulse = 0.0
            for k in range(contact.length + contact.steps_after):
                observation, *_ = env.raw.step(a["executed_action"][contact.first_step + k])
                taken = env.contacts.take()
                if k < contact.length:
                    impulse += taken[ROBOT + 1]
            final.append(observation["achieved_goal"][:2].copy())
            force.append(impulse / (contact.length * CONTROL_PERIOD))
        return np.array(final), np.array(force)

    try:
        reference, force = simulate(DynamicsParams(), 0.0)
        start = np.array([c.shard["achieved_goal"][c.first_node, :2] for c in chosen])
        recorded = np.array(
            [c.shard["achieved_goal"][c.first_node + c.length + c.steps_after, :2] for c in chosen]
        )
        travel = reference - start
        along = travel / np.maximum(np.linalg.norm(travel, axis=1, keepdims=True), 1e-9)
        outcomes = {}
        for name, (params, shift) in CHANGES.items():
            final, changed = simulate(params, shift)
            outcomes[name] = {
                "distance_mm": 1e3 * np.linalg.norm(final - reference, axis=1),
                "travel_mm": 1e3 * np.sum((final - reference) * along, axis=1),
                "log_force": np.log((changed + 0.1) / (force + 0.1)),
            }
    finally:
        env.close()
    noise = outcomes["start moved 0.5 mm"]
    changes = {}
    for name, values in outcomes.items():
        changes[name] = {
            "median_distance_mm": float(np.median(values["distance_mm"])),
            "median_travel_change_mm": float(np.median(values["travel_mm"])),
            "median_force_change": float(np.expm1(np.median(values["log_force"]))),
            "signal_to_noise": {
                "motion": _signal_to_noise(values["travel_mm"], noise["travel_mm"]),
                "force": _signal_to_noise(values["log_force"], noise["log_force"]),
            },
            "signal_to_noise_interval": {
                sensor: _bootstrap([values[key], noise[key]], _signal_to_noise)
                for sensor, key in (("motion", "travel_mm"), ("force", "log_force"))
            },
        }
    return {
        "contacts": len(chosen),
        "replay_error_m": float(np.abs(reference - recorded).max()),
        "median_contact_steps": float(np.median([c.length for c in chosen])),
        "median_force_n": float(np.median(force)),
        "changes": changes,
    }


# --- Windows -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Windows:
    """Windows of recent steps: ``values`` is (window, step, feature), oldest step first."""

    values: np.ndarray
    present: np.ndarray  # (window, step): False before the episode began
    target: np.ndarray  # log mass, log friction
    group: np.ndarray  # scenario or episode; never split between fitting and scoring
    episode: np.ndarray

    def __len__(self) -> int:
        return len(self.target)

    def take(self, rows: np.ndarray) -> Windows:
        return Windows(*(getattr(self, n)[rows] for n in self.__dataclass_fields__))


def _rotation(quaternion: np.ndarray) -> np.ndarray:
    """The first two columns of the rotation matrix, six numbers without jumps."""
    w, x, y, z = quaternion.T
    return np.stack(
        [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y),
         2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], axis=1,
    )  # fmt: skip


MOTION_FEATURES, FORCE_FEATURES = 27, 3


def _step_features(a: Arrays, noise: np.random.Generator | None) -> np.ndarray:
    """What is known about each step after it was taken: 27 motion features, then 3 of force."""
    count = len(a["timestep"])
    node = np.arange(count) + np.repeat(np.arange(len(a["length"])), a["length"])
    grip, cube = a["observation"][:, :3].copy(), a["qpos"][:, 15:18].copy()
    grip_speed = a["observation"][:, 20:23] / CONTROL_PERIOD
    cube_speed, spin = a["qvel"][:, 15:18].copy(), a["qvel"][:, 18:21].copy()
    rotation = _rotation(a["qpos"][:, 18:22])
    contact = a["step_contact"][:, ROBOT : ROBOT + 3].copy()
    contact[:, 1:] /= CONTROL_PERIOD
    if noise is not None:
        noisy = (
            (grip, "position"), (cube, "position"), (rotation, "rotation"),
            (grip_speed, "velocity"), (cube_speed, "velocity"), (spin, "spin"),
        )  # fmt: skip
        for value, kind in noisy:
            value += NOISE[kind] * noise.standard_normal(value.shape)
        scale = 1 + NOISE["force_share"] * noise.standard_normal((count, 2))
        contact[:, 1:] = contact[:, 1:] * scale + NOISE["force_n"] * noise.standard_normal(
            (count, 2)
        )
        contact[:, 0] = contact[:, 1] > 2 * NOISE["force_n"]
    motion = [
        (cube - grip)[node + 1] / 0.02, rotation[node + 1], grip_speed[node + 1] / 0.3,
        cube_speed[node + 1] / 0.3, spin[node + 1] / 3.0,
        (cube[node + 1] - cube[node]) / 0.01, (grip[node + 1] - grip[node]) / 0.01,
        a["executed_action"][:, :3] / 0.3,
    ]  # fmt: skip
    force = [contact[:, :1], np.log1p(np.maximum(contact[:, 1:], 0.0) / 5.0)]
    return np.clip(np.concatenate([*motion, *force], axis=1), -10, 10).astype(np.float32)


def object_shift_windows(
    shards: Sequence[tuple[DynamicsParams, Arrays]],
    history: int = HISTORY,
    noise_seed: int | None = None,
) -> Windows:
    """Windows that end during or just after a contact, from the configurations with nominal gain
    and delay (these are the ones in which mass and friction vary)."""
    parts: list[list[np.ndarray]] = [[], [], [], [], []]
    offset = 0
    for k, (params, a) in enumerate(shards):
        if (params.action_gain, params.action_delay_steps) != (1.0, 0):
            continue
        noise = None if noise_seed is None else np.random.default_rng([noise_seed, k])
        features = _step_features(a, noise)
        touching = a["step_contact"][:, ROBOT] > 0
        episode = np.repeat(np.arange(len(a["length"])), a["length"])
        near = touching.copy()
        for lag in range(1, AFTER_CONTACT + 1):
            near[lag:] |= touching[:-lag] & (episode[lag:] == episode[:-lag])
        node = np.arange(len(episode)) + episode
        anchors = np.flatnonzero(near & (a["achieved_goal"][node + 1, 2] > 0.4))
        rows = anchors[:, None] + np.arange(-history + 1, 1)
        present = (rows >= 0) & (episode[np.maximum(rows, 0)] == episode[anchors][:, None])
        values = features[np.maximum(rows, 0)] * present[..., None]
        # Pushes of one scenario share a start in every configuration; rollouts never do.
        group = a["scenario"] if "scenario" in a else a["env_seed"]
        target = np.log([params.object_mass_kg, params.table_friction])
        for part, value in zip(
            parts,
            (values, present, np.tile(target, (len(anchors), 1)), group[episode[anchors]],
             episode[anchors] + offset), strict=True,
        ):  # fmt: skip
            part.append(value)
        offset += len(a["length"])
    return Windows(*(np.concatenate(p) for p in parts))


# --- Probe ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Probe:
    """A small network from a window to (log mass, log friction)."""

    sensors: str = "force"
    history: int = HISTORY
    friction_given: bool = False
    training_steps: int = 1500

    def _inputs(self, windows: Windows) -> np.ndarray:
        width = MOTION_FEATURES + (FORCE_FEATURES if self.sensors == "force" else 0)
        values = windows.values[:, -self.history :, :width]
        parts = [values.reshape(len(values), -1), windows.present[:, -self.history :]]
        if self.friction_given:
            parts.append(windows.target[:, 1:] * 5)
        return np.concatenate(parts, axis=1).astype(np.float32)

    def fit_predict(self, fit: Windows, score: Windows, seed: int) -> np.ndarray:
        torch.manual_seed(seed)
        x, queries = torch.from_numpy(self._inputs(fit)), torch.from_numpy(self._inputs(score))
        center, scale = fit.target.mean(0), fit.target.std(0)
        y = torch.from_numpy(((fit.target - center) / scale).astype(np.float32))
        nn = torch.nn
        model = nn.Sequential(
            nn.Linear(x.shape[1], 128), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(128, 128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, 2),
        )  # fmt: skip
        optimizer = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, self.training_steps)
        for _ in range(self.training_steps):
            rows = torch.randint(len(x), (256,))
            loss = ((model(x[rows]) - y[rows]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            return model(queries).numpy() * scale + center


def cross_predict(probe: Probe, windows: Windows, seed: int = 0, folds: int = 5) -> np.ndarray:
    """Predictions for every window from probes that never saw its scenario."""
    groups = np.unique(windows.group)
    fold = np.random.default_rng(seed).permutation(len(groups)) % folds
    part = fold[np.searchsorted(groups, windows.group)]
    predicted = np.zeros_like(windows.target)
    for k in range(folds):
        predicted[part == k] = probe.fit_predict(
            windows.take(part != k), windows.take(part == k), seed + k
        )
    return predicted


def _r2(error: np.ndarray, target: np.ndarray) -> float:
    return float(1 - np.mean(error**2) / np.var(target))


def _group_table(windows: Windows, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per group: squared errors summed and the number of windows (for a grouped bootstrap)."""
    _, index = np.unique(windows.group, return_inverse=True)
    squares = (predicted - windows.target) ** 2
    sums = np.stack([np.bincount(index, squares[:, k]) for k in (0, 1)], axis=1)
    return sums, np.bincount(index).astype(float)


def score(windows: Windows, predicted: np.ndarray, draws: int = 2000) -> dict[str, Any]:
    """R2 and typical relative error of mass and friction, with intervals over scenarios."""
    sums, counts = _group_table(windows, predicted)
    variance = windows.target.var(0)
    rng = np.random.default_rng(0)
    rows = rng.integers(0, len(counts), (draws, len(counts)))
    samples = 1 - sums[rows].sum(1) / counts[rows].sum(1)[:, None] / variance
    result: dict[str, Any] = {"windows": len(windows), "groups": len(counts)}
    for k, name in enumerate(("mass", "friction")):
        error = predicted[:, k] - windows.target[:, k]
        result[name] = {
            "r2": _r2(error, windows.target[:, k]),
            "r2_interval": [float(v) for v in np.quantile(samples[:, k], [0.025, 0.975])],
            "relative_error": float(np.expm1(np.sqrt(np.mean(error**2)))),
        }
    result["_r2_samples"] = samples
    return result


def thin(windows: Windows, count: int, seed: int = 0) -> Windows:
    """A random subset of ``count`` windows."""
    rows = np.random.default_rng(seed).permutation(len(windows))[:count]
    return windows.take(np.sort(rows))


# Pairs of training configurations whose steady push force (mass x friction) is nearly the same.
LOOKALIKES = (((1.5, 1.0), (2.0, 0.7)), ((2.4, 0.7), (2.0, 0.85)))


def distinguishability(windows: Windows, predicted: np.ndarray) -> dict[str, Any]:
    """Can pairs with nearly equal mass x friction be told apart? Per episode, from the mean
    prediction of log(mass / friction): the chance that the pair is ranked correctly."""
    episodes, index = np.unique(windows.episode, return_inverse=True)
    count = np.bincount(index)
    ratio = np.bincount(index, predicted[:, 0] - predicted[:, 1]) / count
    truth = np.exp(np.stack([np.bincount(index, windows.target[:, k]) / count for k in (0, 1)], 1))
    result: dict[str, Any] = {"episodes": len(episodes)}
    for low, high in LOOKALIKES:
        a, b = (ratio[np.isclose(truth, pair, atol=1e-3).all(1)] for pair in (low, high))
        name = f"mass {low[0]} friction {low[1]} vs mass {high[0]} friction {high[1]}"
        result[name] = float(np.mean(b[:, None] > a[None]) + 0.5 * np.mean(b[:, None] == a[None]))
    error = predicted - windows.target
    result["error_correlation"] = float(np.corrcoef(error.T)[0, 1])
    return result


# --- Descriptions --------------------------------------------------------------------------------


def _resting_face(quaternion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which cube axis points up, and by how many degrees it is off the vertical."""
    w, x, y, z = quaternion.T
    up = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1)
    axis = np.abs(up).argmax(1)
    signed = axis * 2 + (up[np.arange(len(up)), axis] < 0)
    return signed, np.degrees(np.arccos(np.clip(np.abs(up).max(1), 0, 1)))


def describe(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Contact durations and tipping; per target duration and profile for scripted pushes. Also
    accepts validation data, because it fits nothing."""
    lengths: list[int] = []
    rows = []
    for params, a in load_shards(paths, frozenset({"training", "smoke", "model_selection"})):
        lengths += [c.length for c in contacts(a)]
        last = np.cumsum(a["length"] + 1) - 1
        first = last - a["length"]
        before, _ = _resting_face(a["qpos"][first, 18:22])
        after, tilt = _resting_face(a["qpos"][last, 18:22])
        on_table = a["achieved_goal"][last, 2] > 0.41
        tipped = on_table & (before != after) & (tilt < 5)
        push = "scenario" in a
        for e in range(len(last)):
            rows.append((
                params.disturbance_id, bool(tipped[e]), not bool(on_table[e]),
                int(a["target_contact_steps"][e]) if push else -1,
                int(a["contact_steps"][e]) if push else -1,
                int(a["profile"][e]) if push else -1,
            ))  # fmt: skip
    length = np.array(lengths)
    tipped, off = (np.array([r[k] for r in rows], dtype=bool) for k in (1, 2))
    result: dict[str, Any] = {
        "episodes": len(rows),
        "contacts": len(length),
        "contact_steps_quantiles_5_25_50_75_95": [
            float(q) for q in np.quantile(length, [0.05, 0.25, 0.5, 0.75, 0.95])
        ],
        "share_of_contacts_by_length": {
            label: float(np.mean((length >= low) & (length < high)))
            for label, low, high in (("1-2", 1, 3), ("3-5", 3, 6), ("6-11", 6, 12),
                                     ("12-23", 12, 24), ("24+", 24, 10**6))
        },
        "tipped": float(tipped.mean()),
        "left_the_table": float(off.mean()),
    }  # fmt: skip
    if rows[0][3] < 0:
        return result
    target, achieved, profile = (np.array([r[k] for r in rows]) for k in (3, 4, 5))
    result["by_target"] = {
        str(t): {
            "episodes": int((target == t).sum()),
            "achieved_steps_quantiles_5_25_50_75_95": [
                float(q) for q in np.quantile(achieved[target == t], [0.05, 0.25, 0.5, 0.75, 0.95])
            ],
            "within_25_percent_or_2_steps": float(
                np.mean(np.abs(achieved[target == t] - t) <= max(2, 0.25 * t))
            ),
            "no_contact": float(np.mean(achieved[target == t] == 0)),
            "tipped": float(tipped[target == t].mean()),
        }
        for t in np.unique(target).tolist()
    }
    result["tipped_by_profile"] = {
        PROFILES[p]: float(tipped[profile == p].mean()) for p in np.unique(profile).tolist()
    }
    return result


# --- Pilot ---------------------------------------------------------------------------------------


def _public(value: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in value.items() if not k.startswith("_")}


def _difference(new: dict[str, Any], old: dict[str, Any]) -> dict[str, Any]:
    gap = new["_r2_samples"][:, 0] - old["_r2_samples"][:, 0]
    return {
        "mass_r2_gain": new["mass"]["r2"] - old["mass"]["r2"],
        "interval": [float(v) for v in np.quantile(gap, [0.025, 0.975])],
    }


def study(
    pushes: Sequence[str | Path], rollouts: Sequence[str | Path], contacts_replayed: int = 400
) -> dict[str, Any]:
    """The pilot's measurements for pushes and, in the same way, for existing rollouts."""
    result: dict[str, Any] = {
        "description": {"pushes": describe(pushes), "rollouts": describe(rollouts)},
        "sensitivity": {
            "pushes": sensitivity(pushes, contacts_replayed),
            "rollouts": sensitivity(rollouts, contacts_replayed),
        },
    }
    longest = 32
    noisy = {
        name: object_shift_windows(load_shards(paths), longest, noise_seed=1)
        for name, paths in (("pushes", pushes), ("rollouts", rollouts))
    }
    clean = {
        name: object_shift_windows(load_shards(paths), longest)
        for name, paths in (("pushes", pushes), ("rollouts", rollouts))
    }
    equal = min(len(w) for w in noisy.values())
    result["windows"] = {n: len(w) for n, w in noisy.items()} | {"compared": equal}
    probes: dict[str, Any] = {}
    comparison: dict[str, Any] = {}
    for sensors in SENSORS:
        for label, data in (("noise", noisy), ("no noise", clean)):
            probe = Probe(sensors)
            scores: dict[str, Any] = {}
            for name, windows in data.items():
                part = thin(windows, equal)
                predicted = cross_predict(probe, part)
                scores[name] = score(part, predicted)
                scores[name]["distinguishability"] = distinguishability(part, predicted)
            scores["all rollouts"] = score(data["rollouts"], cross_predict(probe, data["rollouts"]))
            key = f"{sensors}, {label}"
            probes[key] = {n: _public(s) for n, s in scores.items()}
            comparison[key] = {
                "equal windows": _difference(scores["pushes"], scores["rollouts"]),
                "against all rollouts": _difference(scores["pushes"], scores["all rollouts"]),
            }
    result["probe"], result["comparison"] = probes, comparison
    history: dict[str, dict[str, Any]] = {}
    for name, windows in noisy.items():
        part = thin(windows, equal)
        for sensors in SENSORS:
            by_length = history.setdefault(f"{name}, {sensors}", {})
            for length in (1, 2, 4, 8, 16, 32):
                scored = score(part, cross_predict(Probe(sensors, length), part))
                by_length[str(length)] = {
                    "mass_r2": scored["mass"]["r2"], "friction_r2": scored["friction"]["r2"],
                }  # fmt: skip
    result["history"] = history
    part = thin(noisy["pushes"], equal)
    known = score(part, cross_predict(Probe("force", friction_given=True), part))
    result["mass_r2_if_friction_were_known"] = known["mass"]["r2"]
    result["gate"] = decide(result)
    return result


def decide(result: dict[str, Any]) -> dict[str, Any]:
    """Apply ``GATE``, and the same tests to motion alone for information."""
    verdicts: dict[str, Any] = {}
    for sensors in SENSORS:
        new, old = (result["sensitivity"][n]["changes"]["mass 1.5"] for n in ("pushes", "rollouts"))
        gain = new["signal_to_noise"][sensors] / max(old["signal_to_noise"][sensors], 1e-12)
        separated = (
            new["signal_to_noise_interval"][sensors][0]
            > old["signal_to_noise_interval"][sensors][1]
        )
        compared = result["comparison"][f"{sensors}, noise"]
        equal, every = compared["equal windows"], compared["against all rollouts"]
        checks = {
            "signal to noise at least doubles and the intervals do not overlap": bool(
                gain >= GATE["signal_to_noise_gain"] and separated
            ),
            "mass R2 rises by at least 0.15 with equal data": bool(
                equal["mass_r2_gain"] >= GATE["r2_gain"] and equal["interval"][0] > 0
            ),
            "mass R2 beats the full existing data": bool(every["interval"][0] > 0),
        }
        verdicts[sensors] = {
            "signal_to_noise_gain": gain, "checks": checks, "passed": all(checks.values()),
        }  # fmt: skip
    return {**verdicts, "proceed": verdicts[GATE["sensors"]]["passed"]}


# --- After the pilot -----------------------------------------------------------------------------
# Written after the pilot's result was known, to explain it. Nothing here enters ``decide``.

LENGTH_BINS = ((1, 3), (3, 6), (6, 12), (12, 24), (24, 1000))


def ridge_predict(windows: Windows, sensors: str, history: int, seed: int = 0) -> np.ndarray:
    """Like ``cross_predict`` with a linear probe on the window's mean, spread and last step.
    Predictions are limited to the range of the targets."""
    width = MOTION_FEATURES + (FORCE_FEATURES if sensors == "force" else 0)
    values = windows.values[:, -history:, :width]
    present = windows.present[:, -history:, None]
    count = present.sum(1)
    mean = (values * present).sum(1) / count
    spread = np.sqrt(((values - mean[:, None]) ** 2 * present).sum(1) / count)
    x = np.concatenate([mean, spread, values[:, -1], mean**2], axis=1).astype(np.float64)
    groups = np.unique(windows.group)
    fold = np.random.default_rng(seed).permutation(len(groups)) % 5
    part = fold[np.searchsorted(groups, windows.group)]
    predicted = np.zeros_like(windows.target)
    for k in range(5):
        fit = part != k
        z = np.clip((x - x[fit].mean(0)) / (x[fit].std(0) + 1e-3), -5, 5)
        center = windows.target[fit].mean(0)
        weights = np.linalg.solve(
            z[fit].T @ z[fit] + 30.0 * np.eye(z.shape[1]), z[fit].T @ (windows.target[fit] - center)
        )
        predicted[~fit] = z[~fit] @ weights + center
    return np.clip(predicted, windows.target.min(0), windows.target.max(0))


def force_by_length(paths: Sequence[str | Path], limit: int = 120) -> dict[str, Any]:
    """How much the mean gripper force changes with mass, against how much it differs between
    contacts for other reasons (speed, pressing, geometry), by length of the contact."""
    pool = [
        c
        for params, shard in load_shards(paths)
        if (params.object_mass_kg, params.table_friction) == (REFERENCE_MASS, REFERENCE_FRICTION)
        for c in contacts(shard)
    ]
    rng = np.random.default_rng(1)
    env = make_pawm_env()

    def force(chosen: list[Contact], params: DynamicsParams) -> np.ndarray:
        env.set_dynamics(params)
        env.reset(seed=0)
        result = []
        for c in chosen:
            a, node = c.shard, c.first_node
            state = PhysicsState(a["qpos"][node], a["qvel"][node], a["qacc_warmstart"][node])
            write_physics(env.raw, state)
            env.contacts.clear()
            impulse = 0.0
            for k in range(c.length):
                env.raw.step(a["executed_action"][c.first_step + k])
                impulse += env.contacts.take()[ROBOT + 1]
            result.append(np.log(impulse / (c.length * CONTROL_PERIOD) + 0.1))
        return np.array(result)

    table = {}
    try:
        for low, high in LENGTH_BINS:
            members = [c for c in pool if low <= c.length < high]
            if len(members) < 25:
                continue
            chosen = [members[i] for i in rng.permutation(len(members))[:limit]]
            before, after = force(chosen, DynamicsParams()), force(chosen, DynamicsParams(1.5))
            between = 1.4826 * float(np.median(np.abs(before - np.median(before))))
            change = float(np.median(after - before))
            table[f"{low}-{high - 1}" if high < 1000 else f"{low}+"] = {
                "contacts": len(chosen),
                "median_force_n": float(np.exp(np.median(before))),
                "log_force_change_for_mass_1.5": change,
                "log_force_spread_between_contacts": between,
                "change_over_spread": abs(change) / between,
            }
    finally:
        env.close()
    return table


def followup(pushes: Sequence[str | Path], rollouts: Sequence[str | Path]) -> dict[str, Any]:
    """Would a steadier probe have told a different story, and why do the pilot's tests differ?"""
    data = {
        name: object_shift_windows(load_shards(paths), 32, noise_seed=1)
        for name, paths in (("pushes", pushes), ("rollouts", rollouts))
    }
    equal = min(len(w) for w in data.values())
    result: dict[str, Any] = {
        "note": "Computed after the pilot failed its rule. Explains the result, decides nothing.",
        "force_by_contact_length": {
            "pushes": force_by_length(pushes), "rollouts": force_by_length(rollouts),
        },
    }  # fmt: skip
    for sensors in SENSORS:
        for length in (1, 2, 4, 8, 16, 32):
            for name, windows in data.items():
                part = thin(windows, equal)
                low, high = part.target.min(0), part.target.max(0)
                network = np.clip(cross_predict(Probe(sensors, length), part), low, high)
                linear = ridge_predict(part, sensors, length)
                entry = result.setdefault(f"{name}, {sensors}", {}).setdefault(str(length), {})
                entry["linear"] = _public(score(part, linear))
                entry["network, limited to the range"] = _public(score(part, network))
                if length == HISTORY:
                    entry["linear"]["distinguishability"] = distinguishability(part, linear)
    return result


# --- Dataset size --------------------------------------------------------------------------------


def learning_curve(
    paths: Sequence[str | Path], sizes: Sequence[int], test_scenarios: int, repeats: int = 3
) -> dict[str, Any]:
    """Probe error on fixed unseen scenarios against the number of scenarios it learned from."""
    windows = object_shift_windows(load_shards(paths), HISTORY, noise_seed=1)
    groups = np.unique(windows.group)
    test = groups[-test_scenarios:]
    pool = groups[:-test_scenarios]
    if max(sizes) > len(pool):
        raise ValueError(f"{len(pool)} scenarios are available for fitting, not {max(sizes)}")
    unseen = windows.take(np.isin(windows.group, test))
    curve: dict[str, Any] = {}
    for size in sizes:
        errors = []
        for repeat in range(repeats):
            chosen = np.random.default_rng([size, repeat]).permutation(pool)[:size]
            fit = windows.take(np.isin(windows.group, chosen))
            predicted = Probe().fit_predict(fit, unseen, seed=repeat)
            errors.append(np.sqrt(np.mean((predicted - unseen.target) ** 2, axis=0)))
        curve[str(size)] = {
            "mass_error": float(np.mean(errors, 0)[0]),
            "friction_error": float(np.mean(errors, 0)[1]),
            "spread": [float(v) for v in np.std(errors, 0)],
        }
    steps = {}
    chosen_size = None
    for small, large in zip(sizes[:-1], sizes[1:], strict=True):
        gain = {
            k: 1 - curve[str(large)][k] / curve[str(small)][k]
            for k in ("mass_error", "friction_error")
        }
        steps[f"{small} -> {large}"] = gain
        if chosen_size is None and max(gain.values()) < CURVE_TOLERANCE:
            chosen_size = small
    # Validation: how many scenarios until the error estimate itself is known to within 5%?
    sums, counts = _group_table(unseen, predicted)
    rng = np.random.default_rng(0)
    precision = {}
    for size in (12, 24, 48, 96, 192):
        rows = rng.integers(0, len(counts), (2000, size))
        estimates = np.sqrt(sums[rows].sum(1) / counts[rows].sum(1)[:, None])
        precision[str(size)] = [float(v) for v in estimates.std(0) / estimates.mean(0)]
    enough = [int(s) for s, v in precision.items() if max(v) <= VALIDATION_STANDARD_ERROR]
    return {
        "tolerance": CURVE_TOLERANCE,
        "test_scenarios": test_scenarios,
        "log_errors_by_scenarios": curve,
        "improvement_per_doubling": steps,
        "chosen_training_scenarios": chosen_size,
        "relative_standard_error_by_validation_scenarios": precision,
        "chosen_validation_scenarios": min(enough) if enough else None,
    }
