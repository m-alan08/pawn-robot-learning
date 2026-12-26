"""Collects the sustained-push datasets: matched scripted pushes under different dynamics.

A *scenario* is an environment seed (initial cube position) and a push plan. Every configuration
of a role runs the same scenarios. Configurations that share gain and delay also receive exactly
the same commands: the first of them runs the pusher, the others replay what it issued. Episodes of
one scenario then differ only in mass and friction.

Roles are defined in ``configs/pawm/sustained_v*.json``. They take their configurations from the
nominal, train and validation splits and cannot refer to ``heldout`` or ``id_test``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pawm.collect import run_episode
from pawm.dataset import PUSH_SCHEMA_VERSION, DatasetWriter
from pawm.dynamics import NOMINAL, DynamicsParams
from pawm.env import make_pawm_env
from pawm.provenance import collect_provenance
from pawm.push import PHASES, PROFILES, TARGET_CONTACT_STEPS, PlanError, Pusher, PushPlan, plan_push
from pawm.splits import (
    ENV_SEED_RANGE,
    RESERVED_SEED_RANGES,
    ROOT,
    SplitConfig,
    SplitError,
    Splits,
    canonical_digest,
    load_splits,
)
from pawm.state import STEP_CONTACT_NAMES, joint_layout

DESIGN = "sustained_push"
DEFAULT_DESIGN = ROOT / "configs/pawm/sustained_v1.json"
# role -> (splits it may take configurations from, the split its data counts as, its uses)
ROLES: dict[str, tuple[set[str], str, tuple[str, ...]]] = {
    "pilot": ({"nominal", "train"}, "smoke", ("smoke",)),
    "train": ({"nominal", "train"}, "train", ("training",)),
    "validation": ({"validation"}, "validation", ("model_selection",)),
}
ROBOT_CONTACT = STEP_CONTACT_NAMES.index("object_robot_fraction")


@dataclass(frozen=True)
class Role:
    name: str
    counts_as: str
    uses: tuple[str, ...]
    configs: tuple[SplitConfig, ...]
    env_seed_block: tuple[int, int]


@dataclass(frozen=True)
class Scenario:
    number: int
    env_seed: int
    plan: PushPlan


def actuation(params: DynamicsParams) -> tuple[float, int]:
    return params.action_gain, params.action_delay_steps


@dataclass(frozen=True)
class SustainedDesign:
    file: str
    digest: str
    splits: Splits
    max_episode_steps: int
    plan_seed: int
    targets: tuple[int, ...]  # planned contact steps, in rotation
    profiles: tuple[int, ...]  # indices into PROFILES, in rotation
    roles: dict[str, Role]

    @classmethod
    def load(
        cls, path: str | Path = DEFAULT_DESIGN, splits: Splits | None = None
    ) -> SustainedDesign:
        path = Path(path) if Path(path).is_absolute() else ROOT / path
        raw = json.loads(path.read_text())
        splits = splits or load_splits(raw["splits"])
        if set(raw["roles"]) != set(ROLES):
            raise SplitError(f"the design needs exactly the roles {sorted(ROLES)}")
        roles = {}
        for name, entry in raw["roles"].items():
            sources, counts_as, uses = ROLES[name]
            if set(entry["configs_from"]) != sources or tuple(entry["uses"]) != uses:
                raise SplitError(f"role {name!r} must take {sorted(sources)} and allow {uses}")
            configs = tuple(
                SplitConfig(f"{s}/{c.group}", c.params)
                for s in entry["configs_from"]
                for c in splits[s].configs
            )
            low, high = entry["env_seeds"]
            roles[name] = Role(name, counts_as, uses, configs, (low, high))
        taken = [s.env_seed_block for s in splits.splits.values()] + [
            *RESERVED_SEED_RANGES.values()
        ]
        for role in roles.values():
            low, high = role.env_seed_block
            if not ENV_SEED_RANGE[0] <= low < high <= ENV_SEED_RANGE[1]:
                raise SplitError(f"role {role.name!r}: seeds must lie in {ENV_SEED_RANGE}")
            if any(low < b and a < high for a, b in taken):
                raise SplitError(f"role {role.name!r}: seeds overlap another block")
            taken.append(role.env_seed_block)
        file = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        targets = tuple(raw.get("targets", TARGET_CONTACT_STEPS))
        if set(targets) != set(TARGET_CONTACT_STEPS):
            raise SplitError(f"targets must cover {TARGET_CONTACT_STEPS}")
        profiles = tuple(PROFILES.index(p) for p in raw.get("profiles", PROFILES[:3]))
        return cls(file, canonical_digest(raw), splits, raw["max_episode_steps"], raw["plan_seed"],
                   targets, profiles, roles)  # fmt: skip

    def role(self, name: str) -> Role:
        if name not in self.roles:
            raise SplitError(f"no role {name!r}; sustained pushes exist for {sorted(self.roles)}")
        return self.roles[name]

    def scenarios(self, role: Role, count: int) -> list[Scenario]:
        """The first ``count`` scenarios. A longer list starts with a shorter one. Target durations
        and speed profiles rotate; seeds whose cube leaves no room for the push are skipped."""
        env = make_pawm_env(NOMINAL)
        found: list[Scenario] = []
        try:
            for seed in range(*role.env_seed_block):
                if len(found) == count:
                    return found
                number = len(found)
                observation, _ = env.reset(seed=seed)
                rng = np.random.default_rng(np.random.SeedSequence([self.plan_seed, seed]))
                target = self.targets[number % len(self.targets)]
                profile = self.profiles[number // len(self.targets) % len(self.profiles)]
                cube = np.array(observation["achieved_goal"][:2])
                try:
                    plan = plan_push(cube, target, profile, rng)
                except PlanError:
                    continue
                found.append(Scenario(number, seed, plan))
        finally:
            env.close()
        if len(found) == count:
            return found
        raise SplitError(f"role {role.name!r} has seeds for {len(found)} scenarios, not {count}")


def contact_runs(touching: np.ndarray) -> np.ndarray:
    """For each step, for how many steps up to and including it contact has been unbroken."""
    runs = np.zeros(len(touching), dtype=np.int32)
    for t, now in enumerate(touching):
        runs[t] = (runs[t - 1] if t else 0) + 1 if now else 0
    return runs


def replay_actor(commands: np.ndarray) -> Callable[..., np.ndarray]:
    issued = iter(commands)
    return lambda observation, goal, rng: next(issued)


def collect_pushes(
    role_name: str, scenarios: int, out: str | Path, design_file: str | Path = DEFAULT_DESIGN
) -> dict[str, Any]:
    """Run ``scenarios`` pushes in every configuration of a role; returns the manifest."""
    design = SustainedDesign.load(design_file)
    role = design.role(role_name)
    planned = design.scenarios(role, scenarios)
    env = make_pawm_env(max_episode_steps=design.max_episode_steps, contact_vectors=True)
    header = {
        "name": f"{DESIGN}_{role.name}",
        "design": DESIGN,
        "design_file": design.file,
        "design_digest": design.digest,
        "role": role.name,
        "scenarios": scenarios,
        "split": {"name": role.counts_as, "uses": list(role.uses)},
        "splits": {
            "file": "configs/pawm/splits_v1.json",
            "version": design.splits.version,
            "digest": design.splits.digest,
        },
        "seeds": {
            "env_seed_block": list(role.env_seed_block),
            "env_seed_allocation": "shared",
            "plan_seed": design.plan_seed,
        },
        "policy": {
            "kind": "scripted_push",
            "phases": PHASES,
            "profiles": PROFILES,
            "limitation": None,
        },  # fmt: skip
        "joint_layout": joint_layout(env.raw.model),
        "provenance": collect_provenance(env, design.plan_seed),
    }
    writer = DatasetWriter(Path(out), header, PUSH_SCHEMA_VERSION)
    rng = np.random.default_rng(0)  # the pusher does not use it
    issued: dict[tuple[tuple[float, int], int], tuple[np.ndarray, list[int]]] = {}
    try:
        for entry in role.configs:
            env.set_dynamics(entry.params)
            episodes = []
            for scenario in planned:
                key = (actuation(entry.params), scenario.number)
                if key in issued:
                    commands, phases = issued[key]
                    episode = run_episode(env, replay_actor(commands), scenario.env_seed, rng)
                else:
                    pusher = Pusher(scenario.plan)
                    episode = run_episode(env, pusher, scenario.env_seed, rng)
                    phases = pusher.phases
                    issued[key] = episode.steps["commanded_action"], phases
                runs = contact_runs(episode.steps["step_contact"][:, ROBOT_CONTACT] > 0)
                episode.steps |= {"contact_run": runs, "phase": np.array(phases)}
                episode.push = {
                    "scenario": scenario.number,
                    "contact_steps": runs.max(),
                    "target_contact_steps": scenario.plan.target_contact_steps,
                    "profile": scenario.plan.profile,
                    "heading": scenario.plan.heading,
                    "lateral_offset": scenario.plan.lateral_offset,
                    "tip_height": scenario.plan.tip_height,
                    "speed": scenario.plan.speed,
                }
                episodes.append(episode)
            writer.add(
                {
                    "disturbance_id": entry.disturbance_id,
                    "group": entry.group,
                    "dynamics": entry.params.to_dict(),
                    "effective_sliding_friction": env.patch.effective_friction(),
                    "pushes_started": int(
                        sum((e.steps["phase"] == PHASES.index("push")).any() for e in episodes)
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


def push_problems(a: dict[str, np.ndarray], scenarios: list[Scenario]) -> list[str]:
    """Checks one shard against the scenarios its design assigns."""
    checks = {
        "the environment seeds are not the ones the design assigns": np.array_equal(
            a["env_seed"], [s.env_seed for s in scenarios]
        ),
        "the plans are not the ones the design assigns": np.array_equal(
            a["scenario"], [s.number for s in scenarios]
        )
        and all(
            np.array_equal(a[n], [getattr(s.plan, n) for s in scenarios])
            for n in ("target_contact_steps", "profile", "heading", "lateral_offset",
                      "tip_height", "speed")
        ),
    }  # fmt: skip
    touching = a["step_contact"][:, ROBOT_CONTACT] > 0
    starts = np.concatenate([[0], np.cumsum(a["length"])])
    runs = [contact_runs(touching[i:j]) for i, j in zip(starts[:-1], starts[1:], strict=True)]
    checks["contact durations do not follow from the contacts"] = np.array_equal(
        a["contact_run"], np.concatenate(runs)
    ) and np.array_equal(a["contact_steps"], [r.max() for r in runs])
    return [name for name, passed in checks.items() if not passed]
