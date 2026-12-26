"""Command line of the PAWM benchmark (``uv run pawm --help``)."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from pawm.base_policy.checkpoint import (
    deterministic_policy_function,
    load_policy,
)
from pawm.base_policy.reference_eval import run_episode as reference_episode
from pawm.collect import (
    Actor,
    CollectionConfig,
    collect,
    random_actor,
    run_episode,
    sac_actor,
)
from pawm.confirm import confirm, learning_curve
from pawm.dataset import Episode, leakage_problems, read_manifest
from pawm.dynamics import BOUNDS, NOMINAL, DynamicsParams
from pawm.env import make_pawm_env
from pawm.envs.factory import make_env
from pawm.identifiability import describe, followup, study
from pawm.paths import checkpoint_path
from pawm.provenance import collect_provenance
from pawm.splits import DEFAULT_SPLITS, ROOT, SplitError, load_splits, rollout_rng
from pawm.sustained import DEFAULT_DESIGN, collect_pushes
from pawm.validation import dataset_problems, replay

PUSH_CHECKPOINTS = [f"fetch_push_fp32_seed{k}" for k in range(3)]
SMOKE_CONFIG = ROOT / "configs/pawm/collect/{}.json"


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2))


def show_splits(path: Path) -> dict[str, Any]:
    splits = load_splits(path)
    return {
        "name": splits.name,
        "version": splits.version,
        "digest": splits.digest,
        "splits": {
            s.name: {
                "uses": list(s.uses),
                "env_seeds": list(s.env_seed_block),
                "configs": [f"{c.group}: {c.disturbance_id}" for c in s.configs],
            }
            for s in splits.splits.values()
        },
    }


def show_model(params: DynamicsParams) -> dict[str, Any]:
    """What applying ``params`` changes in the live model, and what identifies the setup."""
    env = make_pawm_env(params)
    try:
        env.reset(seed=0)
        patch = env.patch
        before, after = patch.pristine, patch.expected
        return {
            "disturbance_id": params.disturbance_id,
            "bounds": {n: [b.low, b.high, b.reason] for n, b in BOUNDS.items()},
            "geoms_with_changed_friction": {
                "object0": patch.object_geom,
                "table0 (unnamed geom)": patch.table_geom,
            },
            "changed_model_fields": sorted(
                n for n in before if not np.array_equal(before[n], after[n])
            ),
            "effective_sliding_friction": patch.effective_friction(),
            "provenance": collect_provenance(env, seed=0),
        }
    finally:
        env.close()


def trajectory_digest(episode: Episode) -> str:
    digest = hashlib.sha256()
    for name in ("observation", "qpos", "qvel"):
        digest.update(episode.nodes[name].tobytes())
    digest.update(episode.steps["executed_action"].tobytes())
    return digest.hexdigest()


def rollout(params: DynamicsParams, policy: str, env_seed: int) -> dict[str, Any]:
    """One noise-free episode, run in two fresh environments that must agree bit for bit. For a
    nominal policy episode the result is also compared with the policies' original evaluation
    loop, which knows nothing about dynamics shifts."""
    if params.disturbance_id in load_splits()["heldout"].ids:
        raise SplitError(f"{params.disturbance_id} is held out; it cannot be used for rollouts")
    actor: Actor = random_actor if policy == "random" else sac_actor(policy, 0.0)[0]
    runs = []
    for _ in range(2):
        env = make_pawm_env(params)
        runs.append(run_episode(env, actor, env_seed, rollout_rng(0, env_seed, 0)))
        env.close()
    digests = [trajectory_digest(r) for r in runs]
    episode = runs[0]
    goal, final = episode.nodes["desired_goal"][-1], episode.nodes["achieved_goal"][-1]
    result = {
        "disturbance_id": params.disturbance_id,
        "policy": policy,
        "env_seed": env_seed,
        "final_success": bool(episode.steps["is_success"][-1]),
        "final_distance_m": float(np.linalg.norm(final - goal)),
        "episode_return": float(episode.steps["reward"].sum()),
        "trajectory_sha256": digests[0],
        "repeat_is_bit_identical": digests[0] == digests[1],
    }
    if policy != "random" and params == NOMINAL:
        frozen = load_policy(checkpoint_path(policy))
        plain = make_env(frozen.env_config)
        reference = reference_episode(
            plain, deterministic_policy_function(frozen.actor), frozen.normalizer, env_seed
        )
        plain.close()
        result["matches_reference_evaluator"] = (
            reference.final_distance == result["final_distance_m"]
            and reference.episode_return == result["episode_return"]
        )
    return result


def check_dataset(path: Path, replay_episodes: int) -> dict[str, Any]:
    report: dict[str, Any] = {"dataset": str(path), "problems": dataset_problems(path)}
    if replay_episodes:
        report["replay_max_abs_error"] = replay(path, replay_episodes)
    return report


def smoke(directory: Path) -> dict[str, Any]:
    """Collect, validate, replay and repeat; with the policy too if its checkpoint is present."""
    configs = ["smoke_random"]
    if checkpoint_path(PUSH_CHECKPOINTS[0]).is_file():
        configs.append("smoke_policy")
    report: dict[str, Any] = {}
    for name in configs:
        config = CollectionConfig.load(str(SMOKE_CONFIG).format(name))
        first, second = (collect(config, directory / f"{name}_{k}") for k in "ab")
        checked = check_dataset(directory / f"{name}_a", replay_episodes=1)
        errors = checked["replay_max_abs_error"]
        report[name] = {
            "transitions": first["transitions"],
            "problems": checked["problems"],
            "replay_max_abs_error": errors,
            "repeat_is_identical": first["content_sha256"] == second["content_sha256"],
        }
        report[name]["passed"] = (
            not checked["problems"]
            and report[name]["repeat_is_identical"]
            and errors["episode"] == errors["one_step"] == 0.0
        )
    report["policy_checked"] = "smoke_policy" in configs
    report["passed"] = all(report[name]["passed"] for name in configs)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)

    def dynamics(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--mass", type=float, default=NOMINAL.object_mass_kg, help="kg")
        sub.add_argument("--friction", type=float, default=NOMINAL.table_friction)
        sub.add_argument("--gain", type=float, default=NOMINAL.action_gain)
        sub.add_argument("--delay", type=int, default=NOMINAL.action_delay_steps, help="steps")

    sub = subs.add_parser("splits", help="validate and list the frozen splits")
    sub.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    dynamics(subs.add_parser("model", help="show what a dynamics setting changes in MuJoCo"))
    sub = subs.add_parser("rollout", help="run one episode twice and check it repeats exactly")
    sub.add_argument("--policy", choices=["random", *PUSH_CHECKPOINTS], default=PUSH_CHECKPOINTS[0])
    sub.add_argument("--env-seed", type=int, default=7_900_000)
    dynamics(sub)
    sub = subs.add_parser("collect", help="collect one split into a new dataset")
    sub.add_argument("--config", type=Path, required=True)
    sub.add_argument("--out", type=Path, required=True)
    sub.add_argument("--episodes-per-config", type=int, help="override the configured number")
    sub.add_argument("--dry-run", action="store_true", help="only show what would be collected")
    sub.add_argument("--allow-heldout", action="store_true", help="for the final evaluation only")
    sub = subs.add_parser("collect-pushes", help="collect matched sustained pushes")
    sub.add_argument("--role", choices=["pilot", "train", "validation"], required=True)
    sub.add_argument("--scenarios", type=int, required=True, help="pushes per configuration")
    sub.add_argument("--out", type=Path, required=True)
    sub.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    sub = subs.add_parser("describe", help="contact durations and tipping in datasets")
    sub.add_argument("datasets", type=Path, nargs="+")
    sub = subs.add_parser("study", help="compare how identifiable mass and friction are")
    sub.add_argument("--pushes", type=Path, nargs="+", required=True)
    sub.add_argument("--rollouts", type=Path, nargs="+", required=True)
    sub.add_argument("--contacts", type=int, default=400, help="contacts to re-simulate")
    sub.add_argument("--out", type=Path, required=True, help="JSON file for the results")
    sub = subs.add_parser("study-followup", help="explain a study's result (decides nothing)")
    sub.add_argument("--pushes", type=Path, nargs="+", required=True)
    sub.add_argument("--rollouts", type=Path, nargs="+", required=True)
    sub.add_argument("--out", type=Path, required=True, help="JSON file for the results")
    sub = subs.add_parser("confirm", help="second pilot: compare with the gripper force vector")
    sub.add_argument("--pushes", type=Path, nargs="+", required=True)
    sub.add_argument("--rollouts", type=Path, nargs="+", required=True)
    sub.add_argument("--out", type=Path, required=True, help="JSON file for the results")
    sub = subs.add_parser("curve", help="choose the dataset size from a learning curve")
    sub.add_argument("--pushes", type=Path, nargs="+", required=True)
    sub.add_argument("--sizes", type=int, nargs="+", required=True, help="numbers of scenarios")
    sub.add_argument("--test-scenarios", type=int, default=96)
    sub.add_argument("--out", type=Path, required=True, help="JSON file for the results")
    sub = subs.add_parser("validate", help="check a dataset's files, rules and physics")
    sub.add_argument("dataset", type=Path)
    sub.add_argument("--replay", type=int, default=1, help="episodes per configuration to re-run")
    sub = subs.add_parser("leakage", help="compare datasets of different splits")
    sub.add_argument("datasets", type=Path, nargs="+")
    sub = subs.add_parser("smoke", help="end-to-end check on a few episodes")
    sub.add_argument("--out", type=Path, help="keep the datasets here (default: temporary)")
    return parser


def main(arguments: list[str] | None = None) -> int:
    args = _parser().parse_args(arguments)
    if args.command in ("model", "rollout"):
        params = DynamicsParams(args.mass, args.friction, args.gain, args.delay)
    if args.command == "splits":
        _print(show_splits(args.splits))
    elif args.command == "model":
        _print(show_model(params))
    elif args.command == "rollout":
        result = rollout(params, args.policy, args.env_seed)
        _print(result)
        return int(
            not (result["repeat_is_bit_identical"]
                 and result.get("matches_reference_evaluator", True))
        )  # fmt: skip
    elif args.command == "collect":
        config = CollectionConfig.load(args.config)
        if args.episodes_per_config is not None:
            config = replace(config, episodes_per_config=args.episodes_per_config)
        split = load_splits(config.splits)[config.split]
        episodes = config.episodes_per_config * len(split.configs)
        plan = {"split": split.name, "configurations": len(split.configs), "episodes": episodes,
                "policy": config.policy.kind, "out": str(args.out)}  # fmt: skip
        if args.dry_run:
            _print(plan)
            return 0
        result = collect(config, args.out, allow_heldout=args.allow_heldout)
        _print({**plan, "transitions": result["transitions"],
                "content_sha256": result["content_sha256"],
                "source_is_committed": result["provenance"]["source_is_committed"],
                "limitation": result["policy"]["limitation"]})  # fmt: skip
    elif args.command == "collect-pushes":
        result = collect_pushes(args.role, args.scenarios, args.out, args.design)
        shown = {n: result[n] for n in ("role", "scenarios", "episodes", "transitions")}
        shown["content_sha256"] = result["content_sha256"]
        shown["source_is_committed"] = result["provenance"]["source_is_committed"]
        shown["pushes_started"] = sum(c["pushes_started"] for c in result["configs"])
        _print(shown)
    elif args.command == "describe":
        _print(describe(args.datasets))
    elif args.command == "study":
        result = study(args.pushes, args.rollouts, args.contacts)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        _print(result["gate"])
    elif args.command == "study-followup":
        result = followup(args.pushes, args.rollouts)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        _print(result["force_by_contact_length"])
    elif args.command == "confirm":
        result = confirm(args.pushes, args.rollouts)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        _print(result["rule"])
    elif args.command == "curve":
        result = learning_curve(args.pushes, args.sizes, args.test_scenarios)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        _print(result)
    elif args.command == "validate":
        report = check_dataset(args.dataset, args.replay)
        _print(report)
        return int(bool(report["problems"]))
    elif args.command == "leakage":
        if len(args.datasets) < 2:
            raise SystemExit("leakage needs at least two datasets")
        problems = leakage_problems(args.datasets)
        names = [read_manifest(d)["split"]["name"] for d in args.datasets]
        _print({"splits": names, "problems": problems})
        return int(bool(problems))
    elif args.command == "smoke":
        if args.out is None:
            with tempfile.TemporaryDirectory() as directory:
                report = smoke(Path(directory))
        else:
            args.out.mkdir(parents=True, exist_ok=False)
            report = smoke(args.out)
        _print(report)
        return int(not report["passed"])
    return 0
