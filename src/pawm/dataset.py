"""The transition dataset: format, writer, reader and leakage check.

    <dataset>/
      manifest.json       what the data is: split, configurations, seeds, policy, versions, hashes
      manifest.sha256     digest of manifest.json
      shards/<k>_<disturbance id>.npz     one compressed NumPy archive per configuration

An episode of T steps stores T+1 *nodes* (states, at reset and after every step) and T *steps*
(actions and outcomes). Transition t joins step t with nodes t and t+1 of the same episode, so
``next_state`` is never stored twice and cannot come from another episode. A dataset holds one
split only. Archives contain no pickled objects.

Schema version 1 holds policy rollouts. Version 2 adds the fields of scripted pushes
(``PUSH_STEP_FIELDS``, ``PUSH_EPISODE_FIELDS``) and changes nothing else.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from pawm.base_policy.checkpoint import file_sha256
from pawm.dynamics import MAX_DELAY_STEPS, DynamicsParams
from pawm.env import ACTION_DIM
from pawm.splits import USES, Split
from pawm.state import (
    CONTACT_NAMES,
    GOAL_DIM,
    NQ,
    NV,
    OBSERVATION_DIM,
    STEP_CONTACT_NAMES,
    PartialObservabilityError,
    StateSpec,
)

SCHEMA_VERSION = 1
Field = tuple[str, tuple[int, ...]]  # dtype, shape of one row
NODE_FIELDS: dict[str, Field] = {
    "observation": ("<f8", (OBSERVATION_DIM,)),
    "achieved_goal": ("<f8", (GOAL_DIM,)),
    "desired_goal": ("<f8", (GOAL_DIM,)),
    "qpos": ("<f8", (NQ,)),
    "qvel": ("<f8", (NV,)),
    "qacc_warmstart": ("<f8", (NV,)),
    "delay_buffer": ("<f4", (MAX_DELAY_STEPS, ACTION_DIM)),
    "contact": ("<f8", (len(CONTACT_NAMES),)),
}
STEP_FIELDS: dict[str, Field] = {
    "timestep": ("<i4", ()),
    "commanded_action": ("<f4", (ACTION_DIM,)),
    "executed_action": ("<f4", (ACTION_DIM,)),
    "reward": ("<f4", ()),
    "terminated": ("|b1", ()),
    "truncated": ("|b1", ()),
    "is_success": ("|b1", ()),
    "step_contact": ("<f8", (len(STEP_CONTACT_NAMES),)),
}
EPISODE_FIELDS: dict[str, Field] = {
    "episode_id": ("<i8", ()),
    "env_seed": ("<i8", ()),
    "policy_index": ("<i4", ()),
    "length": ("<i4", ()),
}
# Which episode each node and step row belongs to: redundant with ``length``, for integrity.
INDEX_FIELDS: dict[str, Field] = {"node_episode_id": ("<i8", ()), "step_episode_id": ("<i8", ())}
SCHEMA = {**EPISODE_FIELDS, **NODE_FIELDS, **STEP_FIELDS, **INDEX_FIELDS}

PUSH_SCHEMA_VERSION = 2
PUSH_STEP_FIELDS: dict[str, Field] = {
    "robot_force": ("<f8", (3,)),  # mean force of the robot on the object, world frame, N
    "table_force": ("<f8", (3,)),  # the same for the table
    "robot_contact_point": ("<f8", (3,)),  # force-weighted, object frame, m; zero without contact
    "contact_run": ("<i4", ()),  # control steps of unbroken robot contact up to and with this one
    "phase": ("<i4", ()),  # index into push.PHASES
}
PUSH_EPISODE_FIELDS: dict[str, Field] = {
    "scenario": ("<i8", ()),  # same number: same initial state and plan
    "contact_steps": ("<i4", ()),  # longest unbroken robot contact in the episode
    "target_contact_steps": ("<i4", ()),
    "profile": ("<i4", ()),  # index into push.PROFILES
    "heading": ("<f8", ()),
    "lateral_offset": ("<f8", ()),
    "tip_height": ("<f8", ()),
    "speed": ("<f8", ()),
}
PUSH_SCHEMA = {**SCHEMA, **PUSH_STEP_FIELDS, **PUSH_EPISODE_FIELDS}


class DatasetError(RuntimeError):
    pass


class DatasetUseError(DatasetError):
    """A dataset was opened for a purpose its split does not allow."""


@dataclass
class Episode:
    env_seed: int
    policy_index: int
    nodes: dict[str, np.ndarray]  # each (T+1, ...)
    steps: dict[str, np.ndarray]  # each (T, ...)
    push: dict[str, Any] = field(default_factory=dict)  # PUSH_EPISODE_FIELDS, scripted pushes only


def content_digest(arrays: dict[str, np.ndarray]) -> str:
    """Digest of the array contents. Unlike the file hash it does not depend on zip timestamps,
    so two runs of the same collection can be compared."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = arrays[name]
        digest.update(f"{name}{value.dtype.str}{value.shape}".encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def schema_problems(arrays: dict[str, np.ndarray]) -> list[str]:
    push = "scenario" in arrays
    schema = PUSH_SCHEMA if push else SCHEMA
    if set(arrays) != set(schema):
        return [f"arrays differ from the schema: {sorted(set(arrays) ^ set(schema))}"]
    problems = []
    for name, (dtype, shape) in schema.items():
        value = arrays[name]
        if value.dtype.str != dtype or value.shape[1:] != shape:
            problems.append(f"{name} is {value.dtype.str}{value.shape[1:]}, not {dtype}{shape}")
        elif value.dtype.kind == "f" and not np.all(np.isfinite(value)):
            problems.append(f"{name} contains NaN or infinity")
    if problems:
        return problems
    lengths, ids = arrays["length"].astype(np.int64), arrays["episode_id"]
    if len(np.unique(ids)) != len(ids) or np.any(lengths < 1):
        problems.append("episode ids repeat or an episode is empty")
    step_names = [*STEP_FIELDS, *(PUSH_STEP_FIELDS if push else ())]
    for names, index, rows in ((NODE_FIELDS, "node_episode_id", lengths + 1),
                               (step_names, "step_episode_id", lengths)):  # fmt: skip
        if any(len(arrays[n]) != rows.sum() for n in names) or not np.array_equal(
            arrays[index], np.repeat(ids, rows)
        ):
            problems.append(f"{index} does not match the episode lengths")
    expected_steps = np.concatenate([np.arange(n) for n in lengths])
    if not problems and not np.array_equal(arrays["timestep"], expected_steps):
        problems.append("timesteps do not run from 0 to T-1 in every episode")
    return problems


class DatasetWriter:
    """Writes to ``<out>.partial`` and renames when finished, so an interrupted collection never
    looks like a dataset. Existing datasets are never overwritten."""

    def __init__(self, out: Path, header: dict[str, Any], version: int = SCHEMA_VERSION):
        self.out, self.header, self.version = out, header, version
        self.schema = {SCHEMA_VERSION: SCHEMA, PUSH_SCHEMA_VERSION: PUSH_SCHEMA}[version]
        self.partial = out.with_name(out.name + ".partial")
        for path in (self.out, self.partial):
            if path.exists():
                raise DatasetError(f"{path} already exists; choose a new output directory")
        (self.partial / "shards").mkdir(parents=True)
        self.configs: list[dict[str, Any]] = []
        self.episodes = 0
        self.transitions = 0

    def add(self, config: dict[str, Any], episodes: Sequence[Episode]) -> None:
        """Write one configuration's episodes. ``config`` needs a ``disturbance_id``."""
        ids = np.arange(self.episodes, self.episodes + len(episodes), dtype=np.int64)
        lengths = np.array([len(e.steps["timestep"]) for e in episodes], dtype=np.int64)
        raw: dict[str, Any] = {
            "episode_id": ids,
            "env_seed": [e.env_seed for e in episodes],
            "policy_index": [e.policy_index for e in episodes],
            "length": lengths,
            "node_episode_id": np.repeat(ids, lengths + 1),
            "step_episode_id": np.repeat(ids, lengths),
        }
        raw |= {n: np.concatenate([e.nodes[n] for e in episodes]) for n in NODE_FIELDS}
        raw |= {n: np.concatenate([e.steps[n] for e in episodes]) for n in STEP_FIELDS}
        if self.schema is PUSH_SCHEMA:
            raw |= {n: np.concatenate([e.steps[n] for e in episodes]) for n in PUSH_STEP_FIELDS}
            raw |= {n: [e.push[n] for e in episodes] for n in PUSH_EPISODE_FIELDS}
        arrays = {n: np.asarray(v, dtype=self.schema[n][0]) for n, v in raw.items()}
        problems = schema_problems(arrays)
        if problems:
            raise DatasetError(f"{config['disturbance_id']}: " + "; ".join(problems))
        name = f"shards/{len(self.configs):03d}_{config['disturbance_id']}.npz"
        with (self.partial / name).open("wb") as handle:
            np.savez_compressed(handle, **arrays)  # type: ignore[arg-type]
        self.configs.append({
            **config,
            "shard": name,
            "episodes": len(episodes),
            "transitions": int(lengths.sum()),
            "sha256": file_sha256(self.partial / name),
            "content_sha256": content_digest(arrays),
        })  # fmt: skip
        self.episodes += len(episodes)
        self.transitions += int(lengths.sum())

    def finish(self) -> dict[str, Any]:
        contents = "".join(c["content_sha256"] for c in self.configs)
        manifest = {
            "schema_version": self.version,
            **self.header,
            "episodes": self.episodes,
            "transitions": self.transitions,
            "content_sha256": hashlib.sha256(contents.encode()).hexdigest(),
            "contact_names": list(CONTACT_NAMES),
            "step_contact_names": list(STEP_CONTACT_NAMES),
            "arrays": {n: {"dtype": d, "row_shape": list(s)} for n, (d, s) in self.schema.items()},
            "configs": self.configs,
        }
        text = json.dumps(manifest, indent=2) + "\n"
        (self.partial / "manifest.json").write_text(text)
        digest = hashlib.sha256(text.encode()).hexdigest()
        (self.partial / "manifest.sha256").write_text(f"{digest}  manifest.json\n")
        self.partial.rename(self.out)
        return manifest

    def abort(self) -> None:
        shutil.rmtree(self.partial, ignore_errors=True)


def read_manifest(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not (path / "manifest.json").is_file() or not (path / "manifest.sha256").is_file():
        raise DatasetError(f"{path} is not a complete PAWM dataset (no manifest)")
    data = (path / "manifest.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != (path / "manifest.sha256").read_text().split()[0]:
        raise DatasetError(f"{path}/manifest.json does not match manifest.sha256")
    manifest = json.loads(data)
    if manifest.get("schema_version") not in (SCHEMA_VERSION, PUSH_SCHEMA_VERSION):
        raise DatasetError(f"{path} has schema version {manifest.get('schema_version')}")
    return manifest


def read_shard(path: Path, entry: dict[str, Any]) -> dict[str, np.ndarray]:
    """Load one shard after checking its hash, contents and schema."""
    file = path / entry["shard"]
    if not file.is_file() or file_sha256(file) != entry["sha256"]:
        raise DatasetError(f"{file} is missing or does not match its SHA-256")
    with np.load(file, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    problems = schema_problems(arrays)
    if content_digest(arrays) != entry["content_sha256"]:
        problems.append("the contents do not match content_sha256")
    if problems:
        raise DatasetError(f"{file}: " + "; ".join(problems))
    return arrays


@dataclass(frozen=True)
class Shard:
    params: DynamicsParams
    arrays: dict[str, np.ndarray]
    episode_offset: int = 0  # keeps episode ids unique after ``combine``


@dataclass(frozen=True)
class TransitionDataset:
    """Verified data opened for one purpose. Use ``load``; the purpose must be one the split
    allows, so held-out or validation data cannot be opened for training."""

    purpose: str
    shards: tuple[Shard, ...]
    manifests: tuple[dict[str, Any], ...]

    @classmethod
    def load(cls, path: str | Path, purpose: str) -> TransitionDataset:
        if purpose not in USES:
            raise DatasetUseError(f"purpose must be one of {USES}, got {purpose!r}")
        manifest = read_manifest(path)
        if purpose not in manifest["split"]["uses"]:
            raise DatasetUseError(
                f"{path} holds the {manifest['split']['name']!r} split, which may be used for "
                f"{manifest['split']['uses']}, not for {purpose!r}"
            )
        shards = tuple(
            Shard(DynamicsParams.from_dict(entry["dynamics"]), read_shard(Path(path), entry))
            for entry in manifest["configs"]
        )
        return cls(purpose, shards, (manifest,))

    @property
    def configs(self) -> list[DynamicsParams]:
        return [s.params for s in self.shards]

    def __len__(self) -> int:
        return sum(len(s.arrays["timestep"]) for s in self.shards)

    def transitions(self) -> dict[str, np.ndarray]:
        """One row per transition. Node fields appear as ``<name>`` and ``next_<name>``. The fields
        of scripted pushes appear only if every shard has them."""
        rows: dict[str, list[np.ndarray]] = {}
        push = all("scenario" in s.arrays for s in self.shards)
        for shard in self.shards:
            a = shard.arrays
            count = len(a["timestep"])
            # Episode k has k more nodes than steps before it, hence the shift by its rank.
            start = np.arange(count) + np.repeat(np.arange(len(a["length"])), a["length"])
            row = {n: a[n] for n in STEP_FIELDS}
            if push:
                row |= {n: a[n] for n in PUSH_STEP_FIELDS}
                row |= {n: np.repeat(a[n], a["length"]) for n in PUSH_EPISODE_FIELDS}
            for name in NODE_FIELDS:
                row[name], row[f"next_{name}"] = a[name][start], a[name][start + 1]
            row["episode_id"] = a["step_episode_id"] + shard.episode_offset
            row["env_seed"] = np.repeat(a["env_seed"], a["length"])
            row["policy_index"] = np.repeat(a["policy_index"], a["length"])
            row["dynamics"] = np.tile(shard.params.vector(), (count, 1))
            row["disturbance_id"] = np.full(count, shard.params.disturbance_id, dtype="<U64")
            for name, value in row.items():
                rows.setdefault(name, []).append(value)
        return {name: np.concatenate(values) for name, values in rows.items()}

    def model_arrays(
        self, spec: StateSpec, accept_partial_observability: bool = False
    ) -> dict[str, np.ndarray]:
        """``state``, ``action``, ``next_state`` (and ``dynamics``) for a one-step model.

        Raises ``PartialObservabilityError`` if ``spec`` leaves out something the next state
        depends on. Pass ``accept_partial_observability=True`` to state that the model handles a
        partially observable problem, for example with a history or an inferred context.
        """
        gaps = spec.missing_information(self.configs)
        if gaps and not accept_partial_observability:
            raise PartialObservabilityError(
                "these inputs do not determine the next state; missing:\n"
                + "\n".join(f"  - {gap}" for gap in gaps)
            )
        t = self.transitions()
        count = len(t["timestep"])
        result = {
            "state": np.concatenate([t[n].reshape(count, -1) for n in spec.fields], axis=1),
            "action": t[f"{spec.action}_action"],
            "next_state": np.concatenate(
                [t[f"next_{n}"].reshape(count, -1) for n in spec.fields], axis=1
            ),
        }
        if spec.dynamics:
            result["dynamics"] = t["dynamics"]
        return result


def combine(datasets: Sequence[TransitionDataset]) -> TransitionDataset:
    """Join datasets opened for the same purpose (e.g. nominal and train), after checking that
    they come from the same benchmark version and share no episodes."""
    if not datasets or len({d.purpose for d in datasets}) != 1:
        raise DatasetUseError("combine needs datasets opened for one and the same purpose")
    manifests = tuple(m for d in datasets for m in d.manifests)
    if len({(m["splits"]["digest"], m["provenance"]["nominal_model_sha256"])
            for m in manifests}) != 1:  # fmt: skip
        raise DatasetError("the datasets use different splits or simulator models")
    seen: set[tuple[str, int, int]] = set()
    shards, offset = [], 0
    for dataset in datasets:
        for shard in dataset.shards:
            a = shard.arrays
            keys = {
                (shard.params.disturbance_id, int(s), int(p))
                for s, p in zip(a["env_seed"], a["policy_index"], strict=True)
            }
            if keys & seen:
                raise DatasetError("the datasets contain the same episode twice")
            seen |= keys
            shards.append(Shard(shard.params, a, shard.episode_offset + offset))
        offset += sum(m["episodes"] for m in dataset.manifests)
    return TransitionDataset(datasets[0].purpose, tuple(shards), manifests)


def epoch_batches(
    count: int, batch_size: int, data_sampling_seed: int, epoch: int
) -> Iterator[np.ndarray]:
    """Shuffled row indices for one epoch; a function of the seed and the epoch only."""
    rng = np.random.default_rng(np.random.SeedSequence(data_sampling_seed, spawn_key=(epoch,)))
    order = rng.permutation(count)
    for start in range(0, count, batch_size):
        yield order[start : start + batch_size]


def split_header(split: Split) -> dict[str, Any]:
    return {"name": split.name, "uses": list(split.uses)}


def leakage_problems(paths: Sequence[str | Path]) -> list[str]:
    """Compare datasets of different splits: shared configurations, environment seeds, initial
    states or individual transitions. ``id_test`` may share configurations with the training
    splits (that is its purpose) and ``smoke`` data may reuse any but held-out ones; neither may
    share anything else.

    Datasets for the same use from different collections (policy rollouts and scripted pushes) may
    share configurations too, but no seeds or states, so that they can be combined."""
    contents: list[tuple[str, set[Any], set[Any], set[Any], set[Any]]] = []
    kinds: list[tuple[str, list[str]]] = []
    for path in paths:
        manifest = read_manifest(path)
        ids: set[str] = set()
        seeds: set[int] = set()
        initial: set[bytes] = set()
        rows: set[bytes] = set()
        for entry in manifest["configs"]:
            a = read_shard(Path(path), entry)
            ids.add(DynamicsParams.from_dict(entry["dynamics"]).disturbance_id)
            seeds |= set(a["env_seed"].tolist())
            state = np.concatenate([a["qpos"], a["qvel"], a["desired_goal"]], axis=1)
            starts = np.concatenate([[0], np.cumsum(a["length"] + 1)[:-1]])
            initial |= {state[i].tobytes() for i in starts}
            moved = np.setdiff1d(np.arange(len(state)), starts)
            rows |= {state[i].tobytes() for i in moved}
        contents.append((manifest["split"]["name"], ids, seeds, initial, rows))
        kinds.append((manifest.get("design", "policy_rollouts"), manifest["split"]["uses"]))
    problems = []
    reusable = {
        frozenset(pair)
        for pair in (
            ("nominal", "id_test"), ("train", "id_test"),
            ("nominal", "smoke"), ("train", "smoke"), ("id_test", "smoke"),
        )
    }  # fmt: skip
    for x, y in combinations(range(len(contents)), 2):
        (name_x, ids_x, *rest_x), (name_y, ids_y, *rest_y) = contents[x], contents[y]
        same_use = kinds[x][0] != kinds[y][0] and kinds[x][1] == kinds[y][1]
        if name_x == name_y and not same_use:
            problems.append(f"two datasets of the {name_x!r} split were given; compare splits")
            continue
        label = f"{name_x} and {name_y}"
        if ids_x & ids_y and not same_use and frozenset((name_x, name_y)) not in reusable:
            problems.append(f"{label} share configurations {sorted(ids_x & ids_y)}")
        for what, a_set, b_set in zip(
            ("environment seeds", "initial states", "later states"), rest_x, rest_y, strict=True
        ):
            if a_set & b_set:
                problems.append(f"{label} share {len(a_set & b_set)} {what}")
    return problems
