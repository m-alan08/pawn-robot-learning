"""The frozen benchmark splits: which dynamics and which seeds each kind of data may use.

Splits are separated by explicit parameter values, not only by seed. ``validate`` derives what
training covers (per-parameter range, values, and which parameters shift together) and checks:

- **validation** lies inside the training ranges, at configurations training never uses, and only
  shifts parameters together that training also shifts together;
- **heldout / extrapolation** moves one parameter clearly outside its training range;
- **heldout / composition** uses only values seen in training, in a combination of shifted
  parameters training never contains (training pairs mass with friction and gain with delay, but
  never an object parameter with an actuation parameter);
- **heldout / combined_extrapolation** moves at least two parameters outside their ranges;
- **id_test** reuses the nominal and training configurations with fresh seeds. It is the
  in-distribution reference that held-out error is compared with, not an out-of-distribution test.

Three kinds of seed are kept apart: *environment* seeds choose the initial object position and
goal; the *rollout* seed drives randomness in the behaviour policy; the *data-sampling* seed
drives shuffling when a dataset is read.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from pawm.dynamics import PARAMETER_NAMES, DynamicsParams
from pawm.env import ENV_ID

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLITS = ROOT / "configs/pawm/splits_v1.json"
SPLIT_NAMES = ("nominal", "train", "validation", "id_test", "heldout", "smoke")
USES = ("training", "model_selection", "evaluation", "smoke")
HELDOUT_GROUPS = ("extrapolation", "composition", "combined_extrapolation")
ENV_SEED_RANGE = (7_000_000, 8_000_000)
# Environment seeds set aside for earlier evaluations of the base policies (PROVENANCE.md). The
# benchmark stays clear of them, so its results are independent of those.
RESERVED_SEED_RANGES = {
    "pilot": (3_000_000, 3_500_000),
    "validation": (3_500_000, 4_000_000),
    "heldout": (4_000_000, 5_000_000),
}
# An extrapolated value must clear the training range by this fraction of the range's width.
EXTRAPOLATION_MARGIN = 0.1


class SplitError(ValueError):
    pass


@dataclass(frozen=True)
class SplitConfig:
    group: str
    params: DynamicsParams

    @property
    def disturbance_id(self) -> str:
        return self.params.disturbance_id


@dataclass(frozen=True)
class Split:
    name: str
    uses: tuple[str, ...]
    configs: tuple[SplitConfig, ...]
    env_seed_block: tuple[int, int]
    seed_allocation: str  # "per_config": disjoint seeds per configuration; "shared": paired
    rollout_seed: int
    data_sampling_seed: int

    @property
    def ids(self) -> set[str]:
        return {c.disturbance_id for c in self.configs}

    def env_seeds(self, config_index: int, episodes: int) -> list[int]:
        low, high = self.env_seed_block
        if not 0 <= config_index < len(self.configs):
            raise SplitError(f"{self.name} has no configuration {config_index}")
        capacity = high - low
        if self.seed_allocation == "per_config":
            capacity //= len(self.configs)
            low += config_index * capacity
        if not 1 <= episodes <= capacity:
            raise SplitError(
                f"{self.name} has {capacity} seeds per configuration, {episodes} requested"
            )
        return list(range(low, low + episodes))


@dataclass(frozen=True)
class Splits:
    name: str
    version: int
    env_id: str
    splits: dict[str, Split]
    digest: str  # SHA-256 of the parsed file, independent of formatting

    def __getitem__(self, name: str) -> Split:
        if name not in self.splits:
            raise SplitError(f"unknown split {name!r}; choose from {sorted(self.splits)}")
        return self.splits[name]


def _keys(where: str, values: Any, required: set[str], optional: frozenset[str] = frozenset()):
    if not isinstance(values, dict):
        raise SplitError(f"{where} must be an object")
    missing, unknown = required - set(values), set(values) - required - optional
    if missing or unknown:
        raise SplitError(f"{where}: missing {sorted(missing)}, unknown {sorted(unknown)}")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_split(name: str, raw: Any, parsed: dict[str, Split]) -> Split:
    where = f"split {name!r}"
    required = {"uses", "env_seeds", "seed_allocation", "rollout_seed", "data_sampling_seed"}
    _keys(where, raw, required, frozenset({"groups", "configs_from"}))
    if ("groups" in raw) == ("configs_from" in raw):
        raise SplitError(f"{where} needs exactly one of groups or configs_from")
    if "groups" in raw:
        configs = tuple(
            SplitConfig(group, DynamicsParams.from_dict(values))
            for group, entries in raw["groups"].items()
            for values in entries
        )
    else:
        unknown = [source for source in raw["configs_from"] if source not in parsed]
        if unknown:
            raise SplitError(f"{where}: configs_from needs splits defined earlier, not {unknown}")
        configs = tuple(
            SplitConfig(f"{source}/{c.group}", c.params)
            for source in raw["configs_from"]
            for c in parsed[source].configs
        )
    if not configs:
        raise SplitError(f"{where} has no configurations")
    if not raw["uses"] or not set(raw["uses"]) <= set(USES):
        raise SplitError(f"{where}: uses must be a non-empty subset of {USES}")
    if raw["seed_allocation"] not in ("per_config", "shared"):
        raise SplitError(f"{where}: seed_allocation must be per_config or shared")
    block = raw["env_seeds"]
    if not (isinstance(block, list) and len(block) == 2 and all(map(_is_int, block))):
        raise SplitError(f"{where}: env_seeds must be [low, high)")
    for key in ("rollout_seed", "data_sampling_seed"):
        if not _is_int(raw[key]) or raw[key] < 0:
            raise SplitError(f"{where}: {key} must be a non-negative integer")
    return Split(
        name, tuple(raw["uses"]), configs, (block[0], block[1]), raw["seed_allocation"],
        raw["rollout_seed"], raw["data_sampling_seed"],
    )  # fmt: skip


@dataclass(frozen=True)
class TrainingSupport:
    """What the nominal and training configurations cover."""

    ranges: dict[str, tuple[float, float]]
    values: dict[str, frozenset[float]]
    shifted_together: frozenset[frozenset[str]]

    @classmethod
    def of(cls, configs: list[DynamicsParams]) -> TrainingSupport:
        values = {n: frozenset(float(getattr(c, n)) for c in configs) for n in PARAMETER_NAMES}
        return cls(
            {n: (min(v), max(v)) for n, v in values.items()},
            values,
            frozenset(c.shifted for c in configs),
        )

    def outside(self, params: DynamicsParams, margin: float = 0.0) -> frozenset[str]:
        """Parameters outside their training range by more than ``margin`` times its width."""
        result = set()
        for name, (low, high) in self.ranges.items():
            value, gap = getattr(params, name), margin * (high - low)
            if value < low - gap or value > high + gap:
                result.add(name)
        return frozenset(result)


def training_support(splits: Splits) -> TrainingSupport:
    return TrainingSupport.of(
        [c.params for name in ("nominal", "train") for c in splits[name].configs]
    )


def validate(splits: Splits) -> None:
    """Raise ``SplitError`` listing every way the splits break their contract."""
    problems: list[str] = []
    if splits.env_id != ENV_ID:
        problems.append(f"env_id must be {ENV_ID}")
    if tuple(splits.splits) != SPLIT_NAMES:
        raise SplitError(f"splits must be {SPLIT_NAMES} in that order, got {tuple(splits.splits)}")

    # Seeds: blocks are disjoint from each other and from every reserved range.
    for split in splits.splits.values():
        low, high = split.env_seed_block
        if not ENV_SEED_RANGE[0] <= low < high <= ENV_SEED_RANGE[1]:
            problems.append(f"{split.name}: environment seeds must lie in {ENV_SEED_RANGE}")
        for used_for, (used_low, used_high) in RESERVED_SEED_RANGES.items():
            if low < used_high and used_low < high:
                problems.append(
                    f"{split.name}: environment seeds overlap reserved {used_for!r} seeds"
                )
        if len(split.ids) != len(split.configs):
            problems.append(f"{split.name}: repeats a configuration")
    for x, y in combinations(splits.splits.values(), 2):
        if x.env_seed_block[0] < y.env_seed_block[1] and y.env_seed_block[0] < x.env_seed_block[1]:
            problems.append(f"{x.name} and {y.name} share environment seeds")
        if x.rollout_seed == y.rollout_seed or x.data_sampling_seed == y.data_sampling_seed:
            problems.append(f"{x.name} and {y.name} share a rollout or data-sampling seed")

    # Uses: only nominal and train may be trained on; held-out data is for evaluation only.
    expected_uses = {
        "nominal": ("training",), "train": ("training",), "validation": ("model_selection",),
        "id_test": ("evaluation",), "heldout": ("evaluation",), "smoke": ("smoke",),
    }  # fmt: skip
    for name, uses in expected_uses.items():
        if splits[name].uses != uses:
            problems.append(f"{name}: uses must be {list(uses)}")

    # Parameters.
    training = splits["nominal"].ids | splits["train"].ids
    if splits["nominal"].ids != {DynamicsParams().disturbance_id}:
        problems.append("nominal must hold exactly the nominal configuration")
    if splits["nominal"].ids & splits["train"].ids:
        problems.append("train repeats the nominal configuration")
    if splits["id_test"].ids != training:
        problems.append("id_test must hold exactly the nominal and training configurations")
    for a, b in (("validation", training), ("heldout", training),
                 ("heldout", splits["validation"].ids), ("smoke", splits["heldout"].ids),
                 ("smoke", splits["validation"].ids)):  # fmt: skip
        shared = splits[a].ids & b
        if shared:
            problems.append(f"{a} shares configurations with another split: {sorted(shared)}")

    support = training_support(splits)
    for config in splits["validation"].configs:
        if support.outside(config.params):
            problems.append(f"validation {config.disturbance_id} is outside the training range")
        if config.params.shifted not in support.shifted_together:
            problems.append(f"validation {config.disturbance_id} reveals a held-out combination")
    for config in splits["heldout"].configs:
        params, label = config.params, f"heldout/{config.group} {config.disturbance_id}"
        clear = support.outside(params, EXTRAPOLATION_MARGIN)
        if config.group == "extrapolation":
            if len(params.shifted) != 1 or clear != params.shifted:
                problems.append(f"{label} must move one parameter clearly out of range")
        elif config.group == "composition":
            seen = all(float(getattr(params, n)) in support.values[n] for n in PARAMETER_NAMES)
            if not seen:
                problems.append(f"{label} must use only values seen in training")
            if params.shifted in support.shifted_together:
                problems.append(f"{label} is a combination training already contains")
        elif config.group == "combined_extrapolation":
            if len(clear) < 2:
                problems.append(f"{label} must move two parameters clearly out of range")
        else:
            problems.append(f"{label}: unknown group, use one of {HELDOUT_GROUPS}")
    if problems:
        raise SplitError("invalid splits:\n" + "\n".join(f"  - {p}" for p in problems))


def canonical_digest(document: Any) -> str:
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def pin_path(path: Path) -> Path:
    return path.with_suffix(".sha256")


def parse_splits(document: Any) -> Splits:
    _keys("splits file", document, {"name", "version", "env_id", "splits"},
          frozenset({"description"}))  # fmt: skip
    parsed: dict[str, Split] = {}
    for name, raw in document["splits"].items():
        parsed[name] = _parse_split(name, raw, parsed)
    splits = Splits(
        document["name"], document["version"], document["env_id"], parsed,
        canonical_digest(document),
    )  # fmt: skip
    validate(splits)
    return splits


def load_splits(path: str | Path = DEFAULT_SPLITS) -> Splits:
    """Load, validate and check the file against its pinned digest (``<name>.sha256``)."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    splits = parse_splits(json.loads(path.read_text()))
    pin = pin_path(path)
    if not pin.is_file():
        raise SplitError(f"{path.name} has no pinned digest ({pin.name})")
    if pin.read_text().split()[0] != splits.digest:
        raise SplitError(
            f"{path.name} does not match its pinned digest. Published splits are frozen: put "
            "changes in a new version instead of editing this one."
        )
    return splits


def rollout_rng(rollout_seed: int, env_seed: int, policy_index: int) -> np.random.Generator:
    """The behaviour policy's generator for one episode. It does not depend on the dynamics, so
    configurations that share environment seeds also share exploration noise."""
    return np.random.default_rng(
        np.random.SeedSequence(rollout_seed, spawn_key=(env_seed, policy_index))
    )
