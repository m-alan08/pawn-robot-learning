"""PAWM splits: frozen, explicit, and free of parameter or seed leakage."""

import copy
import json

import pytest

from pawm.collect import CollectionConfig
from pawm.dynamics import NOMINAL, PARAMETER_NAMES, DynamicsError, DynamicsParams
from pawm.splits import (
    DEFAULT_SPLITS,
    HELDOUT_GROUPS,
    RESERVED_SEED_RANGES,
    ROOT,
    SPLIT_NAMES,
    SplitError,
    load_splits,
    parse_splits,
    pin_path,
    rollout_rng,
    training_support,
)

SPLITS = load_splits()
DOCUMENT = json.loads(DEFAULT_SPLITS.read_text())


def config(mass=2.0, friction=1.0, gain=1.0, delay=0):
    return DynamicsParams(mass, friction, gain, delay).to_dict()


def test_training_never_touches_validation_or_heldout():
    training = SPLITS["nominal"].ids | SPLITS["train"].ids
    assert not training & SPLITS["validation"].ids
    assert not training & SPLITS["heldout"].ids
    assert not SPLITS["validation"].ids & SPLITS["heldout"].ids
    for name in SPLIT_NAMES:
        assert ("training" in SPLITS[name].uses) == (name in ("nominal", "train"))


def test_environment_seeds_are_disjoint_everywhere():
    blocks = sorted(s.env_seed_block for s in SPLITS.splits.values())
    for (_, high), (low, _) in zip(blocks, blocks[1:], strict=False):
        assert high <= low
    assert blocks[0][0] >= max(high for _, high in RESERVED_SEED_RANGES.values())


def test_heldout_is_out_of_distribution_by_parameters():
    support = training_support(SPLITS)
    groups: dict[str, list[DynamicsParams]] = {g: [] for g in HELDOUT_GROUPS}
    for c in SPLITS["heldout"].configs:
        groups[c.group].append(c.params)
    assert all(groups.values())
    assert all(len(support.outside(p)) == 1 for p in groups["extrapolation"])
    assert all(len(support.outside(p)) >= 2 for p in groups["combined_extrapolation"])
    # Compositions stay inside every training range but pair object with actuation shifts.
    objects, actuation = set(PARAMETER_NAMES[:2]), set(PARAMETER_NAMES[2:])
    for params in groups["composition"]:
        assert not support.outside(params)
        assert params.shifted & objects and params.shifted & actuation
    for name in ("train", "validation"):
        for c in SPLITS[name].configs:
            assert not (c.params.shifted & objects and c.params.shifted & actuation)
    # Every parameter is extrapolated on its own at least once.
    assert {next(iter(p.shifted)) for p in groups["extrapolation"]} == set(PARAMETER_NAMES)


def edit(action):
    document = copy.deepcopy(DOCUMENT)
    action(document["splits"])
    return document


LEAKS = {
    "training uses a held-out configuration": (
        lambda s: s["train"]["groups"]["single"].append(config(mass=0.5)), "heldout"),
    "training uses a validation configuration": (
        lambda s: s["train"]["groups"]["single"].append(config(mass=1.25)), "validation shares"),
    "training pairs object and actuation shifts": (
        lambda s: s["train"]["groups"]["single"].append(config(mass=1.5, gain=0.85)),
        "combination training already contains"),
    "validation reveals a held-out combination": (
        lambda s: s["validation"]["groups"]["single"].append(config(mass=1.25, delay=2)),
        "reveals a held-out combination"),
    "validation leaves the training range": (
        lambda s: s["validation"]["groups"]["single"].append(config(friction=0.6)),
        "outside the training range"),
    "an extrapolation is barely outside": (
        lambda s: s["heldout"]["groups"]["extrapolation"].append(config(friction=0.69)),
        "clearly out of range"),
    "a composition uses an unseen value": (
        lambda s: s["heldout"]["groups"]["composition"].append(config(mass=1.7, gain=0.7)),
        "only values seen in training"),
    "seed blocks overlap": (
        lambda s: s["validation"].update(env_seeds=[7_290_000, 7_400_000]), "share environment"),
    "seeds reach a reserved range": (
        lambda s: s["nominal"].update(env_seeds=[4_900_000, 7_100_000]), "reserved"),
    "heldout is allowed for training": (
        lambda s: s["heldout"].update(uses=["training"]), "heldout: uses must be"),
    "rollout seeds are shared": (
        lambda s: s["train"].update(rollout_seed=8_000_000), "share a rollout"),
    "a configuration repeats": (
        lambda s: s["validation"]["groups"]["single"].append(config(mass=1.25)), "repeats"),
}  # fmt: skip


@pytest.mark.parametrize("name", LEAKS)
def test_leaks_are_refused(name):
    action, message = LEAKS[name]
    with pytest.raises(SplitError, match=message):
        parse_splits(edit(action))


def test_parameters_must_be_explicit_and_plausible():
    def drop(splits):
        del splits["train"]["groups"]["single"][0]["action_delay_steps"]

    with pytest.raises(DynamicsError, match="exactly the keys"):
        parse_splits(edit(drop))
    with pytest.raises(DynamicsError, match="object_mass_kg"):
        bad = {**config(), "object_mass_kg": 9.0}
        parse_splits(edit(lambda s: s["heldout"]["groups"]["extrapolation"].append(bad)))


def test_published_splits_are_frozen(tmp_path):
    path = tmp_path / "splits_v1.json"
    path.write_text(json.dumps(DOCUMENT))
    with pytest.raises(SplitError, match="no pinned digest"):
        load_splits(path)
    pin_path(path).write_text(pin_path(DEFAULT_SPLITS).read_text())
    assert load_splits(path).digest == SPLITS.digest  # formatting does not matter
    changed = edit(lambda s: s["train"]["groups"]["single"].append(config(mass=1.6)))
    path.write_text(json.dumps(changed))
    with pytest.raises(SplitError, match="frozen"):
        load_splits(path)


def test_seed_assignment():
    train, validation = SPLITS["train"], SPLITS["validation"]
    seeds = [s for k in range(len(train.configs)) for s in train.env_seeds(k, 50)]
    assert len(set(seeds)) == len(seeds)  # training: every episode starts differently
    assert validation.env_seeds(0, 5) == validation.env_seeds(3, 5)  # evaluation: paired
    for split in SPLITS.splits.values():
        low, high = split.env_seed_block
        assert all(low <= s < high for s in split.env_seeds(len(split.configs) - 1, 20))
    with pytest.raises(SplitError, match="requested"):
        train.env_seeds(0, 1_000_000)


def test_rollout_generator_depends_on_each_seed():
    draws = {k: rollout_rng(*k).random() for k in [(1, 2, 0), (1, 3, 0), (2, 2, 0), (1, 2, 1)]}
    assert len(set(draws.values())) == 4
    assert rollout_rng(1, 2, 0).random() == draws[1, 2, 0]


@pytest.mark.parametrize("path", sorted((ROOT / "configs/pawm/collect").glob("*.json")),
                         ids=lambda p: p.stem)  # fmt: skip
def test_collection_configs_are_valid(path):
    config = CollectionConfig.load(path)
    splits = load_splits(config.splits)
    split = splits[config.split]
    split.env_seeds(len(split.configs) - 1, config.episodes_per_config)
    assert config.name == f"pawm_{path.stem}"
    assert NOMINAL.disturbance_id in splits["nominal"].ids
