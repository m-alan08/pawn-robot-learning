"""PAWM datasets: schema, episode boundaries, action bookkeeping, integrity and split use."""

import hashlib
import json
import shutil

import numpy as np
import pytest

from pawm.cli import PUSH_CHECKPOINTS, main
from pawm.collect import CollectionConfig, CollectionError, PolicyConfig, collect
from pawm.dataset import (
    NODE_FIELDS,
    SCHEMA,
    STEP_FIELDS,
    DatasetError,
    DatasetUseError,
    DatasetWriter,
    Episode,
    TransitionDataset,
    combine,
    epoch_batches,
    leakage_problems,
    read_manifest,
    read_shard,
)
from pawm.dynamics import PARAMETER_NAMES, DynamicsParams
from pawm.env import make_pawm_env
from pawm.paths import checkpoint_path
from pawm.splits import load_splits, rollout_rng
from pawm.state import MARKOV_COMMANDED, POLICY_OBSERVATION, PartialObservabilityError
from pawm.validation import dataset_problems, replay

SPLITS = load_splits()
RANDOM = PolicyConfig("random")
HORIZON = 50
needs_checkpoint = pytest.mark.skipif(
    not checkpoint_path(PUSH_CHECKPOINTS[0]).is_file(),
    reason="frozen checkpoints are not in $PAWM_DATA_DIR (docs/DATA.md)",
)


def random_dataset(split, out, episodes=1):
    collect(CollectionConfig(f"test_{split}", split, episodes, RANDOM), out)
    return out


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return tmp_path_factory.mktemp("pawm")


@pytest.fixture(scope="module")
def smoke(root):
    return random_dataset("smoke", root / "smoke", episodes=2)


@pytest.fixture(scope="module")
def nominal(root):
    return random_dataset("nominal", root / "nominal", episodes=3)


@pytest.fixture(scope="module")
def validation(root):
    return random_dataset("validation", root / "validation")


def rewrite(source, target, change):
    """A copy of a dataset with ``change(arrays)`` applied to its last shard and every hash
    recomputed, so that only the content rules can notice."""
    manifest = read_manifest(source)
    last = len(manifest["configs"]) - 1
    header = {k: manifest[k] for k in ("split", "splits", "provenance")}
    writer = DatasetWriter(target, header)
    for index, entry in enumerate(manifest["configs"]):
        a = read_shard(source, entry)
        if index == last:
            change(a)
        episodes = []
        for k in range(len(a["length"])):
            nodes = a["node_episode_id"] == a["episode_id"][k]
            steps = a["step_episode_id"] == a["episode_id"][k]
            episodes.append(Episode(
                int(a["env_seed"][k]), int(a["policy_index"][k]),
                {n: a[n][nodes] for n in NODE_FIELDS}, {n: a[n][steps] for n in STEP_FIELDS},
            ))  # fmt: skip
        writer.add({n: entry[n] for n in ("disturbance_id", "group", "dynamics")}, episodes)
    writer.finish()
    return target


# --- schema, shapes and metadata ---------------------------------------------------------------


def test_a_collected_dataset_is_valid(smoke):
    assert dataset_problems(smoke) == []


def test_schema_and_shapes(smoke):
    manifest = read_manifest(smoke)
    assert manifest["episodes"] == 2 * len(SPLITS["smoke"].configs)
    assert manifest["transitions"] == manifest["episodes"] * HORIZON
    for entry in manifest["configs"]:
        arrays = read_shard(smoke, entry)
        for name, (dtype, shape) in SCHEMA.items():
            assert arrays[name].dtype.str == dtype and arrays[name].shape[1:] == shape
            assert manifest["arrays"][name] == {"dtype": dtype, "row_shape": list(shape)}
        assert len(arrays["observation"]) == 2 * (HORIZON + 1)
        assert len(arrays["reward"]) == 2 * HORIZON


def test_metadata_identifies_the_run(smoke):
    manifest = read_manifest(smoke)
    provenance = manifest["provenance"]
    assert provenance["env_id"] == "FetchPush-v4"
    assert all(provenance["packages"][p] for p in ("mujoco", "gymnasium-robotics", "numpy"))
    assert "commit" in provenance["git"] and provenance["source_is_committed"] in (True, False)
    assert len(provenance["nominal_model_sha256"]) == 64
    assert manifest["splits"]["digest"] == SPLITS.digest
    assert set(manifest["seeds"]) == {
        "env_seed_block", "env_seed_allocation", "rollout_seed", "data_sampling_seed",
    }  # fmt: skip
    assert "not sufficient" in manifest["policy"]["limitation"]
    for entry, config in zip(manifest["configs"], SPLITS["smoke"].configs, strict=True):
        assert entry["dynamics"] == config.params.to_dict()
    joints = manifest["joint_layout"]
    assert sum(len(j["qpos"]) for j in joints.values()) == NODE_FIELDS["qpos"][1][0]
    assert sum(len(j["qvel"]) for j in joints.values()) == NODE_FIELDS["qvel"][1][0]


def test_collection_repeats_exactly(smoke, tmp_path):
    again = random_dataset("smoke", tmp_path / "again", episodes=2)
    assert read_manifest(again)["content_sha256"] == read_manifest(smoke)["content_sha256"]


# --- transitions and episode boundaries --------------------------------------------------------


def test_transitions_match_an_independent_recording(smoke):
    """Step the environment by hand and compare with the rows the dataset returns."""
    rows = TransitionDataset.load(smoke, "smoke").transitions()
    index = 5
    split = SPLITS["smoke"]
    params, seed = split.configs[index].params, split.env_seeds(index, 2)[1]
    env = make_pawm_env(params)
    observation, _ = env.reset(seed=seed)
    rng = rollout_rng(split.rollout_seed, seed, 0)
    mine = (rows["disturbance_id"] == params.disturbance_id) & (rows["env_seed"] == seed)
    assert mine.sum() == HORIZON
    for t, row in enumerate(np.flatnonzero(mine)):
        action = rng.uniform(-1, 1, 4).astype(np.float32)
        after, reward, _, truncated, _ = env.step(action)
        assert rows["timestep"][row] == t
        np.testing.assert_array_equal(rows["observation"][row], observation["observation"])
        np.testing.assert_array_equal(rows["next_observation"][row], after["observation"])
        np.testing.assert_array_equal(rows["next_achieved_goal"][row], after["achieved_goal"])
        np.testing.assert_array_equal(rows["commanded_action"][row], action)
        assert rows["reward"][row] == reward and rows["truncated"][row] == truncated
        np.testing.assert_array_equal(rows["dynamics"][row], params.vector())
        observation = after
    env.close()


def test_transitions_do_not_cross_episodes(smoke):
    rows = TransitionDataset.load(smoke, "smoke").transitions()
    same = rows["episode_id"][1:] == rows["episode_id"][:-1]
    assert same.sum() == len(same) - (len(np.unique(rows["episode_id"])) - 1)
    for name in ("observation", "qpos", "qvel", "delay_buffer"):
        before, after = rows[name][1:], rows[f"next_{name}"][:-1]
        np.testing.assert_array_equal(before[same], after[same])
    # The last row of an episode leads to its own final state, not to the next episode's start.
    assert np.all(np.any(rows["qpos"][1:][~same] != rows["next_qpos"][:-1][~same], axis=1))
    np.testing.assert_array_equal(rows["truncated"], rows["timestep"] == HORIZON - 1)
    np.testing.assert_array_equal(rows["timestep"][1:][~same], 0)
    first = rows["timestep"] == 0
    np.testing.assert_array_equal(rows["delay_buffer"][first], 0)


def test_transitions_support_episodes_of_different_lengths(tmp_path):
    rng = np.random.default_rng(0)

    def episode(length):
        def fill(schema, rows):
            return {n: np.asarray(rng.integers(0, 2, (rows, *shape)), dtype)
                    for n, (dtype, shape) in schema.items()}  # fmt: skip

        steps = fill(STEP_FIELDS, length)
        steps["timestep"] = np.arange(length, dtype="<i4")
        nodes = fill(NODE_FIELDS, length + 1)
        nodes["qpos"][:, 0] = 1000 * length + np.arange(length + 1)
        return Episode(length, 0, nodes, steps)

    writer = DatasetWriter(tmp_path / "d", {"split": {"name": "smoke", "uses": ["smoke"]}})
    params = DynamicsParams()
    entry = {"disturbance_id": params.disturbance_id, "dynamics": params.to_dict()}
    writer.add(entry, [episode(n) for n in (3, 1, 5)])
    writer.finish()
    rows = TransitionDataset.load(tmp_path / "d", "smoke").transitions()
    assert rows["episode_id"].tolist() == [0] * 3 + [1] + [2] * 5
    np.testing.assert_array_equal(rows["next_qpos"][:, 0], rows["qpos"][:, 0] + 1)
    np.testing.assert_array_equal(rows["qpos"][:, 0], 1000 * rows["env_seed"] + rows["timestep"])


# --- commanded and executed actions, and the simulator -------------------------------------------


def test_commanded_and_executed_actions_are_stored_separately(smoke):
    rows = TransitionDataset.load(smoke, "smoke").transitions()
    gain, delay = (rows["dynamics"][:, PARAMETER_NAMES.index(n)]
                   for n in ("action_gain", "action_delay_steps"))  # fmt: skip
    plain = (gain == 1) & (delay == 0)
    np.testing.assert_array_equal(rows["executed_action"][plain], rows["commanded_action"][plain])
    assert np.all(np.any(rows["executed_action"] != rows["commanded_action"], axis=1)[~plain])
    # With a delay, what is executed comes from the queue recorded in the state.
    queued = delay > 0
    np.testing.assert_allclose(
        rows["executed_action"][queued],
        gain[queued, None] * rows["delay_buffer"][queued, 0],
        rtol=1e-6,
    )


def test_replaying_the_recording_is_exact(smoke):
    errors = replay(smoke)
    assert errors["episode"] == 0.0
    assert errors["one_step"] == 0.0
    assert errors["one_step_without_warmstart"] < 1e-4


def swap_actions(a):
    a["commanded_action"], a["executed_action"] = a["executed_action"], a["commanded_action"]


CORRUPTIONS = {
    "actions swapped": (swap_actions, "executed actions do not follow"),
    "delay buffer lost": (lambda a: a["delay_buffer"].fill(0), "delay buffers do not follow"),
    "reward changed": (lambda a: a["reward"].__setitem__(3, 5), "sparse reward"),
    "held-out seed": (lambda a: a["env_seed"].__setitem__(0, 7_500_000), "environment seeds"),
    "goal moved": (lambda a: a["desired_goal"].__setitem__((7, 0), 0), "goal changes"),
    "early truncation": (lambda a: a["truncated"].__setitem__(5, True), "truncation is not"),
    "wrong achieved goal": (lambda a: a["achieved_goal"].__setitem__((4, 2), 0), "object position"),
}


@pytest.mark.parametrize("name", CORRUPTIONS)
def test_validation_catches_wrong_contents(name, smoke, tmp_path):
    change, message = CORRUPTIONS[name]
    problems = dataset_problems(rewrite(smoke, tmp_path / "bad", change))
    assert any(message in p for p in problems), problems


def test_an_unchanged_rewrite_is_valid(smoke, tmp_path):
    assert dataset_problems(rewrite(smoke, tmp_path / "copy", lambda a: None)) == []


# --- integrity ---------------------------------------------------------------------------------


def test_damaged_files_are_refused(smoke, tmp_path):
    copy = shutil.copytree(smoke, tmp_path / "shard")
    shard = next((copy / "shards").iterdir())
    data = bytearray(shard.read_bytes())
    data[len(data) // 2] ^= 1
    shard.write_bytes(data)
    with pytest.raises(DatasetError, match="SHA-256"):
        TransitionDataset.load(copy, "smoke")

    copy = shutil.copytree(smoke, tmp_path / "manifest")
    text = (copy / "manifest.json").read_text()
    (copy / "manifest.json").write_text(text.replace('"smoke"', '"training"'))
    with pytest.raises(DatasetError, match="manifest"):
        TransitionDataset.load(copy, "training")


def test_existing_datasets_are_not_overwritten(smoke):
    before = (smoke / "manifest.json").read_bytes()
    with pytest.raises(DatasetError, match="already exists"):
        random_dataset("smoke", smoke)
    assert (smoke / "manifest.json").read_bytes() == before


def test_an_interrupted_collection_leaves_nothing_behind(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(DatasetWriter, "finish", fail)
    with pytest.raises(KeyboardInterrupt):
        random_dataset("smoke", tmp_path / "d")
    assert list(tmp_path.iterdir()) == []


# --- use restrictions and leakage ----------------------------------------------------------------


def test_data_opens_only_for_the_uses_of_its_split(smoke, nominal, validation):
    assert TransitionDataset.load(nominal, "training").purpose == "training"
    assert TransitionDataset.load(validation, "model_selection").purpose == "model_selection"
    for path, purpose in ((validation, "training"), (nominal, "evaluation"), (smoke, "training")):
        with pytest.raises(DatasetUseError, match="not for"):
            TransitionDataset.load(path, purpose)
    with pytest.raises(DatasetUseError, match="purpose must be"):
        TransitionDataset.load(nominal, "anything")


def test_heldout_collection_needs_an_explicit_flag(tmp_path):
    with pytest.raises(CollectionError, match="final evaluation only"):
        random_dataset("heldout", tmp_path / "heldout")
    assert list(tmp_path.iterdir()) == []


def test_combine_refuses_mixed_or_repeated_data(nominal, validation):
    training = TransitionDataset.load(nominal, "training")
    with pytest.raises(DatasetUseError, match="same purpose"):
        combine([training, TransitionDataset.load(validation, "model_selection")])
    with pytest.raises(DatasetError, match="twice"):
        combine([training, training])


def test_combine_keeps_episodes_apart(root, nominal):
    train = random_dataset("train", root / "train")
    both = combine([TransitionDataset.load(p, "training") for p in (nominal, train)])
    rows = both.transitions()
    assert len(both) == len(rows["reward"]) == (3 + 18) * HORIZON
    assert len(np.unique(rows["episode_id"])) == 3 + 18


def test_leakage_check(smoke, nominal, validation, tmp_path):
    assert leakage_problems([nominal, validation, smoke]) == []
    renamed = tmp_path / "copy"
    manifest = read_manifest(nominal)
    manifest["split"]["name"] = "validation"
    writer = DatasetWriter(renamed, {k: manifest[k] for k in ("split", "splits", "provenance")})
    writer.finish()
    shutil.copytree(nominal / "shards", renamed / "shards", dirs_exist_ok=True)
    text = json.dumps(manifest)
    (renamed / "manifest.json").write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    (renamed / "manifest.sha256").write_text(f"{digest}  manifest.json")
    problems = leakage_problems([nominal, renamed])
    for what in ("configurations", "environment seeds", "initial states", "later states"):
        assert any(what in p for p in problems)


# --- model inputs --------------------------------------------------------------------------------


def test_insufficient_states_are_refused_unless_accepted(smoke):
    data = TransitionDataset.load(smoke, "smoke")
    with pytest.raises(PartialObservabilityError, match="pending commands"):
        data.model_arrays(POLICY_OBSERVATION)
    accepted = data.model_arrays(POLICY_OBSERVATION, accept_partial_observability=True)
    assert accepted["state"].shape == (len(data), 25)


def test_markov_inputs(smoke):
    data = TransitionDataset.load(smoke, "smoke")
    arrays = data.model_arrays(MARKOV_COMMANDED)
    rows = data.transitions()
    assert arrays["state"].shape == arrays["next_state"].shape == (len(data), 22 + 21 + 20)
    np.testing.assert_array_equal(arrays["action"], rows["commanded_action"])
    np.testing.assert_array_equal(arrays["dynamics"], rows["dynamics"])
    np.testing.assert_array_equal(arrays["next_state"][:, :22], rows["next_qpos"])


def test_batches_are_a_function_of_the_data_sampling_seed():
    def order(seed, epoch):
        return np.concatenate(list(epoch_batches(103, 10, seed, epoch)))

    np.testing.assert_array_equal(order(1, 0), order(1, 0))
    assert not np.array_equal(order(1, 0), order(1, 1))
    assert not np.array_equal(order(1, 0), order(2, 0))
    np.testing.assert_array_equal(np.sort(order(1, 0)), np.arange(103))


# --- policies and the command line ----------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        {"kind": "sac_her"},
        {"kind": "random", "checkpoints": ("fetch_push_fp32_seed0",)},
        {"kind": "random", "exploration_std": 0.1},
        {"kind": "other"},
    ],
)
def test_invalid_policies_are_refused(values):
    with pytest.raises(CollectionError):
        PolicyConfig(**values)


def test_a_missing_checkpoint_is_an_error_not_a_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("PAWM_DATA_DIR", str(tmp_path / "empty"))
    policy = PolicyConfig("sac_her", (PUSH_CHECKPOINTS[0],))
    with pytest.raises(RuntimeError, match="does not exist"):
        collect(CollectionConfig("test", "smoke", 1, policy), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_smoke_command(tmp_path, capsys):
    assert main(["smoke", "--out", str(tmp_path / "smoke")]) == 0
    dataset = tmp_path / "smoke/smoke_random_a"
    assert main(["validate", str(dataset)]) == 0
    capsys.readouterr()
    assert main(["leakage", str(dataset), str(tmp_path / "smoke/smoke_random_b")]) == 1


def test_other_commands(tmp_path, capsys):
    assert main(["splits"]) == 0
    assert json.loads(capsys.readouterr().out)["digest"] == SPLITS.digest
    assert main(["model", "--friction", "0.7"]) == 0
    assert json.loads(capsys.readouterr().out)["changed_model_fields"] == ["geom_friction"]
    config = "configs/pawm/collect/train.json"
    assert main(["collect", "--config", config, "--out", str(tmp_path / "x"), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["episodes"] == 1800
    assert not (tmp_path / "x").exists()
    assert main(["rollout", "--policy", "random", "--delay", "2"]) == 0
    with pytest.raises(ValueError, match="held out"):
        main(["rollout", "--policy", "random", "--mass", "0.5"])


@needs_checkpoint
@pytest.mark.parametrize("policy", PUSH_CHECKPOINTS)
def test_nominal_policy_rollout_matches_the_original_evaluator(policy, capsys):
    assert main(["rollout", "--policy", policy]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["matches_reference_evaluator"] and result["repeat_is_bit_identical"]
