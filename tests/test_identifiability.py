"""The study of how well mass and friction can be identified from contacts."""

import numpy as np
import pytest

from pawm.dataset import DatasetUseError, read_manifest, read_shard
from pawm.dynamics import DynamicsParams
from pawm.identifiability import (
    CHANGES,
    HISTORY,
    Probe,
    Windows,
    contacts,
    cross_predict,
    decide,
    describe,
    load_shards,
    object_shift_windows,
    ridge_predict,
    score,
    sensitivity,
)
from pawm.splits import load_splits, training_support
from pawm.sustained import collect_pushes


@pytest.fixture(scope="module")
def pushes(tmp_path_factory):
    out = tmp_path_factory.mktemp("study") / "pilot"
    collect_pushes("pilot", 6, out)
    return out


def test_the_study_changes_stay_inside_the_training_ranges():
    support = training_support(load_splits())
    assert not any(support.outside(params) for params, _ in CHANGES.values())


def test_validation_data_cannot_be_used_to_fit_or_tune(tmp_path):
    collect_pushes("validation", 1, tmp_path / "validation")
    with pytest.raises(DatasetUseError):
        load_shards([tmp_path / "validation"])
    assert describe([tmp_path / "validation"])["episodes"] == 10  # describing it is allowed


def test_replaying_a_contact_unchanged_gives_the_recorded_result(pushes):
    result = sensitivity([pushes], limit=12)
    assert result["replay_error_m"] == 0.0
    force = {n: c["median_force_change"] for n, c in result["changes"].items()}
    assert force["mass 1.0"] < force["mass 1.5"] < 0 < force["mass 2.4"]
    assert force["friction 0.7"] < 0


def test_windows_stay_inside_one_episode_and_leave_out_the_table_force(pushes):
    manifest = read_manifest(pushes)
    entry = manifest["configs"][0]
    a = read_shard(pushes, entry)
    params = DynamicsParams.from_dict(entry["dynamics"])
    windows = object_shift_windows([(params, a)])
    assert windows.values.shape[1:] == (HISTORY, 30)
    changed = {k: v.copy() for k, v in a.items()}
    changed["table_force"] *= 3
    changed["contact"][:] = 0
    changed["step_contact"][:, :3] *= 3  # cube on table
    assert np.array_equal(windows.values, object_shift_windows([(params, changed)]).values)
    other = {k: v.copy() for k, v in a.items()}
    other["qpos"][121:, 15:18] += 1.0  # every episode but the first
    first = windows.episode == 0
    moved = object_shift_windows([(params, other)])
    assert np.array_equal(windows.values[first], moved.values[: first.sum()])


def test_contacts_found_in_a_shard_match_the_recorded_durations(pushes):
    a = read_shard(pushes, read_manifest(pushes)["configs"][0])
    longest: dict[int, int] = {}
    for c in contacts(a):
        episode = int(a["step_episode_id"][c.first_step])
        longest[episode] = max(longest.get(episode, 0), c.length)
    assert list(longest.values()) == a["contact_steps"][a["contact_steps"] > 0].tolist()


def test_the_probe_finds_a_signal_and_does_not_invent_one():
    rng = np.random.default_rng(0)
    count = 1200
    group = np.repeat(np.arange(60), 20)
    target = rng.normal(size=(count, 2))
    values = rng.normal(size=(count, 4, 30)).astype(np.float32)
    present = np.ones((count, 4), dtype=bool)
    empty = Windows(values, present, target, group, group)
    informative = values.copy()
    informative[:, -1, 27:29] = target
    full = Windows(informative, present, target, group, group)
    probe = Probe("force", 4, training_steps=400)
    assert score(full, cross_predict(probe, full))["mass"]["r2"] > 0.7
    assert score(empty, cross_predict(probe, empty))["mass"]["r2"] < 0.05
    motion = Probe("motion", 4, training_steps=400)  # the signal is in the force features
    assert score(full, cross_predict(motion, full))["mass"]["r2"] < 0.05


def test_the_linear_probe_finds_a_signal_and_does_not_invent_one():
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(60), 20)
    target = rng.normal(size=(1200, 2))
    values = rng.normal(size=(1200, 4, 30)).astype(np.float32)
    present = np.ones((1200, 4), dtype=bool)
    empty = Windows(values, present, target, group, group)
    informative = values.copy()
    informative[:, -1, 27:29] = target
    full = Windows(informative, present, target, group, group)
    assert score(full, ridge_predict(full, "force", 4))["mass"]["r2"] > 0.7
    assert score(full, ridge_predict(full, "motion", 4))["mass"]["r2"] < 0.05
    assert score(empty, ridge_predict(empty, "force", 4))["mass"]["r2"] < 0.05


def _result(noise_gain: float, r2_gain: float, low: float) -> dict:
    def side(value: float) -> dict:
        spread = {s: [0.9 * value, 1.1 * value] for s in ("motion", "force")}
        both = {"motion": value, "force": value}
        change = {"signal_to_noise": both, "signal_to_noise_interval": spread}
        return {"changes": {"mass 1.5": change}}

    gap = {"mass_r2_gain": r2_gain, "interval": [low, r2_gain + 0.1]}
    compared = {"equal windows": gap, "against all rollouts": gap}
    return {
        "sensitivity": {"pushes": side(noise_gain), "rollouts": side(1.0)},
        "comparison": {"force, noise": compared, "motion, noise": compared},
    }


@pytest.mark.parametrize(
    ("noise_gain", "r2_gain", "low", "proceed"),
    [(3.0, 0.3, 0.1, True), (1.5, 0.3, 0.1, False), (3.0, 0.1, 0.05, False),
     (3.0, 0.3, -0.01, False)],
)  # fmt: skip
def test_collection_goes_ahead_only_if_every_check_passes(noise_gain, r2_gain, low, proceed):
    assert decide(_result(noise_gain, r2_gain, low))["proceed"] is proceed
