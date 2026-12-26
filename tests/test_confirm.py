"""The second pilot's study: fair inputs, the physics estimator, the rule and the dataset size."""

import numpy as np
import pytest

from pawm.confirm import (
    RULE,
    apply_rule,
    calibrated,
    force_balance,
    learning_curve,
    smallest_sufficient,
    with_force_vectors,
)
from pawm.dataset import DatasetUseError
from pawm.identifiability import (
    LOOKALIKES,
    WIDTH,
    Windows,
    distinguishability,
    load_shards,
    object_shift_windows,
)
from pawm.sustained import collect_pushes

V2 = "configs/pawm/sustained_v2.json"


@pytest.fixture(scope="module")
def pushes(tmp_path_factory):
    out = tmp_path_factory.mktemp("confirm") / "pilot"
    collect_pushes("pilot", 12, out, V2)
    return out


def test_recovered_force_vectors_equal_the_recorded_ones(pushes):
    recorded = with_force_vectors(load_shards([pushes]))
    assert len(recorded) == 11  # nominal gain and delay only
    params, a = recorded[3]
    without = {k: v for k, v in a.items() if k != "robot_force"}
    again = with_force_vectors([(params, without)])
    assert np.array_equal(again[0][1]["robot_force"], a["robot_force"])


def test_force_vectors_that_do_not_belong_to_the_motion_are_refused(pushes):
    params, a = with_force_vectors(load_shards([pushes]))[0]
    changed = {k: v.copy() for k, v in a.items() if k != "robot_force"}
    changed["commanded_action"][40:60] = 0
    with pytest.raises(RuntimeError, match="did not repeat"):
        with_force_vectors([(params, changed)])


def test_force_balance_recovers_mass_and_friction(pushes):
    shards = with_force_vectors(load_shards([pushes]))
    for seed in (None, 1):
        estimates = force_balance(shards, seed)
        assert len(estimates) == 11 * 12
        for k in (0, 1):
            assert np.corrcoef(estimates.values[:, 0, k], estimates.target[:, k])[0, 1] > 0.6
        assert calibrated(estimates).shape == estimates.target.shape


def test_neither_estimator_sees_the_table_force(pushes):
    shards = with_force_vectors(load_shards([pushes]))
    changed = []
    for params, a in shards:
        b = {k: v.copy() for k, v in a.items()}
        b["table_force"] *= 3
        b["contact"][:] = 0
        b["step_contact"][:, :3] *= 3
        changed.append((params, b))
    before, after = (object_shift_windows(s, vectors=True) for s in (shards, changed))
    assert before.values.shape[2] == WIDTH["vector"]
    assert np.array_equal(before.values, after.values)
    assert np.array_equal(force_balance(shards).values, force_balance(changed).values)


def test_true_values_rank_every_lookalike_pair_correctly():
    pairs = np.log(np.array([p for pair in LOOKALIKES for p in pair]))
    index = np.arange(len(pairs))
    windows = Windows(np.zeros((4, 1, 1)), np.ones((4, 1), bool), pairs, index, index)
    result = distinguishability(windows, pairs + 0.0)
    assert [v for k, v in result.items() if k.startswith("mass")] == [1.0, 1.0]


def _result(window=0.3, window_low=0.2, episode=0.3, episode_low=0.2, ratio=1.0, low=0.5):
    gain = {"mass_r2_gain": window, "interval": [window_low, 0.6]}
    return {
        "window_gain_over_best_rollout_probe": {
            "linear": gain, "network": {"mass_r2_gain": 0.4, "interval": [0.3, 0.5]},
        },
        "episode_gain": {"mass_r2_gain": episode, "interval": [episode_low, 0.6]},
        "force_ratio": {
            "pushes": {"ratio_to_spread_between_contacts": ratio, "interval": [ratio - 0.1, 2]},
            "rollouts": {"ratio_to_spread_between_contacts": 0.2, "interval": [0.1, 0.3]},
        },
        "window_probes": {
            "pushes": {
                "linear": {"mass": {"r2_interval": [low, 0.7]}},
                "network": {"mass": {"r2_interval": [0.6, 0.7]}},
            }
        },
    }  # fmt: skip


@pytest.mark.parametrize(
    ("changes", "proceed"),
    [
        ({}, True),
        ({"window": 0.14}, False),
        ({"window_low": -0.01}, False),
        ({"episode": 0.14}, False),
        ({"episode_low": -0.01}, False),
        ({"ratio": 0.35}, False),
        ({"low": 0.29}, False),
    ],
)
def test_every_check_is_needed_to_go_ahead(changes, proceed):
    assert apply_rule(_result(**changes))["proceed"] is proceed
    assert RULE["window_r2_gain"] == RULE["episode_r2_gain"] == 0.15


def test_a_curve_that_is_flat_once_and_then_improves_is_not_finished():
    sizes = (12, 24, 48, 96)
    assert smallest_sufficient(sizes, [0.2, 0.04, 0.01]) == 24
    assert smallest_sufficient(sizes, [0.04, 0.2, 0.01]) == 48
    assert smallest_sufficient(sizes, [0.2, 0.01, 0.06]) is None


def test_the_size_is_chosen_from_unseen_training_scenarios_only(pushes, tmp_path):
    curve = learning_curve([pushes], (2, 4, 8), test_scenarios=4, repeats=1)
    assert set(curve["errors_by_scenarios"]) == {"2", "4", "8"}
    assert set(curve["improvement_per_doubling"]) == {"2 -> 4", "4 -> 8"}
    with pytest.raises(ValueError, match="8 scenarios"):
        learning_curve([pushes], (16,), test_scenarios=4)
    collect_pushes("validation", 1, tmp_path / "validation", V2)
    with pytest.raises(DatasetUseError):
        learning_curve([tmp_path / "validation"], (1,), test_scenarios=1)
