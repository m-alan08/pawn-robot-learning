"""Scripted sustained pushes: the plan, the pusher, matched collection and its safeguards."""

import json
from dataclasses import replace

import numpy as np
import pytest

from pawm import sustained
from pawm.collect import run_episode
from pawm.dataset import (
    DatasetUseError,
    TransitionDataset,
    leakage_problems,
    read_manifest,
    read_shard,
)
from pawm.dynamics import DynamicsParams
from pawm.env import make_pawm_env
from pawm.push import (
    GRIP_AREA,
    PHASES,
    PROFILES,
    TARGET_CONTACT_STEPS,
    Pusher,
    PushPlan,
    plan_push,
)
from pawm.splits import SplitError, load_splits
from pawm.sustained import SustainedDesign, actuation, collect_pushes, contact_runs
from pawm.validation import dataset_problems, replay

DESIGN = SustainedDesign.load()
SPLITS = load_splits()
RNG = np.random.default_rng(0)
G = 9.81


@pytest.fixture(scope="module")
def pilot(tmp_path_factory):
    out = tmp_path_factory.mktemp("push") / "pilot"
    collect_pushes("pilot", 4, out)
    return out


@pytest.fixture(scope="module")
def validation(tmp_path_factory):
    out = tmp_path_factory.mktemp("push") / "validation"
    collect_pushes("validation", 4, out)
    return out


def push(params: DynamicsParams, plan: PushPlan, seed: int = 7_800_000):
    env = make_pawm_env(params, max_episode_steps=DESIGN.max_episode_steps, contact_vectors=True)
    pusher = Pusher(plan)
    episode = run_episode(env, pusher, seed, RNG)
    env.close()
    return episode, np.array(pusher.phases)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_no_role_can_use_heldout_or_id_test_data(version):
    design = SustainedDesign.load(f"configs/pawm/sustained_{version}.json")
    held_out = SPLITS["heldout"]
    training = SPLITS["nominal"].ids | SPLITS["train"].ids
    assert {c.disturbance_id for c in design.role("train").configs} == training
    assert {c.disturbance_id for c in design.role("pilot").configs} == training
    assert {c.disturbance_id for c in design.role("validation").configs} == SPLITS["validation"].ids
    for role in design.roles.values():
        assert not {c.disturbance_id for c in role.configs} & held_out.ids
        for split in SPLITS.splits.values():
            low, high = split.env_seed_block
            assert role.env_seed_block[1] <= low or high <= role.env_seed_block[0]
    for name in ("heldout", "id_test"):
        with pytest.raises(SplitError, match="no role"):
            design.role(name)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["roles"]["train"].update(configs_from=["nominal", "heldout"]), "must take"),
        (lambda d: d["roles"]["validation"].update(configs_from=["id_test"]), "must take"),
        (lambda d: d["roles"]["validation"].update(uses=["training"]), "must take"),
        (lambda d: d["roles"].update(heldout=d["roles"]["pilot"]), "exactly the roles"),
        (lambda d: d["roles"]["train"].update(env_seeds=[7_500_000, 7_500_100]), "overlap"),
        (lambda d: d["roles"]["pilot"].update(env_seeds=[7_600_000, 7_600_100]), "overlap"),
    ],
)
def test_a_design_that_breaks_the_separation_is_refused(tmp_path, change, message):
    document = json.loads(sustained.DEFAULT_DESIGN.read_text())
    change(document)
    path = tmp_path / "design.json"
    path.write_text(json.dumps(document))
    with pytest.raises(SplitError, match=message):
        SustainedDesign.load(path)


def test_the_second_design_adds_long_pushes_and_releases_on_new_pilot_seeds():
    second = SustainedDesign.load("configs/pawm/sustained_v2.json")
    first_low, first_high = DESIGN.role("pilot").env_seed_block
    low, high = second.role("pilot").env_seed_block
    assert first_high <= low or high <= first_low
    plans = [s.plan for s in second.scenarios(second.role("pilot"), 24)]
    targets = [p.target_contact_steps for p in plans]
    assert {t: targets.count(t) for t in TARGET_CONTACT_STEPS} == {4: 4, 8: 4, 16: 8, 32: 8}
    assert {PROFILES[p.profile] for p in plans} == {
        "steady", "release", "oscillating", "oscillating release",
    }  # fmt: skip


def test_scenarios_are_reproducible_and_a_longer_list_starts_with_a_shorter_one():
    role = DESIGN.role("pilot")
    short, long = DESIGN.scenarios(role, 5), DESIGN.scenarios(role, 12)
    assert long[:5] == short
    assert [s.plan.target_contact_steps for s in long] == list(TARGET_CONTACT_STEPS) * 3
    assert {s.plan.profile for s in long} == {0, 1, 2}
    assert len({s.env_seed for s in long}) == 12


def test_planned_pushes_stay_within_reach():
    for k in range(40):
        rng = np.random.default_rng(k)
        cube = rng.uniform([1.2, 0.6], [1.48, 0.9])
        plan = plan_push(cube, TARGET_CONTACT_STEPS[k % 4], k % 3, rng)
        end = np.array(plan.start) + plan.speeds().sum() * np.array(
            [np.cos(plan.heading), np.sin(plan.heading)]
        )
        for point in (np.array(plan.start), end):
            assert all(a < x < b for x, (a, b) in zip(point, GRIP_AREA, strict=True))


def test_the_pusher_reaches_every_target_duration():
    for scenario in DESIGN.scenarios(DESIGN.role("pilot"), 4):
        episode, phases = push(DynamicsParams(), scenario.plan, scenario.env_seed)
        longest = contact_runs(episode.steps["step_contact"][:, 3] > 0).max()
        target = scenario.plan.target_contact_steps
        assert 0.7 * target <= longest <= 1.3 * target + 3
        assert set(phases) == set(range(len(PHASES)))


@pytest.mark.parametrize("params", [DynamicsParams(action_gain=0.7, action_delay_steps=3),
                                    DynamicsParams(action_delay_steps=3)])  # fmt: skip
def test_the_approach_copes_with_unknown_gain_and_delay(params):
    scenario = DESIGN.scenarios(DESIGN.role("pilot"), 2)[1]
    episode, phases = push(params, scenario.plan, scenario.env_seed)
    assert (phases == PHASES.index("rest")).sum() > 5
    assert (episode.steps["step_contact"][:, 3] > 0).sum() >= 4


def test_contact_runs_restart_after_a_gap():
    touching = np.array([0, 1, 1, 0, 1, 1, 1, 0], dtype=bool)
    assert contact_runs(touching).tolist() == [0, 1, 2, 0, 1, 2, 3, 0]


@pytest.mark.parametrize("mass", [1.0, 2.0])
def test_contact_forces_obey_newton_and_coulomb(mass):
    """During a slow steady push the table carries the weight, and the robot balances friction."""
    plan = PushPlan(16, 0, np.pi / 2, 0.0, 0.006, 0.004, (1.3, 0.6))
    env = make_pawm_env(max_episode_steps=DESIGN.max_episode_steps)
    cube = env.reset(seed=7_800_000)[0]["achieved_goal"]
    env.close()
    plan = replace(plan, start=(float(cube[0]), float(cube[1] - 0.0505)))
    episode, _ = push(DynamicsParams(mass), plan)
    steps = episode.steps
    # Contact flickers between simulation substeps, so single steps scatter; averages do not.
    touching = np.flatnonzero(steps["step_contact"][:, 3] > 0.5)[1:-1]
    robot, table = steps["robot_force"][touching].mean(0), steps["table_force"][touching].mean(0)
    assert len(touching) >= 12
    assert robot[2] + table[2] == pytest.approx(mass * G, rel=0.05)
    assert robot[1] == pytest.approx(-table[1], rel=0.05)
    assert -table[1] == pytest.approx(1.0 * table[2], rel=0.12)  # sliding friction 1.0
    assert abs(robot[0]) < 0.1 * robot[1]
    points = steps["robot_contact_point"][touching]
    assert np.allclose(points[:, 1], -0.025, atol=0.002)  # on the face behind the cube


def test_matched_episodes_share_start_and_commands_and_differ_only_in_physics(pilot):
    manifest = read_manifest(pilot)
    groups: dict = {}
    for entry in manifest["configs"]:
        params = DynamicsParams.from_dict(entry["dynamics"])
        groups.setdefault(actuation(params), []).append(read_shard(pilot, entry))
    assert len(groups[1.0, 0]) == 11  # nominal and every mass and friction shift
    first, *others = groups[1.0, 0]
    onset = np.flatnonzero(first["contact_run"][: DESIGN.max_episode_steps])[0]
    for other in others:
        assert np.array_equal(first["commanded_action"], other["commanded_action"])
        assert np.array_equal(first["scenario"], other["scenario"])
        assert np.array_equal(first["env_seed"], other["env_seed"])
        gap = np.abs(first["observation"][:onset] - other["observation"][:onset]).max()
        assert gap < 5e-4  # friction changes how the fingertips rest on the table at reset
        assert not np.array_equal(first["qpos"][:121], other["qpos"][:121])


def test_push_datasets_validate_replay_and_record_the_push_fields(pilot):
    assert dataset_problems(pilot) == []
    errors = replay(pilot, 1)
    assert errors["episode"] == errors["one_step"] == 0.0
    rows = TransitionDataset.load(pilot, "smoke").transitions()
    assert {"robot_force", "table_force", "contact_run", "scenario", "phase"} <= set(rows)
    assert rows["qpos"][:, 18:22].shape[1] == 4 and rows["qvel"].shape[1] == 21


def test_push_data_keeps_the_split_separation(pilot, validation):
    with pytest.raises(DatasetUseError):
        TransitionDataset.load(validation, "training")
    with pytest.raises(DatasetUseError):
        TransitionDataset.load(pilot, "training")
    assert leakage_problems([pilot, validation]) == []


def test_changed_commands_in_one_configuration_are_noticed(validation, monkeypatch):
    original = sustained.push_problems
    calls: list[None] = []

    def tamper(a, scenarios):
        calls.append(None)
        if len(calls) == 2:
            a["commanded_action"][60] += 0.1
        return original(a, scenarios)

    monkeypatch.setattr("pawm.validation.push_problems", tamper)
    assert any("share gain and delay" in p for p in dataset_problems(validation))


def test_contact_vectors_do_not_change_the_motion():
    plan = DESIGN.scenarios(DESIGN.role("pilot"), 1)[0]
    states = []
    for vectors in (False, True):
        env = make_pawm_env(max_episode_steps=DESIGN.max_episode_steps, contact_vectors=vectors)
        states.append(run_episode(env, Pusher(plan.plan), plan.env_seed, RNG).nodes["qpos"])
        env.close()
    assert np.array_equal(states[0], states[1])
