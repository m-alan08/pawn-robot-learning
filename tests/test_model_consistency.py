"""Shifted models must be physically consistent: what a shift leaves in the simulator has to equal
a simulator built from scratch with those parameters.

MuJoCo derives constants from mass when it compiles a model and does not update them when
``body_mass`` is written. The reference here is therefore a separate environment, built from a copy
of the FetchPush XML whose text was edited, so it shares no code with ``pawm.dynamics``. The last
section removes the refresh on purpose, to show that these checks notice.
"""

import json
from functools import cache, partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import pytest
from gymnasium_robotics.envs.fetch import push

from pawm.dynamics import (
    DERIVED_FIELDS,
    DERIVED_STATS,
    NOMINAL,
    RENDER_FIELDS,
    DynamicsParams,
    ModelContractError,
    changed_fields,
    model_arrays,
)
from pawm.env import make_pawm_env
from pawm.splits import DEFAULT_SPLITS

SEED = 7_900_000
ASSETS = Path(gymnasium_robotics.__file__).parent / "envs/assets"
# The bounds of the benchmark and two training values. No held-out value is simulated here.
LIGHTER = [DynamicsParams(object_mass_kg=m) for m in (0.1, 1.0)]
HEAVIER = [DynamicsParams(object_mass_kg=m) for m in (2.4, 2.8)]
FRICTION = [DynamicsParams(table_friction=mu) for mu in (0.7, 1.15)]
SHIFTS = [*LIGHTER, *HEAVIER, *FRICTION, DynamicsParams(1.3, 0.8), DynamicsParams(2.4, 1.15)]
# Per-state quantities that depend on mass, inertia or friction, directly or through the solver.
DATA_ARRAYS = (
    "qpos", "qvel", "qacc", "qacc_warmstart", "M", "qLD", "cinert", "crb", "subtree_com",
    "qfrc_bias", "qfrc_constraint", "efc_diagA", "efc_R", "efc_D", "efc_aref", "efc_force",
)  # fmt: skip


def by_id(params):
    return params.disturbance_id


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """``built(params)``: a plain FetchPush environment compiled from an edited XML."""
    source = (ASSETS / "fetch/push.xml").read_text()
    cube, table = 'material="block_mat" mass="2"', 'mass="2000" material="table_mat"'
    assert source.count(cube) == source.count(table) == 1
    environments = []

    @cache
    def build(params):
        root = tmp_path_factory.mktemp("assets")
        (root / "fetch").mkdir()
        for name in ("stls", "textures", "fetch/shared.xml", "fetch/robot.xml"):
            (root / name).symlink_to(ASSETS / name)
        friction = f'friction="{params.table_friction!r} 0.005 0.0001"'
        text = source.replace(
            cube, f'material="block_mat" mass="{params.object_mass_kg!r}" {friction}'
        ).replace(table, f"{table} {friction}")
        (root / "fetch/push.xml").write_text(text)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(push, "MODEL_XML_PATH", str(root / "fetch/push.xml"))
            env = gym.make("FetchPush-v4")
        environments.append(env)
        return env

    yield build
    for env in environments:
        env.close()


@pytest.fixture
def env():
    env = make_pawm_env()
    yield env
    env.close()


def assert_same_model(actual, expected):
    actual, expected = model_arrays(actual), model_arrays(expected)
    assert set(actual) == set(expected)
    for name in sorted(actual):
        np.testing.assert_allclose(actual[name], expected[name], rtol=1e-12, err_msg=name)


def model_bytes(model):
    """MuJoCo's own binary dump: every field, whether or not ``model_arrays`` knows it."""
    buffer = np.zeros(mujoco.mj_sizeModel(model), np.uint8)
    mujoco.mj_saveModel(model, None, buffer)
    return buffer.tobytes()


def start_like(reference, env):
    """Give ``reference`` the start state of ``env``. FetchPush lets the robot and cube settle for
    ten steps when it is constructed, and PAWM does that with the nominal model."""
    for name in ("initial_time", "initial_qpos", "initial_qvel", "initial_gripper_xpos"):
        setattr(reference.unwrapped, name, np.copy(getattr(env.raw, name)))
    reference.unwrapped.height_offset = env.raw.height_offset


def push_the_cube(env, steps=50):
    """Commands that lower the gripper beside the cube and drive through it, and the cube path."""
    observation, _ = env.reset(seed=SEED)
    actions, path = [], [observation["achieved_goal"]]
    for t in range(steps):
        aim = observation["achieved_goal"] - observation["observation"][:3]
        aim = aim + np.array([0, 0, 0.0 if t > 15 else 0.05])
        actions.append(np.append(np.clip(10 * aim, -1, 1), 0).astype(np.float32))
        observation, *_ = env.step(actions[-1])
        path.append(observation["achieved_goal"])
    return actions, np.array(path)


def states(env, actions):
    env.reset(seed=SEED)
    data, result = env.unwrapped.data, []
    for action in actions:
        env.step(action)
        result.append(np.concatenate([data.qpos, data.qvel]))
    return np.array(result)


# --- a shifted model equals a model built with those values ---------------------------------------


@pytest.mark.parametrize("params", SHIFTS, ids=by_id)
def test_shifted_model_equals_one_built_from_edited_xml(env, built, params):
    env.set_dynamics(params)
    env.reset(seed=SEED)
    assert_same_model(env.raw.model, built(params).unwrapped.model)


@pytest.mark.parametrize("params", [LIGHTER[1], *FRICTION], ids=by_id)
def test_no_model_field_is_overlooked(env, built, params):
    """Byte for byte, so it also covers fields missing from ``model_arrays``. Halving the mass is
    exact in binary arithmetic; other masses may differ from the compiler in the last digit."""
    env.set_dynamics(params)
    env.reset(seed=SEED)
    assert model_bytes(env.raw.model) == model_bytes(built(params).unwrapped.model)


def test_the_documented_fields_are_the_ones_the_compiler_derives(built):
    nominal = model_arrays(built(NOMINAL).unwrapped.model)
    mass = {"body_mass", "body_inertia", *DERIVED_FIELDS, *(f"stat.{n}" for n in DERIVED_STATS)}
    for params in (LIGHTER[0], HEAVIER[1]):
        assert changed_fields(nominal, model_arrays(built(params).unwrapped.model)) == mass
    for params in FRICTION:  # nothing is derived from friction, so it needs no refresh
        changed = changed_fields(nominal, model_arrays(built(params).unwrapped.model))
        assert changed == {"geom_friction"}


@pytest.mark.parametrize("params", [*LIGHTER, NOMINAL, *HEAVIER], ids=by_id)
def test_derived_constants_match_rigid_body_formulas(env, params):
    """Without MuJoCo as the reference: a free cube of edge a has I = m a^2 / 6, and its inverse
    weights are 1/m and 1/I."""
    env.set_dynamics(params)
    env.reset(seed=SEED)
    model, mass = env.raw.model, params.object_mass_kg
    inertia = mass * 0.05**2 / 6
    body = model.body("object0").id
    dofs = slice(model.body_dofadr[body], model.body_dofadr[body] + 6)
    weights = np.repeat([mass, inertia], 3)
    close = partial(np.testing.assert_allclose, rtol=1e-9)
    close(model.body_inertia[body], inertia)
    close(model.body_invweight0[body], [1 / mass, 1 / inertia])
    close(model.dof_M0[dofs], weights)
    close(model.dof_invweight0[dofs], 1 / weights)
    close(model.body_subtreemass[body], mass)
    close(model.body_subtreemass[0], model.body_mass.sum())


def test_every_benchmark_configuration_gives_a_consistent_model(env, built):
    """Models only, nothing is simulated, so this may include the held-out configurations."""
    document = json.loads(DEFAULT_SPLITS.read_text())
    listed = {
        (c["object_mass_kg"], c["table_friction"])
        for split in document["splits"].values()
        for configs in split.get("groups", {}).values()
        for c in configs
    }
    assert min(listed)[0] < NOMINAL.object_mass_kg < max(listed)[0]
    for mass, friction in sorted(listed):
        params = DynamicsParams(mass, friction)
        env.patch.apply(params)
        assert_same_model(env.raw.model, built(params).unwrapped.model)


def test_gain_and_delay_leave_the_model_untouched(env):
    env.reset(seed=SEED)
    nominal = model_bytes(env.raw.model)
    env.set_dynamics(DynamicsParams(action_gain=0.7, action_delay_steps=3))
    env.reset(seed=SEED)
    assert model_bytes(env.raw.model) == nominal


# --- and moves like it ----------------------------------------------------------------------------


@pytest.mark.parametrize("params", SHIFTS, ids=by_id)
def test_a_contact_episode_equals_one_in_the_built_environment(env, built, params):
    env.set_dynamics(params)
    actions, path = push_the_cube(env)
    assert np.ptp(path, axis=0).max() > 0.05  # the cube was pushed
    reference = built(params)
    start_like(reference, env)
    np.testing.assert_allclose(states(env, actions), states(reference, actions), atol=1e-9)


# --- nothing stale survives a reset or a change of dynamics --------------------------------------


def test_no_stale_constants_through_a_sequence_of_changes(env, built):
    """One reused environment, with abandoned episodes in between, against new ones. Going from a
    mass shift to a friction-only shift matters: that step writes no mass and refreshes nothing."""
    light, heavy, slippery, both = LIGHTER[1], HEAVIER[0], FRICTION[0], SHIFTS[6]
    sequence = (light, heavy, slippery, heavy, NOMINAL, light, both, NOMINAL, slippery, light)
    actions = push_the_cube(env)[0]
    for number, params in enumerate(sequence):
        env.set_dynamics(params)
        env.reset(seed=SEED)
        assert_same_model(env.raw.model, built(params).unwrapped.model)
        fresh = make_pawm_env(params)
        fresh.reset(seed=SEED)
        for name in DATA_ARRAYS:
            ours, theirs = getattr(env.raw.data, name), getattr(fresh.raw.data, name)
            assert ours.size, name
            np.testing.assert_array_equal(ours, theirs, err_msg=f"{number}: {name}")
        fresh.close()
        for action in actions[: 5 + 5 * number]:  # leave the episode at a different point
            env.step(action)
    env.set_dynamics(NOMINAL)
    env.reset(seed=SEED)
    assert changed_fields(env.patch.pristine, model_arrays(env.raw.model)) <= RENDER_FIELDS


def test_repeated_resets_do_not_drift(env):
    env.set_dynamics(HEAVIER[0])
    env.reset(seed=SEED)
    first = model_bytes(env.raw.model)
    for _ in range(20):
        env.reset(seed=SEED)
    assert model_bytes(env.raw.model) == first


def test_a_failed_reset_cannot_be_stepped(env):
    """If the model was changed behind the wrapper's back the reset raises. An earlier successful
    reset must not let the episode go on with that model."""
    env.set_dynamics(LIGHTER[1])
    env.reset(seed=SEED)
    env.raw.model.body_mass[env.patch.object_body] = 2.8
    with pytest.raises(ModelContractError, match="body_mass"):
        env.reset(seed=SEED)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(4))
    env.raw.model.body_mass[env.patch.object_body] = 1.0
    env.reset(seed=SEED)
    env.step(np.zeros(4))


# --- negative control: these checks notice a missing refresh --------------------------------------


@pytest.mark.parametrize("params", [*LIGHTER, *HEAVIER], ids=by_id)
def test_a_missing_refresh_would_be_noticed(env, built, params, monkeypatch):
    actions = push_the_cube(env)[0]
    env.set_dynamics(params)
    correct = states(env, actions)
    monkeypatch.setattr(mujoco, "mj_setConst", lambda model, data: None)
    stale = states(env, actions)
    with pytest.raises(AssertionError):
        assert_same_model(env.raw.model, built(params).unwrapped.model)
    now, right = model_arrays(env.raw.model), model_arrays(built(params).unwrapped.model)
    wrong = {n for n in now if not np.allclose(now[n], right[n], rtol=1e-12, atol=0)}
    assert wrong == {*DERIVED_FIELDS, *(f"stat.{n}" for n in DERIVED_STATS)}
    assert np.abs(stale - correct)[:, 15:18].max() > 5e-3  # metres, same commands
