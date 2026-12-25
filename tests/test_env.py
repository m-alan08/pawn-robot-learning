"""PAWM environment wrapper: reset reproducibility, no leakage between episodes, and the
difference between commanded and executed actions."""

import numpy as np
import pytest

from pawm.base_policy.normalizer import GoalObservationNormalizer
from pawm.dynamics import (
    MAX_DELAY_STEPS,
    NOMINAL,
    DynamicsParams,
    changed_fields,
    model_arrays,
)
from pawm.env import ActionContractError, DelayLine, make_pawm_env
from pawm.envs.factory import EnvConfig, make_env
from pawm.state import (
    CONTACT_NAMES,
    MARKOV_COMMANDED,
    MARKOV_EXECUTED,
    POLICY_OBSERVATION,
    STEP_CONTACT_NAMES,
    PhysicsState,
    StateSpec,
    read_physics,
    write_physics,
)

SEED = 7_900_000
# Not a benchmark configuration: combinations of object and actuation shifts are held out.
MIXED = DynamicsParams(1.3, 0.9, 0.8, 2)


def pushing_actions(steps=50, seed=0):
    """Smooth random motion with a downward start, so that the arm reaches table height."""
    rng = np.random.default_rng(seed)
    actions = np.repeat(rng.uniform(-1, 1, (steps // 5 + 1, 4)), 5, axis=0)[:steps]
    actions[:3, 2] = -1.0
    return actions.astype(np.float32)


def run(env, actions, seed=SEED):
    observation, _ = env.reset(seed=seed)
    states = [observation["observation"].copy()]
    infos = []
    for action in actions:
        observation, _, _, _, info = env.step(action)
        states.append(observation["observation"].copy())
        infos.append(info)
    return np.array(states), infos


@pytest.fixture
def env():
    env = make_pawm_env()
    yield env
    env.close()


def fresh_run(params, actions, seed=SEED):
    env = make_pawm_env(params)
    states, infos = run(env, actions, seed)
    env.close()
    return states, infos


# --- reset reproducibility and state leakage ------------------------------------------------


def test_nominal_is_bit_identical_to_the_plain_environment(env):
    actions = pushing_actions()
    plain = make_env(EnvConfig("FetchPush-v4"))
    np.testing.assert_array_equal(run(env, actions)[0], run(plain, actions)[0])
    plain.close()


@pytest.mark.parametrize("params", [NOMINAL, MIXED], ids=lambda p: p.disturbance_id)
def test_the_same_seed_repeats_exactly(env, params):
    env.set_dynamics(params)
    actions = pushing_actions()
    first = run(env, actions)[0]
    run(env, pushing_actions(seed=1), seed=SEED + 1)
    np.testing.assert_array_equal(run(env, actions)[0], first)
    np.testing.assert_array_equal(fresh_run(params, actions)[0], first)


def test_no_leakage_between_configurations(env):
    """Episodes in one reused environment equal episodes in fresh ones, whatever ran before."""
    actions = pushing_actions()
    for params in (MIXED, NOMINAL, DynamicsParams(action_delay_steps=5), NOMINAL, MIXED):
        env.set_dynamics(params)
        np.testing.assert_array_equal(run(env, actions)[0], fresh_run(params, actions)[0])


def test_no_leakage_from_an_abandoned_episode(env):
    actions = pushing_actions()
    env.set_dynamics(MIXED)
    run(env, actions[:7])
    np.testing.assert_array_equal(run(env, actions)[0], fresh_run(MIXED, actions)[0])


def test_initial_state_and_goal_depend_on_the_seed_only(env):
    initial = []
    for params in (NOMINAL, MIXED):
        env.set_dynamics(params)
        observation, _ = env.reset(seed=SEED)
        initial.append(np.concatenate([env.raw.data.qpos, observation["desired_goal"]]))
    np.testing.assert_array_equal(initial[0], initial[1])
    observation, _ = env.reset(seed=SEED + 1)
    assert not np.array_equal(initial[1][-3:], observation["desired_goal"])


def test_dynamics_change_only_at_a_reset(env):
    env.reset(seed=SEED)
    env.set_dynamics(MIXED)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(4))
    env.reset(seed=SEED)
    env.step(np.zeros(4))


def test_close_restores_the_model():
    env = make_pawm_env(MIXED)
    env.reset(seed=SEED)
    patch, raw = env.patch, env.raw
    env.close()
    assert changed_fields(patch.pristine, model_arrays(raw.model)) == set()
    assert "_mujoco_step" not in vars(raw)


@pytest.mark.parametrize(
    "params",
    [
        DynamicsParams(object_mass_kg=1.0),
        DynamicsParams(table_friction=0.7),
        DynamicsParams(action_gain=0.7),
        DynamicsParams(action_delay_steps=2),
    ],
    ids=lambda p: p.disturbance_id,
)
def test_every_parameter_changes_the_motion(params):
    """Drive the gripper into the object, then compare the object's path with nominal."""
    env = make_pawm_env()
    observation, _ = env.reset(seed=SEED)
    actions = []
    for t in range(50):
        gap = observation["achieved_goal"] - observation["observation"][:3]
        aim = gap + np.array([0, 0, 0.0 if t > 15 else 0.05])
        action = np.append(np.clip(10 * aim, -1, 1), 0).astype(np.float32)
        actions.append(action)
        observation, *_ = env.step(action)
    env.close()
    nominal = fresh_run(NOMINAL, actions)[0][:, 3:6]
    shifted = fresh_run(params, actions)[0][:, 3:6]
    assert np.abs(nominal - nominal[0]).max() > 0.01  # the object was pushed
    assert np.abs(nominal - shifted).max() > 1e-3


# --- commanded and executed actions ----------------------------------------------------------


def test_executed_is_the_delayed_scaled_command_and_is_what_the_simulator_gets(env, monkeypatch):
    received = []
    original = env.raw._set_action

    def spy(action):
        received.append(action.copy())
        original(action)

    monkeypatch.setattr(env.raw, "_set_action", spy)
    env.set_dynamics(MIXED)
    actions = pushing_actions(20)
    infos = run(env, actions)[1]
    commanded = np.array([i["commanded_action"] for i in infos])
    executed = np.array([i["executed_action"] for i in infos])
    np.testing.assert_array_equal(commanded, actions)
    np.testing.assert_array_equal(executed, np.array(received))
    np.testing.assert_array_equal(executed[:2], 0)
    np.testing.assert_allclose(executed[2:], 0.8 * commanded[:-2], rtol=1e-6)
    assert not np.array_equal(executed, commanded)


def test_nominal_executes_the_command_unchanged(env):
    for info in run(env, pushing_actions(10))[1]:
        np.testing.assert_array_equal(info["executed_action"], info["commanded_action"])


def test_out_of_range_commands_are_recorded_raw_and_executed_clipped(env):
    env.reset(seed=SEED)
    info = env.step(np.array([3.0, -2.0, 0.5, 0.0]))[4]
    np.testing.assert_array_equal(info["commanded_action"], np.array([3, -2, 0.5, 0], np.float32))
    np.testing.assert_array_equal(info["executed_action"], np.array([1, -1, 0.5, 0], np.float32))


@pytest.mark.parametrize("action", [np.zeros(3), np.full(4, np.nan), np.zeros((1, 4))])
def test_malformed_actions_are_refused(env, action):
    env.reset(seed=SEED)
    with pytest.raises(ActionContractError):
        env.step(action)


def test_the_callers_action_is_not_modified_or_aliased(env):
    env.set_dynamics(DynamicsParams(action_gain=0.5, action_delay_steps=1))
    env.reset(seed=SEED)
    action = np.ones(4, np.float32)
    info = env.step(action)[4]
    action[:] = -1  # a caller reusing its buffer must not change the queue or the record
    np.testing.assert_array_equal(info["commanded_action"], 1)
    np.testing.assert_array_equal(env.step(np.zeros(4))[4]["executed_action"], 0.5)


def test_delay_line_buffer_lists_pending_commands_in_order():
    line = DelayLine(3)
    commands = np.arange(1, 7)[:, None] * np.ones((1, 4), np.float32)
    due = [line.push(c)[0] for c in commands]
    assert due == [0, 0, 0, 1, 2, 3]
    buffer = line.buffer()
    assert buffer.shape == (MAX_DELAY_STEPS, 4)
    assert buffer[:, 0].tolist() == [4, 5, 6, 0, 0]
    other = DelayLine(3)
    other.load(buffer)
    assert other.push(commands[0])[0] == 4


def reference_episode(policy, loss, delay, horizon=50):
    """Delay and loss of effectiveness written without the package: a plain environment and a
    list of every command issued so far, in float64 until the action is sent."""
    env = make_env(EnvConfig("FetchPush-v4"))
    observation, _ = env.reset(seed=SEED)
    achieved, executed, issued = [observation["achieved_goal"]], [], []
    for t in range(horizon):
        issued.append(np.asarray(policy(observation), np.float64))
        due = issued[t - delay] if t >= delay else np.zeros(4)
        executed.append(np.clip(due * (1.0 - loss), -1.0, 1.0).astype(np.float32))
        observation, *_ = env.step(executed[-1])
        achieved.append(observation["achieved_goal"])
    env.close()
    return np.array(executed), np.array(achieved)


@pytest.mark.parametrize("loss, gain", [(0.4, 0.6), (0.5, 0.5)])
@pytest.mark.parametrize("delay", [0, 3])
def test_matches_an_independent_delay_and_scale(loss, gain, delay):
    """A closed-loop episode must agree bit for bit with a separate implementation of the same
    disturbances. (Milestone 1 was also checked against the implementation this replaces, see
    PROVENANCE.md.)"""
    normalizer = GoalObservationNormalizer(25, 3)

    def policy(observation):
        inputs = normalizer(observation["observation"], observation["desired_goal"])
        gap = inputs[6:9] if inputs[2] < 0.46 else inputs[6:9] + [0, 0, 0.03]
        return np.append(np.clip(12 * gap, -1, 1), 0.3).astype(np.float32)

    expected_executed, expected_achieved = reference_episode(policy, loss, delay)
    env = make_pawm_env(DynamicsParams(action_gain=gain, action_delay_steps=delay))
    observation, _ = env.reset(seed=SEED)
    achieved, executed = [observation["achieved_goal"]], []
    for _ in range(50):
        observation, _, _, _, info = env.step(policy(observation))
        achieved.append(observation["achieved_goal"])
        executed.append(info["executed_action"])
    env.close()
    np.testing.assert_array_equal(np.array(executed), expected_executed)
    np.testing.assert_array_equal(np.array(achieved), expected_achieved)
    assert np.ptp(expected_achieved, axis=0).max() > 0.01  # the object was pushed


# --- what is and is not a Markov state ---------------------------------------------------------


def branch(env, state, goal, buffer, command):
    """Next observation from a given physics state, delay queue and command."""
    env.reset(seed=SEED)
    write_physics(env.raw, state)
    env.raw.goal = goal.copy()
    env.delay.load(buffer)
    return env.step(command)[0]["observation"].copy()


def test_the_delay_queue_is_part_of_the_state(env):
    """Same physics state and same command, different queue: different next state. A model that
    is not given the queue cannot predict this."""
    env.set_dynamics(DynamicsParams(action_delay_steps=2))
    run(env, pushing_actions(10))
    state, goal, buffer = read_physics(env.raw), env.raw.goal.copy(), env.delay.buffer()
    command = np.array([0.5, 0, 0, 0], np.float32)
    same = [branch(env, state, goal, buffer, command) for _ in range(2)]
    np.testing.assert_array_equal(same[0], same[1])
    changed = buffer.copy()
    changed[0] = -changed[0]
    difference = np.abs(branch(env, state, goal, changed, command) - same[0])[:3].max()
    assert difference > 1e-3


def test_the_observation_alone_is_not_the_state(env):
    """Two states with the same 25 observed numbers but different arm joint velocities evolve
    differently, because the arm can turn the gripper without moving it. The effect is real but
    small (micrometres here, against steps of centimetres); the delay queue matters far more."""
    run(env, pushing_actions(10))
    state, goal = read_physics(env.raw), env.raw.goal.copy()
    jacobian = env.raw._utils.get_site_jacp(
        env.raw.model, env.raw.data, env.raw._model_names.site_name2id["robot0:grip"]
    )
    arm = slice(6, 13)  # seven arm joints; fixing the gripper position leaves four free motions
    turning = env.raw._utils.get_site_jacr(
        env.raw.model, env.raw.data, env.raw._model_names.site_name2id["robot0:grip"]
    )
    free = np.linalg.svd(jacobian[:, arm])[2][3:]
    hidden = free.T @ np.linalg.svd(turning[:, arm] @ free.T)[2][0]  # turns the gripper most
    velocity = state.qvel.copy()
    velocity[arm] += hidden  # 1 rad/s
    observations = []
    for qvel in (state.qvel, velocity):
        write_physics(env.raw, PhysicsState(state.qpos, qvel, state.qacc_warmstart))
        observations.append(env.raw._get_obs()["observation"])
    np.testing.assert_allclose(observations[0], observations[1], atol=1e-12)
    nothing, still = np.zeros((MAX_DELAY_STEPS, 4), np.float32), np.zeros(4, np.float32)
    a = branch(env, state, goal, nothing, still)
    b = branch(env, PhysicsState(state.qpos, velocity, state.qacc_warmstart), goal, nothing, still)
    assert np.abs(a - b)[:3].max() > 1e-6  # metres; repeating a branch gives exactly 0


def test_missing_information_rules():
    delayed = [NOMINAL, DynamicsParams(action_delay_steps=3)]
    assert MARKOV_COMMANDED.missing_information(delayed) == []
    assert MARKOV_EXECUTED.missing_information(delayed) == []
    assert len(POLICY_OBSERVATION.missing_information([NOMINAL])) == 1
    gaps = POLICY_OBSERVATION.missing_information(delayed)
    assert any("pending commands" in g for g in gaps) and any("vary" in g for g in gaps)
    # Without the queue, a commanded-action model fails even when the delay is constant.
    physics = StateSpec(("qpos", "qvel"))
    assert physics.missing_information([NOMINAL]) == []
    assert len(physics.missing_information([delayed[1]])) == 1
    # An executed-action model does not need gain or delay, but does need varying mass.
    blind = StateSpec(("qpos", "qvel"), "executed")
    assert blind.missing_information(delayed) == []
    assert blind.missing_information([NOMINAL, DynamicsParams(object_mass_kg=1.0)])


def test_contact_reading(env):
    observation, _ = env.reset(seed=SEED)
    snapshot = dict(zip(CONTACT_NAMES, env.contacts.read(env.raw.data), strict=True))
    assert snapshot["object_table_count"] == 4
    assert snapshot["object_table_normal_force_n"] == pytest.approx(2 * 9.81, rel=0.01)
    assert snapshot["object_robot_count"] == 0
    info = env.step(np.zeros(4))[4]
    step = dict(zip(STEP_CONTACT_NAMES, info["step_contact"], strict=True))
    assert step["object_table_fraction"] == 1.0
    # weight times the 40 ms control period
    assert step["object_table_normal_impulse_ns"] == pytest.approx(2 * 9.81 * 0.04, rel=0.01)
    assert step["object_robot_fraction"] == 0.0
