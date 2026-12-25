"""PAWM dynamics parameters: bounds, exact application to the MuJoCo model, exact restoration."""

import copy
import math

import mujoco
import numpy as np
import pytest

from pawm.dynamics import (
    BOUNDS,
    DERIVED_FIELDS,
    DERIVED_STATS,
    DIRECT_FIELDS,
    NOMINAL,
    PARAMETER_NAMES,
    RENDER_FIELDS,
    DynamicsError,
    DynamicsParams,
    ModelContractError,
    ModelPatch,
    changed_fields,
    model_arrays,
)
from pawm.envs.factory import EnvConfig, make_env

SHIFTS = [
    DynamicsParams(object_mass_kg=0.5),
    DynamicsParams(object_mass_kg=2.6),
    DynamicsParams(table_friction=0.4),
    DynamicsParams(table_friction=1.4),
    DynamicsParams(object_mass_kg=1.3, table_friction=0.8),
]


@pytest.fixture(scope="module")
def raw():
    env = make_env(EnvConfig("FetchPush-v4"))
    yield env.unwrapped
    env.close()


@pytest.fixture
def model(raw):
    return copy.deepcopy(raw.model)


@pytest.mark.parametrize(
    "values",
    [
        {"object_mass_kg": 0.0},
        {"object_mass_kg": 4.0},
        {"object_mass_kg": math.nan},
        {"object_mass_kg": "2"},
        {"table_friction": 0.05},
        {"table_friction": -1.0},
        {"action_gain": 1.2},
        {"action_gain": 0.0},
        {"action_delay_steps": 6},
        {"action_delay_steps": -1},
        {"action_delay_steps": 1.0},
        {"action_delay_steps": True},
    ],
)
def test_implausible_parameters_are_refused(values):
    with pytest.raises(DynamicsError, match=next(iter(values))):
        DynamicsParams(**values)


def test_bounds_are_inclusive_and_cover_nominal():
    for name, bounds in BOUNDS.items():
        for value in (bounds.low, bounds.high):
            edge = {name: int(value) if name == "action_delay_steps" else value}
            DynamicsParams.from_dict({**NOMINAL.to_dict(), **edge})  # does not raise
    assert tuple(BOUNDS) == PARAMETER_NAMES
    assert not NOMINAL.shifted


def test_from_dict_needs_every_parameter():
    assert DynamicsParams.from_dict(NOMINAL.to_dict()) == NOMINAL
    with pytest.raises(DynamicsError, match="exactly the keys"):
        DynamicsParams.from_dict({"object_mass_kg": 1.0})
    with pytest.raises(DynamicsError, match="exactly the keys"):
        DynamicsParams.from_dict({**NOMINAL.to_dict(), "gravity": 9.8})


def test_disturbance_id_depends_on_values_only():
    assert DynamicsParams(2, 1, 1, 0).disturbance_id == NOMINAL.disturbance_id == "m2_mu1_g1_d0"
    assert DynamicsParams(1.25, 0.775, 0.925, 2).disturbance_id == "m1.25_mu0.775_g0.925_d2"


def test_nominal_changes_nothing(model):
    patch = ModelPatch(model)
    patch.apply(NOMINAL)
    assert changed_fields(patch.pristine, model_arrays(model)) == set()


@pytest.mark.parametrize("params", SHIFTS, ids=lambda p: p.disturbance_id)
def test_patched_model_equals_a_model_compiled_with_those_values(raw, model, params):
    """Ground truth: edit the XML and compile it. Every array must agree, including the ones
    MuJoCo derives from mass."""
    spec = mujoco.MjSpec.from_file(raw.fullpath)
    spec.geom("object0").mass = params.object_mass_kg
    table = next(b for b in spec.bodies if b.name == "table0").geoms[0]
    for geom in (spec.geom("object0"), table):
        geom.friction[0] = params.table_friction
    compiled = model_arrays(spec.compile())
    ModelPatch(model).apply(params)
    patched = model_arrays(model)
    # FetchPush edits the weld when it starts and sets the image size; neither is ours.
    for name in sorted(set(patched) - {"eq_data"}):
        np.testing.assert_allclose(patched[name], compiled[name], rtol=1e-12, err_msg=name)


@pytest.mark.parametrize("params", SHIFTS, ids=lambda p: p.disturbance_id)
def test_only_documented_fields_change_and_restore_is_exact(model, params):
    patch = ModelPatch(model)
    patch.apply(params)
    changed = changed_fields(patch.pristine, model_arrays(model))
    assert changed
    assert changed <= {*DIRECT_FIELDS, *DERIVED_FIELDS, *(f"stat.{n}" for n in DERIVED_STATS)}
    others = np.arange(model.nbody) != patch.object_body
    np.testing.assert_array_equal(model.body_mass[others], patch.pristine["body_mass"][others])
    geoms = ~np.isin(np.arange(model.ngeom), [patch.object_geom, patch.table_geom])
    np.testing.assert_array_equal(
        model.geom_friction[geoms], patch.pristine["geom_friction"][geoms]
    )
    np.testing.assert_array_equal(
        model.geom_friction[:, 1:], patch.pristine["geom_friction"][:, 1:]
    )
    patch.restore()
    assert changed_fields(patch.pristine, model_arrays(model)) == set()


def test_applying_is_independent_of_history(model):
    patch = ModelPatch(model)
    patch.apply(SHIFTS[0])
    first = model_arrays(model)
    for params in (SHIFTS[1], SHIFTS[3], NOMINAL, SHIFTS[0], SHIFTS[0]):
        patch.apply(params)
    assert changed_fields(first, model_arrays(model)) == set()


def test_changes_from_outside_are_detected(model):
    patch = ModelPatch(model)
    patch.apply(SHIFTS[0])
    model.dof_damping[0] += 1.0
    with pytest.raises(ModelContractError, match="dof_damping"):
        patch.apply(NOMINAL)


def test_moving_the_goal_marker_is_not_a_physics_change(model):
    patch = ModelPatch(model)
    model.site_pos[0] += 0.1  # what rendering does
    patch.apply(SHIFTS[0])
    assert "site_pos" in RENDER_FIELDS


def test_an_unexpected_model_is_refused(model):
    model.geom_friction[-1, 0] = 0.5
    with pytest.raises(ModelContractError, match="sliding friction"):
        ModelPatch(model)


def slide(model, qpos, speed, force=0.0, seconds=0.2):
    """Final speed, distance and largest tilt (degrees) of the cube on the table, starting at
    ``speed`` and pushed by a constant horizontal force through its centre."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qpos[15:17] = (1.2, 0.75)  # on the table, away from the gripper
    data.qvel[15] = speed
    # Hold the arm still: a new MjData has the weld target at the origin, which would drag the
    # arm through the cube.
    mujoco.mj_kinematics(model, data)
    gripper = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0:gripper_link")
    data.mocap_pos[0], data.mocap_quat[0] = data.xpos[gripper], data.xquat[gripper]
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object0")
    start, tilt = data.qpos[15], 0.0
    for _ in range(round(seconds / model.opt.timestep)):
        data.xfrc_applied[body, 0] = force
        mujoco.mj_step(model, data)
        upright = np.abs(data.xmat[body].reshape(3, 3)[2]).max()
        tilt = max(tilt, float(np.degrees(np.arccos(min(upright, 1.0)))))
    return data.qvel[15], data.qpos[15] - start, tilt


@pytest.mark.parametrize("friction", [0.3, 0.6, 0.9])
def test_sliding_distance_matches_coulomb_friction(raw, model, friction):
    """A cube sliding at v stops after v^2 / (2 mu g)."""
    ModelPatch(model).apply(DynamicsParams(table_friction=friction))
    speed = 0.4
    final, distance, tilt = slide(model, raw.initial_qpos, speed, seconds=0.5)
    assert abs(final) < 1e-2 and tilt < 1.0
    assert distance == pytest.approx(speed**2 / (2 * friction * 9.81), rel=0.05)


def test_a_fast_cube_tilts_when_friction_exceeds_one(raw, model):
    """A cube starts to tip instead of sliding once friction exceeds its width/height ratio of
    1, so shifts above 1.0 change the kind of motion and not only the sliding distance."""
    patch = ModelPatch(model)
    patch.apply(DynamicsParams(table_friction=0.7))
    assert slide(model, raw.initial_qpos, 0.8)[2] < 3
    patch.apply(DynamicsParams(table_friction=1.4))
    assert slide(model, raw.initial_qpos, 0.8)[2] > 10


@pytest.mark.parametrize("mass", [0.5, 1.0, 2.0, 2.6])
def test_acceleration_under_a_force_matches_newton(raw, model, mass):
    """A cube already sliding, pushed with F: a = F/m - mu g."""
    ModelPatch(model).apply(DynamicsParams(object_mass_kg=mass, table_friction=0.3))
    force, seconds, speed = 12.0, 0.05, 0.2
    final, *_ = slide(model, raw.initial_qpos, speed, force, seconds)
    expected = force / mass - 0.3 * 9.81
    assert (final - speed) / seconds == pytest.approx(expected, rel=0.1)


@pytest.mark.parametrize("mass", [0.1, 1.0, 2.4, 2.8])
def test_sliding_distance_does_not_depend_on_mass(raw, model, mass):
    """Coulomb: v^2 / (2 mu g) for a light and a heavy cube alike. This needs the derived inverse
    weights to follow the mass. With the nominal ones a 1 kg cube slides twice as far, and a heavy
    one stops short."""
    patch = ModelPatch(model)
    patch.apply(DynamicsParams(object_mass_kg=mass, table_friction=0.3))
    speed = 0.4
    expected = speed**2 / (2 * 0.3 * 9.81)
    assert slide(model, raw.initial_qpos, speed, seconds=0.5)[1] == pytest.approx(
        expected, rel=0.05
    )
    for name in DERIVED_FIELDS:
        getattr(model, name)[...] = patch.pristine[name]
    stale = slide(model, raw.initial_qpos, speed, seconds=0.5)[1]
    assert abs(stale / expected - 1) > 0.15 and (stale > expected) == (mass < 2)


def test_lowering_only_the_object_friction_does_nothing(raw, model):
    """Why both geoms are set: MuJoCo uses the larger of the two coefficients."""
    nominal = slide(model, raw.initial_qpos, 0.4)
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "object0")
    model.geom_friction[geom, 0] = 0.3
    assert slide(model, raw.initial_qpos, 0.4) == nominal
