"""What is recorded at each step, and which parts of it form a Markov state.

**Physics state.** ``(qpos, qvel)`` of the whole model (robot joints and the object's free joint).
With the executed action, mass and friction it determines the next ``(qpos, qvel)`` up to the
contact solver's tolerance, because every step re-derives the mocap target from the gripper pose.
Adding ``qacc_warmstart``, the solver's initial guess, makes one-step replay bit-exact on the same
machine and versions.

**The 25-entry observation is not a Markov state.** It has the gripper's position and linear
velocity but not its orientation or the arm's joint angles and velocities.

**Delay adds hidden history.** With a delay of d steps the next state depends on the command
issued d steps ago. For a model that takes the *commanded* action, the state must include the
queue of pending commands (``delay_buffer``). A model that takes the *executed* action does not
need the queue, but at decision time only the queue tells it what will be executed.

**Unobserved parameters.** If mass, friction, gain or delay vary across the data and are not an
input, the problem is a hidden-parameter one, whatever the state.

``StateSpec.missing_information`` applies these rules; datasets refuse to hand out model inputs
that fail them unless the caller explicitly accepts a partially observable problem.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from pawm.dynamics import OBJECT_BODY, TABLE_BODY, DynamicsParams

NQ, NV = 22, 21
OBSERVATION_DIM, GOAL_DIM = 25, 3
CONTACT_PAIRS = ("object_table", "object_robot", "robot_table", "object_floor")


def _names(*quantities: str) -> tuple[str, ...]:
    return tuple(f"{pair}_{quantity}" for pair in CONTACT_PAIRS for quantity in quantities)


CONTACT_NAMES = _names("count", "normal_force_n", "tangential_force_n")
STEP_CONTACT_NAMES = _names("fraction", "normal_impulse_ns", "tangential_impulse_ns")
STATE_FIELDS = ("observation", "qpos", "qvel", "delay_buffer", "contact")
ACTION_ROLES = ("commanded", "executed")


class PartialObservabilityError(RuntimeError):
    """The requested model inputs do not determine the next state."""


@dataclass(frozen=True)
class PhysicsState:
    qpos: np.ndarray
    qvel: np.ndarray
    qacc_warmstart: np.ndarray


def read_physics(raw: Any) -> PhysicsState:
    d = raw.data
    return PhysicsState(d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy())


def write_physics(raw: Any, state: PhysicsState) -> None:
    """Set the simulator to ``state``, so that the next ``env.step`` continues from it."""
    mujoco.mj_resetData(raw.model, raw.data)
    raw.data.qpos[:] = state.qpos
    raw.data.qvel[:] = state.qvel
    mujoco.mj_forward(raw.model, raw.data)
    raw.data.qacc_warmstart[:] = state.qacc_warmstart


class ContactReader:
    """Reads contacts between the object, table, robot and floor.

    ``read`` is a snapshot, in the order of ``CONTACT_NAMES``: for each pair the number of contact
    points and the sums of their normal and tangential force magnitudes. Pushes in FetchPush are
    short impacts, so a snapshot at the end of a control step misses most of them. ``observe``
    therefore accumulates over the simulation substeps of one control step, and ``take`` returns
    the result in the order of ``STEP_CONTACT_NAMES``: the fraction of substeps in contact and
    the normal and tangential impulses.

    With ``vectors=True`` it also accumulates the force vectors on the object, for
    ``take_vectors``: the mean force from the robot and from the table over the control step (world
    frame, N), and where the robot touched (force-weighted mean, in the object's frame, m).
    """

    def __init__(self, model: Any, vectors: bool = False):
        self.model = model
        self.vectors = vectors
        self.object_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, OBJECT_BODY)
        kinds = []
        for g in range(model.ngeom):
            body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g])
            kinds.append(
                "object" if body == OBJECT_BODY else "table" if body == TABLE_BODY
                else "robot" if body.startswith("robot0:") else "floor"
            )  # fmt: skip
        self.kinds = kinds
        self.rows = {frozenset(pair.split("_")): i for i, pair in enumerate(CONTACT_PAIRS)}
        self.clear()

    def clear(self) -> None:
        self._sum, self._substeps = np.zeros((len(CONTACT_PAIRS), 3)), 0
        self._force = {"robot": np.zeros(3), "table": np.zeros(3)}
        self._point, self._weight = np.zeros(3), 0.0

    def read(self, data: Any) -> np.ndarray:
        result, force = np.zeros((len(CONTACT_PAIRS), 3)), np.zeros(6)
        for index in range(data.ncon):
            contact = data.contact[index]
            row = self.rows.get(frozenset((self.kinds[contact.geom1], self.kinds[contact.geom2])))
            if row is not None:
                mujoco.mj_contactForce(self.model, data, index, force)
                result[row] += (1.0, force[0], np.hypot(force[1], force[2]))
        return result.ravel()

    def observe(self, data: Any) -> None:
        now = self.read(data).reshape(-1, 3)
        self._sum[:, 0] += now[:, 0] > 0
        self._sum[:, 1:] += now[:, 1:] * self.model.opt.timestep
        self._substeps += 1
        if self.vectors:
            self._observe_vectors(data)

    def _observe_vectors(self, data: Any) -> None:
        local = np.zeros(6)
        for index in range(data.ncon):
            contact = data.contact[index]
            first, second = self.kinds[contact.geom1], self.kinds[contact.geom2]
            other = second if first == "object" else first
            if "object" not in (first, second) or other not in self._force:
                continue
            mujoco.mj_contactForce(self.model, data, index, local)
            # The contact frame's first axis points from geom1 to geom2; the force acts on geom2.
            force = contact.frame.reshape(3, 3).T @ local[:3]
            self._force[other] += force if second == "object" else -force
            if other == "robot":
                rotation = data.xmat[self.object_body].reshape(3, 3)
                self._point += local[0] * (rotation.T @ (contact.pos - data.xpos[self.object_body]))
                self._weight += local[0]

    def take_vectors(self) -> dict[str, np.ndarray]:
        """Call before ``take``, which clears the sums."""
        steps = max(self._substeps, 1)
        return {
            "robot_force": self._force["robot"] / steps,
            "table_force": self._force["table"] / steps,
            "robot_contact_point": self._point / self._weight if self._weight else np.zeros(3),
        }

    def take(self) -> np.ndarray:
        result = self._sum.copy()
        result[:, 0] /= max(self._substeps, 1)
        self.clear()
        return result.ravel()


def joint_layout(model: Any) -> dict[str, dict[str, list[int]]]:
    """Joint name to its indices in ``qpos`` and ``qvel``."""
    layout = {}
    for j in range(model.njnt):
        free = model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
        q, v = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
        layout[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)] = {
            "qpos": list(range(q, q + (7 if free else 1))),
            "qvel": list(range(v, v + (6 if free else 1))),
        }
    return layout


@dataclass(frozen=True)
class StateSpec:
    """The inputs of a one-step model: state fields, which action, and whether the dynamics
    parameters are given."""

    fields: tuple[str, ...]
    action: str = "commanded"
    dynamics: bool = False

    def __post_init__(self) -> None:
        if not self.fields or not set(self.fields) <= set(STATE_FIELDS):
            raise ValueError(f"fields must be a non-empty subset of {STATE_FIELDS}")
        if len(set(self.fields)) != len(self.fields):
            raise ValueError("fields must not repeat")
        if self.action not in ACTION_ROLES:
            raise ValueError(f"action must be one of {ACTION_ROLES}")

    def missing_information(self, configs: Sequence[DynamicsParams]) -> list[str]:
        """What the next state depends on that these inputs leave out, for data with these
        dynamics. Empty means Markov (up to solver tolerance)."""
        gaps = []
        if not {"qpos", "qvel"} <= set(self.fields):
            gaps.append(
                "robot joint angles and velocities (the 25-entry observation has only the "
                "gripper's position and linear velocity)"
            )
        if self.action == "commanded" and "delay_buffer" not in self.fields:
            delays = sorted({c.action_delay_steps for c in configs} - {0})
            if delays:
                gaps.append(f"the queue of pending commands (delays of {delays} steps)")
        if not self.dynamics:
            relevant = ["object_mass_kg", "table_friction"]
            if self.action == "commanded":
                relevant += ["action_gain", "action_delay_steps"]
            varying = [n for n in relevant if len({getattr(c, n) for c in configs}) > 1]
            if varying:
                gaps.append(f"dynamics parameters that vary across the data: {varying}")
        return gaps


POLICY_OBSERVATION = StateSpec(("observation",))
MARKOV_COMMANDED = StateSpec(("qpos", "qvel", "delay_buffer"), "commanded", dynamics=True)
MARKOV_EXECUTED = StateSpec(("qpos", "qvel"), "executed", dynamics=True)
