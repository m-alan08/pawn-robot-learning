"""Dynamics parameters of the PAWM benchmark and their application to the MuJoCo model.

Four parameters, constant within an episode. Two change the simulator's model (this module) and
two act on the command before it reaches the environment (``pawm.env``):

| Parameter | Nominal | Changes |
| --- | --- | --- |
| ``object_mass_kg`` | 2.0 | ``body_mass`` and ``body_inertia`` of body ``object0`` |
| ``table_friction`` | 1.0 | ``geom_friction[:, 0]`` of geom ``object0`` and of the table geom |
| ``action_gain`` | 1.0 | nothing in the model; multiplies the command |
| ``action_delay_steps`` | 0 | nothing in the model; queues the command |

**Mass.** The inertia is scaled with the mass (same cube, uniform density). ``mj_setConst`` then
refreshes the constants MuJoCo derives from mass (``body_invweight0``, ``dof_invweight0``, ...).
Skipping that leaves the contact solver with the old inverse weights and gives different motion.
With it, every model array equals a model compiled from an XML with the new mass (tested).

**Friction.** MuJoCo combines two geoms of equal priority by the element-wise *maximum*, and
every geom here has sliding friction 1.0. Lowering the object's friction alone therefore changes
nothing. Both geoms are set, so the object-table coefficient is exactly ``table_friction``.
Contacts of either geom with the gripper or the floor get ``max(table_friction, 1.0)``: they are
unchanged up to 1.0 and rise with it above 1.0. Only sliding friction is changed; the object-table
contact has ``condim=3``, which has no torsional or rolling friction.

**Actuation.** FetchPush has no MuJoCo actuators (``nu = 0``): the action displaces a mocap body
welded to the gripper. There is no motor gain to change, so ``action_gain`` scales the command.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

import mujoco
import numpy as np

OBJECT_BODY = "object0"
TABLE_BODY = "table0"
OBJECT_EDGE_M = 0.05
SLIDING = 0  # column of geom_friction; 1 is torsional, 2 is rolling


class DynamicsError(ValueError):
    """Invalid dynamics parameters."""


class ModelContractError(RuntimeError):
    """The MuJoCo model is not the FetchPush model this benchmark was written for, or a field
    changed that should not have."""


@dataclass(frozen=True)
class Bounds:
    low: float
    high: float
    reason: str


# Mass: density of the 5 cm cube (1.25e-4 m^3) from 800 kg/m^3 (hardwood) to 22,400 kg/m^3 (just
# below osmium, the densest element). The nominal 2 kg is already 16,000 kg/m^3, denser than lead.
BOUNDS: dict[str, Bounds] = {
    "object_mass_kg": Bounds(
        0.1, 2.8, "density of a solid 5 cm cube between 800 and 22,400 kg/m^3"
    ),
    "table_friction": Bounds(
        0.1, 1.5, "dry sliding friction from about PTFE on steel to rubber on a rough surface"
    ),
    "action_gain": Bounds(
        0.3, 1.0, "loss of effectiveness only: above 1 env.step would clip the command to [-1, 1]"
    ),
    "action_delay_steps": Bounds(0, 5, "0 to 200 ms at the 40 ms control period"),
}
MAX_DELAY_STEPS = int(BOUNDS["action_delay_steps"].high)


@dataclass(frozen=True)
class DynamicsParams:
    """The dynamics of one episode. Validated against ``BOUNDS`` on construction."""

    object_mass_kg: float = 2.0
    table_friction: float = 1.0
    action_gain: float = 1.0
    action_delay_steps: int = 0

    def __post_init__(self) -> None:
        problems = []
        for name, bounds in BOUNDS.items():
            value = getattr(self, name)
            integer = name == "action_delay_steps"
            if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
                problems.append(f"{name} must be {'an integer' if integer else 'a number'}")
            elif not math.isfinite(value):
                problems.append(f"{name} must be finite, got {value}")
            elif not bounds.low <= value <= bounds.high:
                problems.append(
                    f"{name}={value:g} is outside [{bounds.low:g}, {bounds.high:g}] "
                    f"({bounds.reason})"
                )
            elif not integer:
                object.__setattr__(self, name, float(value))
        if problems:
            raise DynamicsError("invalid dynamics:\n" + "\n".join(f"  - {p}" for p in problems))

    @property
    def shifted(self) -> frozenset[str]:
        """Names of the parameters that differ from nominal."""
        return frozenset(n for n in PARAMETER_NAMES if getattr(self, n) != getattr(NOMINAL, n))

    @property
    def disturbance_id(self) -> str:
        """Canonical id, a function of the values only, e.g. ``m2_mu0.7_g1_d3``."""
        return (
            f"m{self.object_mass_kg:g}_mu{self.table_friction:g}"
            f"_g{self.action_gain:g}_d{self.action_delay_steps}"
        )

    def vector(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in PARAMETER_NAMES], dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> DynamicsParams:
        """Every parameter must be given explicitly; unknown keys are errors."""
        if set(values) != set(PARAMETER_NAMES):
            raise DynamicsError(
                f"dynamics need exactly the keys {list(PARAMETER_NAMES)}, got {sorted(values)}"
            )
        return cls(**dict(values))


PARAMETER_NAMES: tuple[str, ...] = tuple(f.name for f in fields(DynamicsParams))
NOMINAL = DynamicsParams()

# Everything ModelPatch may change. DIRECT is written by the patch; DERIVED by mj_setConst.
DIRECT_FIELDS = ("body_mass", "body_inertia", "geom_friction")
DERIVED_FIELDS = (
    "body_invweight0",
    "body_subtreemass",
    "dof_M0",
    "dof_invweight0",
    "light_poscom0",
)
DERIVED_STATS = ("meaninertia", "meanmass")
STATS = ("meaninertia", "meanmass", "meansize", "extent", "center")
# Rendering moves the goal marker by writing its site position; it has no effect on the physics.
RENDER_FIELDS = frozenset({"site_pos"})


def model_arrays(model: Any) -> dict[str, np.ndarray]:
    """Every numeric array of an ``mjModel``, plus the model statistics, copied."""
    arrays: dict[str, np.ndarray] = {}
    for name in dir(model):
        if name.startswith("_"):
            continue
        value = getattr(model, name)
        if isinstance(value, np.ndarray) and value.dtype.kind in "fiub":
            arrays[name] = value.copy()
    for name in STATS:
        arrays[f"stat.{name}"] = np.array(getattr(model.stat, name))
    for name in ("timestep", "impratio", "tolerance", "iterations", "solver", "cone",
                 "integrator", "disableflags", "enableflags"):  # fmt: skip
        arrays[f"opt.{name}"] = np.array(getattr(model.opt, name))
    arrays["opt.gravity"] = np.array(model.opt.gravity)
    return arrays


def changed_fields(before: Mapping[str, np.ndarray], after: Mapping[str, np.ndarray]) -> set[str]:
    return {name for name in before if not np.array_equal(before[name], after[name])}


def model_digest(arrays: Mapping[str, np.ndarray]) -> str:
    """SHA-256 of the model's physics arrays (render-only fields excluded)."""
    digest = hashlib.sha256()
    for name in sorted(set(arrays) - RENDER_FIELDS):
        digest.update(f"{name}{arrays[name].shape}{arrays[name].dtype.str}".encode())
        digest.update(np.ascontiguousarray(arrays[name]).tobytes())
    return digest.hexdigest()


def _body_geom(model: Any, body: str) -> int:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    geoms = [g for g in range(model.ngeom) if body_id >= 0 and model.geom_bodyid[g] == body_id]
    if len(geoms) != 1:
        raise ModelContractError(f"expected one body {body!r} with one geom, found {len(geoms)}")
    return geoms[0]


class ModelPatch:
    """Applies the physical parameters to one live ``mjModel`` and undoes them exactly.

    The unmodified model is recorded on construction, so create the patch right after the
    environment. ``apply`` always starts from that record, never from the current values, so
    repeated or reordered calls cannot accumulate.
    """

    def __init__(self, model: Any):
        self.model = model
        self.object_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, OBJECT_BODY)
        self.object_geom = _body_geom(model, OBJECT_BODY)
        self.table_geom = _body_geom(model, TABLE_BODY)
        self.pristine = model_arrays(model)
        self._check_contract()
        self.expected = self.pristine
        self.params = NOMINAL

    def _check_contract(self) -> None:
        m = self.model
        friction = m.geom_friction[:, SLIDING]
        checks = {
            "the model has no actuators": m.nu == 0,
            "one mocap body drives the gripper": m.nmocap == 1,
            "no explicit contact pairs override geom friction": m.npair == 0,
            "no global contact override": not (
                m.opt.enableflags & mujoco.mjtEnableBit.mjENBL_OVERRIDE
            ),
            "nominal object mass is 2 kg": m.body_mass[self.object_body] == NOMINAL.object_mass_kg,
            "nominal sliding friction is 1 on every geom": bool(
                np.all(friction == NOMINAL.table_friction)
            ),
            "geom priorities are equal": bool(np.all(m.geom_priority == m.geom_priority[0])),
            "object and table contacts have condim 3": bool(
                np.all(m.geom_condim[[self.object_geom, self.table_geom]] == 3)
            ),
            "the object is a 5 cm cube": bool(
                np.allclose(m.geom_size[self.object_geom], OBJECT_EDGE_M / 2)
            ),
        }  # fmt: skip
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise ModelContractError(
                "unexpected FetchPush model; not true that: " + "; ".join(failed)
            )

    def restore(self) -> None:
        """Write the original values back, and check nothing else was changed meanwhile."""
        self.check()
        for name in (*DIRECT_FIELDS, *DERIVED_FIELDS):
            getattr(self.model, name)[...] = self.pristine[name]
        for name in DERIVED_STATS:
            setattr(self.model.stat, name, float(self.pristine[f"stat.{name}"]))
        self.expected, self.params = self.pristine, NOMINAL
        self.check()

    def apply(self, params: DynamicsParams) -> None:
        """Restore the original model, then apply the mass and friction of ``params``."""
        self.restore()
        m = self.model
        physical = params.shifted & {"object_mass_kg", "table_friction"}
        if physical:
            if "object_mass_kg" in physical:
                scale = params.object_mass_kg / NOMINAL.object_mass_kg
                m.body_mass[self.object_body] = params.object_mass_kg
                m.body_inertia[self.object_body] *= scale
                mujoco.mj_setConst(m, mujoco.MjData(m))  # scratch data: the live state is kept
            if "table_friction" in physical:
                m.geom_friction[[self.object_geom, self.table_geom], SLIDING] = (
                    params.table_friction
                )
            self.expected = model_arrays(m)
            allowed = {*DIRECT_FIELDS, *DERIVED_FIELDS, *(f"stat.{n}" for n in DERIVED_STATS)}
            unexpected = changed_fields(self.pristine, self.expected) - allowed - RENDER_FIELDS
            if unexpected:
                raise ModelContractError(f"applying {params} also changed {sorted(unexpected)}")
        self.params = params

    def check(self) -> None:
        """Raise if the live model differs from what the last ``apply``/``restore`` left."""
        drift = changed_fields(self.expected, model_arrays(self.model)) - RENDER_FIELDS
        if drift:
            raise ModelContractError(f"the model was modified outside ModelPatch: {sorted(drift)}")

    def effective_friction(self) -> dict[str, float]:
        """Sliding friction MuJoCo will use per contact type: the maximum over the two geoms."""
        friction = self.model.geom_friction[:, SLIDING]
        finger = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "robot0:r_gripper_finger_link"
        )
        obj, table = friction[self.object_geom], friction[self.table_geom]
        return {
            "object_table": float(max(obj, table)),
            "object_finger": float(max(obj, friction[finger])),
            "finger_table": float(max(table, friction[finger])),
        }
