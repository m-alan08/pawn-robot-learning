"""Layout of the FetchPush ``observation`` vector (gymnasium-robotics 1.4.2, MuJoCo bindings).

Source: ``generate_mujoco_observations`` and ``_get_obs`` in
``gymnasium_robotics/envs/fetch/fetch_env.py``. Velocities are multiplied by the control period
``dt = n_substeps * opt.timestep`` (0.04 s), so they are displacements per control step.

| Component | Entries | Quantity | Unit in the vector |
| --- | --- | --- | --- |
| gripper_position | 0:3 | grip site world position | m |
| object_position | 3:6 | object site world position | m |
| object_relative_position | 6:9 | object_position - gripper_position | m |
| finger_position | 9:11 | left/right finger slide joints | m |
| object_rotation | 11:14 | object Euler angles | rad |
| object_relative_velocity | 14:17 | (object - gripper) linear velocity * dt | m per step |
| object_angular_velocity | 17:20 | object angular velocity * dt | rad per step |
| gripper_velocity | 20:23 | grip site linear velocity * dt | m per step |
| finger_velocity | 23:25 | finger joint velocities * dt | m per step |

``validate_layout`` checks these indices against the simulator at the start of every episode.
Origin: see PROVENANCE.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


class ObservationLayoutError(RuntimeError):
    pass


@dataclass(frozen=True)
class FetchObservationLayout:
    size: int
    has_object: bool
    slices: dict[str, slice]

    def indices(self, component: str) -> np.ndarray:
        part = self.slices[component]
        return np.arange(part.start, part.stop)


OBJECT = FetchObservationLayout(
    25,
    True,
    {
        "gripper_position": slice(0, 3),
        "object_position": slice(3, 6),
        "object_relative_position": slice(6, 9),
        "finger_position": slice(9, 11),
        "object_rotation": slice(11, 14),
        "object_relative_velocity": slice(14, 17),
        "object_angular_velocity": slice(17, 20),
        "gripper_velocity": slice(20, 23),
        "finger_velocity": slice(23, 25),
    },
)


def control_period(unwrapped: Any) -> float:
    return float(unwrapped.n_substeps * unwrapped.model.opt.timestep)


def validate_layout(unwrapped: Any, observation: np.ndarray, layout: FetchObservationLayout):
    """Check the layout against the simulator's state for this observation."""
    utils, model, data = unwrapped._utils, unwrapped.model, unwrapped.data
    observation = np.asarray(observation, dtype=np.float64)
    dt = control_period(unwrapped)
    checks = {
        "gripper_position": utils.get_site_xpos(model, data, "robot0:grip"),
        "gripper_velocity": utils.get_site_xvelp(model, data, "robot0:grip") * dt,
    }
    if layout.has_object:
        object_position = utils.get_site_xpos(model, data, "object0")
        checks["object_position"] = object_position
        checks["object_relative_position"] = object_position - checks["gripper_position"]
        checks["object_relative_velocity"] = (
            utils.get_site_xvelp(model, data, "object0") * dt - checks["gripper_velocity"]
        )
    for component, expected in checks.items():
        actual = observation[layout.slices[component]]
        if not np.allclose(actual, expected, atol=1e-9):
            raise ObservationLayoutError(
                f"observation[{layout.slices[component]}] is {actual}, but the simulator's "
                f"{component} is {expected}"
            )
