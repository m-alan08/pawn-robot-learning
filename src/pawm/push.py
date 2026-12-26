"""A scripted pusher that keeps the gripper in contact with the cube for a planned time.

One episode is one push. The gripper rises, moves behind the cube, comes down, pushes along a
fixed heading, backs off and rests. Two properties matter for the data:

- **The pusher never sees mass, friction, gain or delay.** Until the push starts it steers by the
  gripper's observed position. The cube's position is read once, when the push is planned.
- **The push itself is open loop:** its commands depend on the plan and on time only. Together
  with the first point this lets the same commands be issued under different masses and frictions.

The gripper follows its target almost rigidly, so commands set the speed of the push and not its
force. The force follows from the speed profile, the mass and the friction.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from pawm.env import ACTION_DIM
from pawm.envs.observation_layout import OBJECT

PHASES = ("lift", "transit", "descend", "push", "retreat", "rest")
# "flick" and "release" speed up at the end, so that the cube slides on when the gripper stops: a
# flick by a fixed amount, a release up to RELEASE. Datasets store the index; only ever append.
PROFILES = ("steady", "flick", "oscillating", "release", "oscillating release")
TARGET_CONTACT_STEPS = (4, 8, 16, 32)

TABLE_HEIGHT = 0.4
FINGERTIP_BELOW_GRIP = 0.0185  # the lowest point of the fingers, below the observed position
CUBE_HALF = 0.025
FINGER_HALF_X, FINGER_HALF_Y = 0.0135, 0.0155  # both closed fingers together
TRAVEL_PER_UNIT = 0.032  # gripper travel per control step for a command of 1.0, measured
GAP = 0.010  # clearance between fingers and cube before the push
CLEAR_HEIGHT = 0.50  # grip height at which the fingers pass over the cube
# Share of the remaining distance requested per step. Higher values oscillate with a delay of 3
# steps, lower ones are too slow with a gain of 0.7.
STEERING = 0.22
RETREAT_STEPS, RETREAT_SPEED = 3, 0.012
FLICK = (0.006, 0.012, 0.018)  # added to the speed in the last steps of a "flick" push
RELEASE = (0.012, 0.021, 0.030)  # lowest speeds in the last steps of a "release" push
MIN_SPEED, MAX_SPEED = 0.0025, 0.022  # gripper travel per control step, m
MAX_PATH = 0.24
# The arm cannot reach x > 1.52 m; the table spans x 1.05-1.55 and y 0.4-1.1 m.
GRIP_AREA = ((1.09, 1.50), (0.44, 1.06))
CUBE_AREA = ((1.10, 1.51), (0.45, 1.05))


class PlanError(ValueError):
    pass


@dataclass(frozen=True)
class PushPlan:
    target_contact_steps: int
    profile: int  # index into PROFILES
    heading: float  # direction of the push in the table plane, rad from +x
    lateral_offset: float  # of the pusher from the line through the cube's centre, m
    tip_height: float  # of the fingertips above the table, m
    speed: float  # gripper travel per control step, m
    start: tuple[float, float]  # gripper position before the push

    def speeds(self) -> np.ndarray:
        """Requested travel in each step of the push. The first steps close the gap."""
        count = self.target_contact_steps + max(1, round(GAP / self.speed))
        speeds = np.full(count, self.speed)
        name = PROFILES[self.profile]
        if name.startswith("oscillating"):
            speeds *= 1 + 0.6 * np.sin(2 * np.pi * np.arange(count) / 8)
        if name == "flick":
            speeds[-len(FLICK) :] += FLICK
        elif name.endswith("release"):
            speeds[-len(RELEASE) :] = np.maximum(speeds[-len(RELEASE) :], RELEASE)
        return speeds


def touching_distance(heading: float) -> float:
    """Distance between the grip and an axis-aligned cube when the fingers first touch it."""
    c, s = abs(np.cos(heading)), abs(np.sin(heading))
    return float(
        min((CUBE_HALF + FINGER_HALF_X) / max(c, 1e-9), (CUBE_HALF + FINGER_HALF_Y) / max(s, 1e-9))
    )


def _inside(point: np.ndarray, area: tuple[tuple[float, float], tuple[float, float]]) -> bool:
    return all(low < value < high for value, (low, high) in zip(point, area, strict=True))


def plan_push(
    cube: np.ndarray, target: int, profile: int, rng: np.random.Generator, tries: int = 2000
) -> PushPlan:
    """Draw heading, speed, offset and height until the push fits the workspace."""
    fastest = min(MAX_SPEED, MAX_PATH / target)
    for _ in range(tries):
        heading = rng.uniform(0, 2 * np.pi)
        speed = np.exp(rng.uniform(np.log(MIN_SPEED), np.log(fastest)))
        offset, tip = rng.uniform(-0.010, 0.010), rng.uniform(0.004, 0.018)
        along = np.array([np.cos(heading), np.sin(heading)])
        across = np.array([-along[1], along[0]])
        start = cube - along * (touching_distance(heading) + GAP) + across * offset
        plan = PushPlan(target, profile, heading, offset, tip, float(speed), tuple(start.tolist()))
        path = float(plan.speeds().sum())
        ends = (start + along * path, cube + along * (path + CUBE_HALF))
        if (
            _inside(start, GRIP_AREA)
            and _inside(ends[0], GRIP_AREA)
            and _inside(ends[1], CUBE_AREA)
        ):
            return plan
    raise PlanError(f"no push of {target} steps fits the workspace from cube position {cube}")


class Pusher:
    """Carries out one plan. Call it once per control step with the observation."""

    def __init__(self, plan: PushPlan):
        self.plan = plan
        self.phases: list[int] = []  # one per issued command
        self._phase = 0
        self._count = 0
        self._recent = deque([np.zeros(3)] * 4, maxlen=4)
        along = np.array([np.cos(plan.heading), np.sin(plan.heading)])
        self._along = np.append(along, 0.0)
        self._speeds = plan.speeds()
        self._start = np.array([*plan.start, TABLE_HEIGHT + FINGERTIP_BELOW_GRIP + plan.tip_height])

    def __call__(
        self, observation: np.ndarray, goal: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        move = np.clip(self._move(observation[OBJECT.slices["gripper_position"]]), -1.0, 1.0)
        self._recent.append(move)
        self.phases.append(self._phase)
        command = np.zeros(ACTION_DIM, dtype=np.float32)
        command[:3] = move
        return command

    def _next(self) -> None:
        self._phase, self._count = self._phase + 1, 0

    def _settled(self) -> bool:
        """No movement is still to come, even if recent commands have not taken effect yet."""
        return float(np.linalg.norm(sum(self._recent))) * TRAVEL_PER_UNIT < 0.003

    def _move(self, grip: np.ndarray) -> np.ndarray:
        self._count += 1
        if PHASES[self._phase] == "lift":
            if self._count <= 3:
                return np.array([0.0, 0.0, 1.0])
            self._next()
        if PHASES[self._phase] == "transit":
            error = np.array([*self._start[:2], CLEAR_HEIGHT]) - grip
            if np.linalg.norm(error[:2]) >= 0.003 or not self._settled():
                return error * STEERING / TRAVEL_PER_UNIT
            self._next()
        if PHASES[self._phase] == "descend":
            error = self._start - grip
            close = np.linalg.norm(error[:2]) < 0.004 and abs(error[2]) < 0.002
            if not close or not self._settled():
                return error * STEERING / TRAVEL_PER_UNIT
            self._next()
            self._count = 1
        if PHASES[self._phase] == "push":
            if self._count <= len(self._speeds):
                return self._along * self._speeds[self._count - 1] / TRAVEL_PER_UNIT
            self._next()
            self._count = 1
        if PHASES[self._phase] == "retreat":
            if self._count <= RETREAT_STEPS:
                return -self._along * RETREAT_SPEED / TRAVEL_PER_UNIT
            self._next()
        return np.zeros(3)
