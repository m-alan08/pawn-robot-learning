"""The FetchPush environment with PAWM dynamics shifts.

One control step, in order:

1. the caller issues ``commanded`` (4 numbers, stored as float32);
2. it is clipped to the action bounds [-1, 1];
3. it enters a first-in, first-out queue of ``action_delay_steps`` commands; the command that
   leaves the queue was issued that many steps earlier. The queue starts with zero commands, for
   which the gripper target is its current position;
4. that command is multiplied by ``action_gain``: this is ``executed``;
5. ``executed`` goes to ``env.step``, which moves the gripper's mocap target by 0.05 m per unit.

``executed`` is the input the simulator received, not the motion that resulted: the weld between
mocap and gripper is soft, so the gripper covers only part of the requested displacement.

The gain applies to all four entries. The fourth (gripper opening) has no effect in FetchPush,
whose fingers are blocked and which has no actuators.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

from pawm.dynamics import (
    MAX_DELAY_STEPS,
    NOMINAL,
    DynamicsParams,
    ModelPatch,
    model_digest,
)
from pawm.envs.factory import EnvConfig, make_env
from pawm.state import ContactReader

ENV_ID = "FetchPush-v4"
ACTION_DIM = 4


class ActionContractError(ValueError):
    pass


class DelayLine:
    """A deterministic FIFO queue of pending commands, zero-filled at the start of an episode."""

    def __init__(self, steps: int):
        self.steps = steps
        self.reset()

    def reset(self) -> None:
        self._pending = np.zeros((self.steps, ACTION_DIM), dtype=np.float32)

    def push(self, command: np.ndarray) -> np.ndarray:
        """Add ``command`` and return the one that is now due."""
        queue = np.concatenate([self._pending, command[None]])
        self._pending = queue[1:]
        return queue[0].copy()

    def buffer(self) -> np.ndarray:
        """Pending commands, next to execute first, zero-padded to ``MAX_DELAY_STEPS`` rows. The
        padding looks like zero commands, so read it together with the delay length."""
        padded = np.zeros((MAX_DELAY_STEPS, ACTION_DIM), dtype=np.float32)
        padded[: self.steps] = self._pending
        return padded

    def load(self, padded: np.ndarray) -> None:
        self._pending = np.asarray(padded, dtype=np.float32)[: self.steps].copy()


def apply_gain(command: np.ndarray, gain: float) -> np.ndarray:
    """Computed in float64 and rounded once to the float32 the environment receives."""
    return (np.asarray(command, dtype=np.float64) * gain).astype(np.float32)


class ShiftedDynamicsEnv(gym.Wrapper):
    """Applies ``DynamicsParams`` for whole episodes.

    ``set_dynamics`` takes effect at the next ``reset`` and stepping is refused until then, so
    the dynamics never change inside an episode. Every ``reset`` rebuilds the model from the
    unmodified one and empties the delay queue, so nothing carries over between episodes.

    The simulation substeps of a control step are run one at a time instead of in one call, only
    to observe contacts between them; the resulting motion is bit-identical (tested).
    """

    def __init__(
        self, env: gym.Env, params: DynamicsParams = NOMINAL, contact_vectors: bool = False
    ):
        super().__init__(env)
        raw: Any = env.unwrapped
        self.raw = raw
        self.patch = ModelPatch(raw.model)
        self.nominal_model_digest = model_digest(self.patch.pristine)
        self.params = params
        self._pending_change = True
        self.delay = DelayLine(params.action_delay_steps)
        self.contacts = ContactReader(raw.model, contact_vectors)
        raw._mujoco_step = self._observed_step

    def _observed_step(self, action: np.ndarray) -> None:
        for _ in range(self.raw.n_substeps):
            mujoco.mj_step(self.raw.model, self.raw.data)
            self.contacts.observe(self.raw.data)

    def set_dynamics(self, params: DynamicsParams) -> None:
        self.params = params
        self._pending_change = True

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        self._pending_change = True  # stays set if anything below fails, so step() refuses
        self.patch.apply(self.params)
        self.delay = DelayLine(self.params.action_delay_steps)
        self.contacts.clear()
        observation, info = self.env.reset(seed=seed, options=options)
        self._pending_change = False
        return observation, {**info, "disturbance_id": self.params.disturbance_id}

    def step(self, action: Any) -> tuple[Any, Any, bool, bool, dict[str, Any]]:
        if self._pending_change:
            raise RuntimeError("the dynamics are not applied; call reset() first")
        commanded = np.asarray(action, dtype=np.float32)
        if commanded.shape != (ACTION_DIM,) or not np.all(np.isfinite(commanded)):
            raise ActionContractError(f"action must be {ACTION_DIM} finite numbers, got {action!r}")
        due = self.delay.push(np.clip(commanded, -1.0, 1.0))
        executed = apply_gain(due, self.params.action_gain)
        observation, reward, terminated, truncated, info = self.env.step(executed)
        info = {
            **info,
            "commanded_action": commanded.copy(),
            "executed_action": executed.copy(),
            **(self.contacts.take_vectors() if self.contacts.vectors else {}),
            "step_contact": self.contacts.take(),
            "disturbance_id": self.params.disturbance_id,
        }
        return observation, reward, terminated, truncated, info

    def close(self) -> None:
        self.patch.restore()
        self.raw.__dict__.pop("_mujoco_step", None)
        super().close()


def make_pawm_env(
    params: DynamicsParams = NOMINAL,
    max_episode_steps: int | None = None,
    contact_vectors: bool = False,
) -> ShiftedDynamicsEnv:
    """``max_episode_steps=None`` keeps the environment's own horizon of 50."""
    config = EnvConfig(ENV_ID, max_episode_steps=max_episode_steps)
    return ShiftedDynamicsEnv(make_env(config), params, contact_vectors)
