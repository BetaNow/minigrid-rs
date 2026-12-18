"""Many MiniGrid environments stepped together, with one Rust call per step.

Usage:
    envs = minigrid_rs.make_vec("MiniGrid-DoorKey-8x8-v0", num_envs=64)
    obs, infos = envs.reset(seed=0)
    obs, rewards, terminations, truncations, infos = envs.step(actions)

`RustVectorEnv` behaves like Gymnasium's `SyncVectorEnv` with the default
`NEXT_STEP` autoreset mode: same observations, rewards and episode ends,
byte for byte. The difference is how the envs are stepped. One Rust call
steps every env whose step it can compute and writes their observations
straight into the batch. The rest still go through their own Python
`step`, one by one:

- envs whose class overrides `step` (BabyAI, KeyCorridor...), envs with
  extra wrappers, and envs rendering in "human" mode, at every step;
- steps that change the grid (picking up, dropping, toggling a door or a
  box), and grids holding custom objects;
- resets.

When a wrapper changes the observation's layout (`ImgObsWrapper`,
`DirectionObsWrapper`, `SymbolicObsWrapper`...), there is nothing to batch
in Rust: the vector env then hands everything to a `SyncVectorEnv` over the
same (accelerated) envs.

Each env's Python state (`agent_pos`, `agent_dir`, `step_count`) is kept
up to date, so code that reads it sees what `SyncVectorEnv` would show.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.error import ResetNeeded
from gymnasium.vector import AutoresetMode, SyncVectorEnv, VectorEnv
from gymnasium.vector.utils import batch_space
from gymnasium.wrappers import OrderEnforcing, PassiveEnvChecker
from minigrid.core.mission import MissionSpace

from . import _RustObservation, _RustStep, accelerate
from ._core import step_batch

__all__ = ["RustVectorEnv", "make_vec"]

_EVENT_GOAL = 1  # see EVENT_* in src/lib.rs
_EVENT_PYTHON = 255
_NOTHING_CARRIED = (0, 0, 0)
# Wrappers added by `gym.make` that do not change what a step returns.
_PASSIVE_WRAPPERS = (OrderEnforcing, PassiveEnvChecker)
_PLACEHOLDER_GRID = np.zeros((1, 1, 3), dtype=np.uint8)


def make_vec(env_id: str, num_envs: int, **kwargs: Any) -> RustVectorEnv:
    """`num_envs` copies of `gym.make(env_id, **kwargs)`, stepped together."""
    return RustVectorEnv([lambda: gym.make(env_id, **kwargs)] * num_envs)


def _rust_can_step(env: gym.Env) -> bool:
    """Whether every step of this env can go through `step_batch`."""
    while isinstance(env, gym.Wrapper):
        if type(env) not in _PASSIVE_WRAPPERS:
            return False
        env = env.env
    return (
        isinstance(env, _RustStep)
        and type(env).step is _RustStep.step  # the class does not override `step`
        and env.render_mode != "human"
    )


def _has_minigrid_layout(space: gym.Space) -> bool:
    """Whether observations are MiniGrid's own dict: a square uint8 `image`
    (any view size), plus `direction` and a `mission` string."""
    if not (isinstance(space, spaces.Dict) and space.spaces.keys() == {"image", "direction", "mission"}):
        return False
    image = space["image"]
    return (
        isinstance(image, spaces.Box)
        and image.dtype == np.uint8
        and len(image.shape) == 3
        and image.shape[0] == image.shape[1]
        and image.shape[2] == 3
        and isinstance(space["direction"], spaces.Discrete)
        and isinstance(space["mission"], MissionSpace)  # not encoded as numbers
    )


class RustVectorEnv(VectorEnv):
    """A `SyncVectorEnv` for MiniGrid that steps the envs in one Rust call."""

    def __init__(self, env_fns: Sequence[Callable[[], gym.Env]]) -> None:
        super().__init__()
        self.envs = [env_fn() for env_fn in env_fns]
        for env in self.envs:
            accelerate(env)
        # Observations of another layout: a plain `SyncVectorEnv` does the work.
        self._sync_vec: SyncVectorEnv | None = None
        if not all(_has_minigrid_layout(env.observation_space) for env in self.envs):
            self._sync_vec = sync = SyncVectorEnv([lambda env=env: env for env in self.envs])
            self.num_envs = sync.num_envs
            self.autoreset_mode = sync.autoreset_mode
            self.metadata = sync.metadata
            self.render_mode = sync.render_mode
            self.single_action_space = sync.single_action_space
            self.action_space = sync.action_space
            self.single_observation_space = sync.single_observation_space
            self.observation_space = sync.observation_space
            return
        self.num_envs = n = len(self.envs)
        first = self.envs[0]
        self.autoreset_mode = AutoresetMode.NEXT_STEP
        self.metadata = dict(first.metadata)
        self.metadata["autoreset_mode"] = self.autoreset_mode
        self.render_mode = first.render_mode
        self.single_action_space = first.action_space
        self.action_space = batch_space(self.single_action_space, n)
        self.single_observation_space = first.observation_space
        self.observation_space = batch_space(self.single_observation_space, n)
        for env in self.envs:
            if env.observation_space != self.single_observation_space:
                raise RuntimeError("every env must have the same observation space")

        self._bases = [env.unwrapped for env in self.envs]
        view = self.single_observation_space["image"].shape[0]
        self._rust_ok = np.array([_rust_can_step(env) for env in self.envs])

        # State of every env, as numpy arrays for `step_batch`. Kept in sync
        # with the Python attributes of the envs.
        self._pos = np.zeros((n, 2), dtype=np.int64)
        self._dirs = np.zeros(n, dtype=np.int64)
        self._carried = np.zeros((n, 3), dtype=np.uint8)
        self._see_through_walls = np.zeros(n, dtype=bool)
        self._grids = [_PLACEHOLDER_GRID] * n
        self._missions = [""] * n
        self._batched = np.zeros(n, dtype=bool)  # stepped by Rust right now
        self._events = np.zeros(n, dtype=np.uint8)
        self._images = np.zeros((n, view, view, 3), dtype=np.uint8)
        self._autoreset = np.zeros(n, dtype=bool)
        self._has_reset = False
        # `_SyncedSet` (and its `doors_version`) of each env stepped by Rust.
        self._syncs: list = [None] * n
        self._door_versions: list = [None] * n
        # Every door of those envs, as `(entry, mirror, i, j)`; rebuilt when
        # the set of doors of an env changed.
        self._doors: list = []
        self._doors_stale = True

    def _store_obs(self, i: int, obs: dict) -> None:
        """Put the observation returned by env `i` into the batch.

        Called after `_sync_from_env(i)`. A wrapper may have changed the
        values (not the layout), so they are taken from the observation; for
        the envs stepped in Rust, they match the state copied from the env.
        """
        self._images[i] = obs["image"]
        self._dirs[i] = obs["direction"]
        self._missions[i] = obs["mission"]

    def _sync_from_env(self, i: int) -> None:
        """Copy the state of env `i` into the arrays, after Python changed it."""
        base = self._bases[i]
        x, y = base.agent_pos
        self._pos[i] = (int(x), int(y))
        self._dirs[i] = int(base.agent_dir)
        carrying = base.carrying
        self._carried[i] = _NOTHING_CARRIED if carrying is None else carrying.encode()
        self._missions[i] = base.mission
        obs_fn = base.__dict__.get("gen_obs")
        batched = (
            bool(self._rust_ok[i])
            and type(obs_fn) is _RustObservation
            and obs_fn.ready(base.grid)
            and not obs_fn.sync.custom
        )
        self._batched[i] = batched
        sync = obs_fn.sync if batched else None
        version = None if sync is None else (sync, sync.doors_version)
        if version != self._door_versions[i]:
            self._door_versions[i] = version
            self._doors_stale = True
        self._syncs[i] = sync
        if batched:
            self._grids[i] = obs_fn.enc
            self._see_through_walls[i] = base.see_through_walls

    def _refresh_doors(self) -> None:
        """`_SyncedSet.refresh_doors` for every env stepped by Rust, in one loop."""
        if self._doors_stale:
            self._doors = [
                (entry, sync.enc, i, j)
                for sync in self._syncs
                if sync is not None
                for (i, j), entry in sync.doors.items()
            ]
            self._doors_stale = False
        for entry, enc, i, j in self._doors:
            door = entry[0]
            state = 0 if door.is_open else 2 if door.is_locked else 1
            if state != entry[1]:
                entry[1] = state
                enc[i, j, 2] = state

    def _observations(self) -> dict:
        return {
            "direction": self._dirs.copy(),
            "image": self._images.copy(),
            "mission": tuple(self._missions),
        }

    def reset(
        self,
        *,
        seed: int | list[int | None] | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict, dict[str, Any]]:
        if self._sync_vec is not None:
            return self._sync_vec.reset(seed=seed, options=options)
        n = self.num_envs
        if seed is None:
            seed = [None] * n
        elif isinstance(seed, int):
            seed = [seed + i for i in range(n)]
        if len(seed) != n:
            raise ValueError(f"expected {n} seeds, got {len(seed)}")
        to_reset = range(n)
        if options is not None and "reset_mask" in options:
            options = dict(options)
            mask = np.asarray(options.pop("reset_mask"), dtype=bool)
            if mask.shape != (n,) or not mask.any():
                raise ValueError("reset_mask must be a boolean array of shape (num_envs,) with a True value")
            to_reset = np.flatnonzero(mask).tolist()
        self._has_reset = True

        infos: dict[str, Any] = {}
        for i in to_reset:
            obs, info = self.envs[i].reset(seed=seed[i], options=options)
            self._autoreset[i] = False
            self._sync_from_env(i)
            self._store_obs(i, obs)
            infos = self._add_info(infos, info, i)
        return self._observations(), infos

    def step(self, actions) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        if self._sync_vec is not None:
            return self._sync_vec.step(actions)
        if not self._has_reset:
            raise ResetNeeded("call reset() before step()")
        n = self.num_envs
        actions = np.asarray(actions)
        if actions.shape != (n,):
            raise ValueError(f"expected {n} actions, got shape {actions.shape}")
        rewards = np.zeros(n, dtype=np.float64)
        terminations = np.zeros(n, dtype=bool)
        truncations = np.zeros(n, dtype=bool)

        in_rust = self._batched & ~self._autoreset
        in_python = np.flatnonzero(~in_rust).tolist()
        indices = np.flatnonzero(in_rust)
        if indices.size and np.issubdtype(actions.dtype, np.integer):
            self._refresh_doors()
            step_batch(
                self._grids,
                indices,
                actions.astype(np.int64, copy=False),
                self._pos,
                self._dirs,
                self._carried,
                self._see_through_walls,
                self._events,
                self._images,
            )
            # Apply each Rust step to the env's Python state, as MiniGridEnv.step would.
            bases = self._bases
            rows = indices.tolist()
            events = self._events[indices].tolist()
            positions = self._pos[indices].tolist()
            directions = self._dirs[indices].tolist()
            for i, event, pos, direction in zip(rows, events, positions, directions):
                if event == _EVENT_PYTHON:
                    in_python.append(i)
                    continue
                base = bases[i]
                step_count = base.step_count + 1
                base.step_count = step_count
                base.agent_dir = direction
                base.agent_pos = tuple(pos)
                if event:
                    terminations[i] = True
                    if event == _EVENT_GOAL:
                        rewards[i] = base._reward()
                if step_count >= base.max_steps:
                    truncations[i] = True
        else:
            in_python = list(range(n))

        infos: dict[str, Any] = {}
        for i in sorted(in_python):
            env = self.envs[i]
            if self._autoreset[i]:
                obs, info = env.reset()
            else:
                obs, rewards[i], terminations[i], truncations[i], info = env.step(actions[i])
            self._sync_from_env(i)
            self._store_obs(i, obs)
            infos = self._add_info(infos, info, i)

        self._autoreset = terminations | truncations
        return self._observations(), rewards, terminations, truncations, infos

    def render(self) -> tuple[Any, ...] | None:
        return tuple(env.render() for env in self.envs)

    def call(self, name: str, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
        """Call a method (or read an attribute) of every env, like `SyncVectorEnv.call`."""
        if self._sync_vec is not None:
            return self._sync_vec.call(name, *args, **kwargs)
        results = []
        for i, env in enumerate(self.envs):
            value = env.get_wrapper_attr(name)
            results.append(value(*args, **kwargs) if callable(value) else value)
            self._sync_from_env(i)  # the call may have changed the env
        return tuple(results)

    def get_attr(self, name: str) -> tuple[Any, ...]:
        return tuple(env.get_wrapper_attr(name) for env in self.envs)

    def set_attr(self, name: str, values: Any) -> None:
        if self._sync_vec is not None:
            return self._sync_vec.set_attr(name, values)
        if not isinstance(values, (list, tuple)):
            values = [values] * self.num_envs
        if len(values) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} values, got {len(values)}")
        for i, (env, value) in enumerate(zip(self.envs, values)):
            env.set_wrapper_attr(name, value)
            self._sync_from_env(i)

    def close_extras(self, **kwargs: Any) -> None:
        if self._sync_vec is not None:
            self._sync_vec.close(**kwargs)
            return
        for env in self.envs:
            env.close()
