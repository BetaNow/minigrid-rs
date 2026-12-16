"""Speed up a MiniGrid environment with Rust.

Usage:
    env = gym.make("MiniGrid-DoorKey-8x8-v0")
    accelerate(env)  # same behavior, steps and observations computed in Rust

    envs = make_vec("MiniGrid-DoorKey-8x8-v0", num_envs=64)  # see `vector`

How it works: we keep an encoded copy (numpy, w × h × 3) of the grid,
updated on every change. From that copy, Rust computes both the game logic
of a step and the agent's view, instead of walking Python objects.

Steps that change the grid (picking up or dropping an object, opening a
door or a box) still run the original Python code, as do grids holding
objects that are not built-in MiniGrid objects, and grids whose accessors
were replaced (a `Grid` subclass, or `get`, `slice`... patched on the class
or on one grid).

The objects attached to the environment and its grid are instances of
module-level classes (not closures), so accelerated environments can be
pickled and deep-copied, and copies of a grid stay independent.
"""

from __future__ import annotations

import operator
import types

import numpy as np
from minigrid.core.grid import Grid
from minigrid.core.world_object import Ball, Box, Door, Floor, Goal, Key, Lava, Wall
from minigrid.minigrid_env import MiniGridEnv

from ._core import __version__, gen_obs_image, step_and_observe

__all__ = ["RustVectorEnv", "__version__", "accelerate", "gen_obs_image", "make_vec"]

_EMPTY = (1, 0, 0)
_EVENT_GOAL = 1  # see EVENT_* in src/lib.rs

# Objects whose behavior Rust reproduces. Subclasses are excluded on purpose:
# they may override `can_overlap`, `toggle`, etc.
_BUILTIN_OBJECTS = frozenset({Wall, Floor, Door, Key, Ball, Box, Goal, Lava})


# Grid methods whose result Rust reproduces. MiniGrid lets a wrapper or a
# subclass replace them (to hide cells from the agent, for example).
_GET, _SET, _SLICE = Grid.get, Grid.set, Grid.slice
_ROTATE_LEFT, _PROCESS_VIS, _ENCODE = Grid.rotate_left, Grid.process_vis, Grid.encode


def _rust_can_read(grid, sync: _SyncedSet | None) -> bool:
    """Whether Rust may read `grid` through its mirror.

    True for a plain `Grid` whose methods nobody replaced, on the class or
    on this grid, apart from `set`, which must be `sync` (None: not set on
    the instance). Otherwise the original Python code runs, so custom
    accessors are respected. This runs on every step, so it is kept to
    identity checks.
    """
    if type(grid) is not Grid:
        return False
    attrs = grid.__dict__
    # A plain grid holds width, height and grid, plus `set` once accelerated;
    # any other entry (`get`, `slice`...) may override a method.
    if attrs.get("set") is not sync or len(attrs) != (3 if sync is None else 4):
        return False
    return (
        Grid.get is _GET
        and Grid.set is _SET
        and Grid.slice is _SLICE
        and Grid.rotate_left is _ROTATE_LEFT
        and Grid.process_vis is _PROCESS_VIS
        and Grid.encode is _ENCODE
    )


def _encode(obj) -> tuple[int, int, int]:
    return _EMPTY if obj is None else obj.encode()


def _is_custom(obj) -> bool:
    return obj is not None and type(obj) not in _BUILTIN_OBJECTS


def _encode_grid(grid) -> tuple[np.ndarray, bool]:
    """Same result as `grid.encode()`, plus whether the grid holds custom objects.

    `Grid.encode` writes every cell into numpy one value at a time, empty
    cells included. Here only occupied cells are encoded, in one pass, and
    numpy is written once. This runs at every reset.
    """
    width, height = grid.width, grid.height
    flat = np.empty((height * width, 3), dtype=np.uint8)
    flat[:] = _EMPTY
    cells, codes = [], []
    custom = False
    for k, obj in enumerate(grid.grid):
        if obj is not None:
            cells.append(k)
            codes.append(obj.encode())
            if type(obj) not in _BUILTIN_OBJECTS:
                custom = True
    if cells:
        flat[cells] = codes
    # `grid.grid` is indexed [j * width + i]; the mirror is indexed [i, j].
    enc = np.ascontiguousarray(flat.reshape(height, width, 3).transpose(1, 0, 2))
    return enc, custom


class _SyncedSet:
    """Replacement for `Grid.set` on one grid: sets the cell, then updates the mirror.

    It holds its grid and mirror as attributes, so when the grid is copied
    (`Grid.copy()` uses deepcopy) or pickled, the copy gets its own grid and
    mirror instead of writing into the original ones.

    `custom` becomes true as soon as the grid holds an object Rust does not
    know; from then on, every step of that grid runs in Python.
    """

    def __init__(self, grid, enc: np.ndarray, custom: bool) -> None:
        self.grid = grid
        self.enc = enc
        self.custom = custom

    def __call__(self, i: int, j: int, v) -> None:
        type(self.grid).set(self.grid, i, j, v)
        self.enc[i, j] = _encode(v)
        if _is_custom(v):
            self.custom = True


class _RustObservation:
    """Replacement for `MiniGridEnv.gen_obs`, computing the image in Rust."""

    def __init__(self, env: MiniGridEnv) -> None:
        self.env = env
        self.grid = None
        self.enc: np.ndarray | None = None
        self.sync: _SyncedSet | None = None

    def _attach(self, grid) -> None:
        """Build the mirror of a new grid and keep it in sync through `Grid.set`."""
        self.grid = grid
        self.enc, custom = _encode_grid(grid)
        self.sync = _SyncedSet(grid, self.enc, custom)
        grid.set = self.sync  # on this instance only

    def ready(self, grid) -> bool:
        """Whether Rust can read `grid`; attaches it first if it is new.

        A new grid comes from a reset, or replaced the previous one.
        """
        if grid is self.grid:
            return _rust_can_read(grid, self.sync)
        # A copy of an accelerated grid carries a copy of its `_SyncedSet`.
        own_set = grid.__dict__.get("set")
        if not (type(own_set) is _SyncedSet and own_set.grid is grid):
            own_set = None
        if not _rust_can_read(grid, own_set):
            return False
        self._attach(grid)
        return True

    def __call__(self) -> dict:
        env = self.env
        grid = env.grid
        if not self.ready(grid):
            return MiniGridEnv.gen_obs(env)
        enc = self.enc

        # Opening or unlocking a door mutates the object without going
        # through `Grid.set`; it only ever affects the cell in front of the agent.
        fx, fy = env.front_pos
        if 0 <= fx < grid.width and 0 <= fy < grid.height:
            enc[fx, fy] = _encode(grid.grid[fy * grid.width + fx])

        carrying = env.carrying
        image = gen_obs_image(
            enc,
            int(env.agent_pos[0]),
            int(env.agent_pos[1]),
            int(env.agent_dir),
            env.agent_view_size,
            env.see_through_walls,
            carrying.encode() if carrying else None,
        )
        return {"image": image, "direction": env.agent_dir, "mission": env.mission}


class _RustStep(MiniGridEnv):
    """Placed just above `MiniGridEnv` in the class hierarchy of an accelerated env.

    Environments that override `step` and call `super().step()` (BabyAI,
    KeyCorridor, DynamicObstacles...) reach this method, so their own logic
    still runs around it.
    """

    def step(self, action):
        obs_fn = self.__dict__.get("gen_obs")
        if type(obs_fn) is _RustObservation and self.render_mode != "human":
            if obs_fn.ready(self.grid) and not obs_fn.sync.custom:
                try:
                    action_id = operator.index(action)
                except TypeError:
                    action_id = None  # let the original code reject it
                if action_id is not None:
                    x, y = self.agent_pos
                    carrying = self.carrying
                    result = step_and_observe(
                        obs_fn.enc,
                        int(x),
                        int(y),
                        int(self.agent_dir),
                        action_id,
                        self.agent_view_size,
                        self.see_through_walls,
                        None if carrying is None else carrying.encode(),
                    )
                    if result is not None:
                        return self._finish_step(x, y, *result)
        return MiniGridEnv.step(self, action)

    def _finish_step(self, x, y, new_x, new_y, new_dir, event, image):
        """Apply a step computed in Rust, as `MiniGridEnv.step` would."""
        self.step_count += 1
        self.agent_dir = new_dir
        if new_x != x or new_y != y:
            self.agent_pos = (new_x, new_y)
        reward = 0
        terminated = event != 0
        if event == _EVENT_GOAL:
            reward = self._reward()
        truncated = self.step_count >= self.max_steps
        obs = {"image": image, "direction": new_dir, "mission": self.mission}
        return obs, reward, terminated, truncated, {}


_FAST_CLASSES: dict[type, type] = {}


def _fast_class(cls: type) -> type:
    """`cls` with `_RustStep` inserted just above `MiniGridEnv`; cached per class."""
    fast = _FAST_CLASSES.get(cls)
    if fast is None:
        namespace = {
            "__module__": cls.__module__,
            "__qualname__": cls.__qualname__,
            "__reduce_ex__": _reduce_ex,
            "_minigrid_rs_original_class": cls,
        }
        fast = types.new_class(cls.__name__, (cls, _RustStep), exec_body=lambda ns: ns.update(namespace))
        _FAST_CLASSES[cls] = fast
    return fast


def _reduce_ex(self, protocol):
    # The generated class cannot be found by name, so pickle the original
    # class and rebuild the accelerated one when loading.
    return _rebuild, (self._minigrid_rs_original_class,), self.__dict__


def _rebuild(cls: type):
    return cls.__new__(_fast_class(cls))


def accelerate(env) -> None:
    """Compute the environment's steps and observations in Rust."""
    base = env.unwrapped
    if not isinstance(base, MiniGridEnv):
        raise TypeError("accelerate() expects a MiniGrid environment")
    if not isinstance(base.__dict__.get("gen_obs"), _RustObservation):
        base.gen_obs = _RustObservation(base)
    if not isinstance(base, _RustStep):
        try:
            base.__class__ = _fast_class(type(base))
        except TypeError:
            pass  # unusual class layout: only the observation is accelerated


# Imported last: `vector` uses the classes above.
from .vector import RustVectorEnv, make_vec  # noqa: E402
