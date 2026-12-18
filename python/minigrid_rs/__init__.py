"""Speed up a MiniGrid environment with Rust.

Usage:
    env = gym.make("MiniGrid-DoorKey-8x8-v0")
    accelerate(env)  # same behavior, steps and observations computed in Rust

    envs = make_vec("MiniGrid-DoorKey-8x8-v0", num_envs=64)  # see `vector`

How it works: we keep an encoded copy (numpy, w × h × 3) of the grid,
updated on every change. From that copy, Rust computes both the game logic
of a step and the agent's view, instead of walking Python objects.

Steps that change the grid (picking up or dropping an object, opening a
door or a box) still run the original Python code. So does everything,
observation included, in these cases:

- the grid holds an object that is not a built-in MiniGrid object, or a
  built-in object with a method replaced on the instance;
- a method that Rust reproduces was replaced: on `Grid` or on one grid
  (`get`, `slice`...), on a built-in object class (`see_behind`,
  `can_overlap`...), or on the environment (`gen_obs`, `gen_obs_grid`,
  `get_view_exts`, `front_pos`...), whether by a subclass or a patch, and
  whether before or after `minigrid_rs` was imported.

Doors are the only built-in objects whose encoding changes in place (opening,
locking). Their state is read before every step, so a script that opens a
door directly is seen at once.

The objects attached to the environment and its grid are instances of
module-level classes (not closures), so accelerated environments can be
pickled and deep-copied, and copies of a grid stay independent.
"""

from __future__ import annotations

import operator
import types

import minigrid.core.grid as _grid_module
import minigrid.core.world_object as _object_module
import minigrid.minigrid_env as _env_module
import numpy as np
from minigrid.core.actions import Actions
from minigrid.core.grid import Grid
from minigrid.core.world_object import Ball, Box, Door, Floor, Goal, Key, Lava, Wall
from minigrid.minigrid_env import MiniGridEnv

from ._core import __version__, gen_obs_image, step_and_observe

__all__ = ["RustVectorEnv", "__version__", "accelerate", "gen_obs_image", "make_vec"]

_EMPTY = (1, 0, 0)
_EVENT_GOAL = 1  # see EVENT_* in src/lib.rs

# Objects whose behavior Rust reproduces. Subclasses are excluded on purpose:
# they may override `can_overlap`, `toggle`, etc.
_BUILTIN_OBJECTS = (Wall, Floor, Door, Key, Ball, Box, Goal, Lava)
# Their methods that Rust reproduces.
_OBJECT_METHODS = frozenset({"see_behind", "can_overlap", "can_pickup", "can_contain", "toggle", "encode"})
# Methods of `MiniGridEnv` that Rust reproduces (`step` only on MiniGridEnv
# itself: subclasses overriding it call it through `super()`).
_ENV_METHODS = ("gen_obs", "gen_obs_grid", "get_view_exts", "front_pos", "dir_vec")
_GRID_METHODS = ("get", "set", "slice", "rotate_left", "process_vis", "encode")


def _is_original(fn, module, name: str) -> bool:
    """Whether `fn` is MiniGrid's own `name`, defined in `module`.

    A replacement (a subclass method, a patch, a wrapper made with
    `functools.wraps`) is compiled from another file. Checking the source
    file instead of keeping a reference taken at import also catches what
    was replaced before `minigrid_rs` was imported.
    """
    fn = getattr(fn, "fget", fn)  # properties
    code = getattr(fn, "__code__", None)
    return (
        code is not None
        and code.co_filename == module.__file__
        and fn.__name__ == name
        and not hasattr(fn, "__wrapped__")
    )


def _expected_attrs(cls) -> int:
    obj = cls("red") if cls in (Door, Box) else cls()
    return len(vars(obj))


# Number of instance attributes of a fresh built-in object. Objects with more
# are checked for a method replaced on the instance.
_OBJECT_ATTRS = {cls: _expected_attrs(cls) for cls in _BUILTIN_OBJECTS}


_OBJECT_PAIRS = [(cls, name) for cls in _BUILTIN_OBJECTS for name in sorted(_OBJECT_METHODS)]
# Last methods checked, and the outcome: the full check only runs when one changed.
_checked_objects: tuple = ((), False)
_checked_envs: dict[type, tuple] = {}


def _objects_unchanged() -> bool:
    """Whether the built-in object classes run MiniGrid's own methods."""
    global _checked_objects
    methods = tuple(getattr(cls, name) for cls, name in _OBJECT_PAIRS)
    if methods != _checked_objects[0]:
        ok = all(_is_original(fn, _object_module, name) for fn, (_, name) in zip(methods, _OBJECT_PAIRS))
        _checked_objects = (methods, ok)
    return _checked_objects[1]


def _env_unchanged(env) -> bool:
    """Whether `env` runs MiniGrid's own versions of what Rust reproduces."""
    if env.__dict__.get("actions", Actions) is not Actions:
        return False
    cls = type(env)
    methods = (MiniGridEnv.step, *(getattr(cls, name) for name in _ENV_METHODS))
    checked = _checked_envs.get(cls)
    if checked is None or methods != checked[0]:
        ok = all(
            _is_original(fn, _env_module, name)
            for fn, name in zip(methods, ("step", *_ENV_METHODS))
        )
        _checked_envs[cls] = checked = (methods, ok)
    return checked[1]


# The `Grid` methods last seen unchanged; None until they are.
_GET = _SET = _SLICE = _ROTATE_LEFT = _PROCESS_VIS = _ENCODE = None


def _grid_class_unchanged() -> bool:
    """Whether `Grid`'s methods are MiniGrid's own.

    On every step this is a few identity checks against the methods last
    found unchanged. Only when one differs are they checked again from
    their source.
    """
    global _GET, _SET, _SLICE, _ROTATE_LEFT, _PROCESS_VIS, _ENCODE
    if (
        Grid.get is _GET
        and Grid.set is _SET
        and Grid.slice is _SLICE
        and Grid.rotate_left is _ROTATE_LEFT
        and Grid.process_vis is _PROCESS_VIS
        and Grid.encode is _ENCODE
    ):
        return _GET is not None
    if not all(_is_original(getattr(Grid, name), _grid_module, name) for name in _GRID_METHODS):
        return False
    _GET, _SET, _SLICE = Grid.get, Grid.set, Grid.slice
    _ROTATE_LEFT, _PROCESS_VIS, _ENCODE = Grid.rotate_left, Grid.process_vis, Grid.encode
    return True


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
    if (  # the usual case, inlined from `_grid_class_unchanged`
        Grid.get is _GET
        and Grid.set is _SET
        and Grid.slice is _SLICE
        and Grid.rotate_left is _ROTATE_LEFT
        and Grid.process_vis is _PROCESS_VIS
        and Grid.encode is _ENCODE
        and _GET is not None
    ):
        return True
    return _grid_class_unchanged()


def _encode(obj) -> tuple[int, int, int]:
    return _EMPTY if obj is None else obj.encode()


def _is_custom(obj) -> bool:
    """Whether Rust may not know how `obj` behaves.

    True for objects that are not built-in MiniGrid objects (subclasses
    included), and for built-in objects with one of their methods replaced
    on the instance.
    """
    if obj is None:
        return False
    expected = _OBJECT_ATTRS.get(type(obj))
    if expected is None:
        return True
    attrs = obj.__dict__
    return len(attrs) > expected and not _OBJECT_METHODS.isdisjoint(attrs)


def _encode_grid(grid) -> tuple[np.ndarray, bool, dict]:
    """Same result as `grid.encode()`, plus whether the grid holds custom
    objects, and its doors.

    `Grid.encode` writes every cell into numpy one value at a time, empty
    cells included. Here only occupied cells are encoded, in one pass, and
    numpy is written once. This runs at every reset.
    """
    width, height = grid.width, grid.height
    flat = np.empty((height * width, 3), dtype=np.uint8)
    flat[:] = _EMPTY
    cells, codes = [], []
    custom = False
    doors = {}
    expected_attrs, methods = _OBJECT_ATTRS, _OBJECT_METHODS
    for k, obj in enumerate(grid.grid):
        if obj is not None:
            cells.append(k)
            code = obj.encode()
            codes.append(code)
            # `_is_custom`, inlined: this loop runs over every object at every reset.
            kind = type(obj)
            expected = expected_attrs.get(kind)
            if expected is None:
                custom = True
            else:
                attrs = obj.__dict__
                if len(attrs) > expected and not methods.isdisjoint(attrs):
                    custom = True
                elif kind is Door:
                    doors[k % width, k // width] = [obj, code[2]]
    if cells:
        flat[cells] = codes
    # `grid.grid` is indexed [j * width + i]; the mirror is indexed [i, j].
    enc = np.ascontiguousarray(flat.reshape(height, width, 3).transpose(1, 0, 2))
    return enc, custom, doors


class _SyncedSet:
    """Replacement for `Grid.set` on one grid: sets the cell, then updates the mirror.

    It holds its grid and mirror as attributes, so when the grid is copied
    (`Grid.copy()` uses deepcopy) or pickled, the copy gets its own grid and
    mirror instead of writing into the original ones.

    `custom` becomes true as soon as the grid holds an object Rust does not
    know; from then on, every step of that grid runs in Python.

    `doors` maps the position of each door to `[door, state in the mirror]`;
    `doors_version` counts the changes to that set of doors.
    """

    def __init__(self, grid, enc: np.ndarray, custom: bool, doors: dict) -> None:
        self.grid = grid
        self.enc = enc
        self.custom = custom
        self.doors = doors
        self.doors_version = 0

    def __call__(self, i: int, j: int, v) -> None:
        type(self.grid).set(self.grid, i, j, v)
        code = _encode(v)
        self.enc[i, j] = code
        if self.doors.pop((i, j), None) is not None:
            self.doors_version += 1
        if _is_custom(v):
            self.custom = True
        elif type(v) is Door:
            self.doors[i, j] = [v, code[2]]
            self.doors_version += 1

    def refresh_doors(self) -> None:
        """Copy into the mirror the doors opened, closed or locked in place.

        `Door.toggle`, or a script setting `is_open`, changes the door
        without going through `Grid.set`.
        """
        enc = self.enc
        for (i, j), entry in self.doors.items():
            door = entry[0]
            state = 0 if door.is_open else 2 if door.is_locked else 1  # as `Door.encode`
            if state != entry[1]:
                entry[1] = state
                enc[i, j, 2] = state


class _RustObservation:
    """Replacement for `MiniGridEnv.gen_obs`, computing the image in Rust."""

    def __init__(self, env: MiniGridEnv) -> None:
        self.env = env
        self.grid = None
        self.enc: np.ndarray | None = None
        self.sync: _SyncedSet | None = None
        # Whether the env and the built-in objects run MiniGrid's own code;
        # checked again whenever a new grid is attached (at every reset).
        self.trusted = False

    def _attach(self, grid) -> None:
        """Build the mirror of a new grid and keep it in sync through `Grid.set`."""
        self.grid = grid
        self.enc, custom, doors = _encode_grid(grid)
        self.sync = _SyncedSet(grid, self.enc, custom, doors)
        grid.set = self.sync  # on this instance only
        self.trusted = _env_unchanged(self.env) and _objects_unchanged()

    def ready(self, grid) -> bool:
        """Whether Rust can read `grid`; attaches it first if it is new.

        A new grid comes from a reset, or replaced the previous one.
        """
        if grid is self.grid:
            return self.trusted and _rust_can_read(grid, self.sync)
        # A copy of an accelerated grid carries a copy of its `_SyncedSet`.
        own_set = grid.__dict__.get("set")
        if not (type(own_set) is _SyncedSet and own_set.grid is grid):
            own_set = None
        if not _rust_can_read(grid, own_set):
            return False
        self._attach(grid)
        return self.trusted

    def __call__(self) -> dict:
        env = self.env
        grid = env.grid
        if not self.ready(grid) or self.sync.custom:
            # The class's own `gen_obs`: MiniGrid's, or a patch made after
            # `accelerate` (this instance attribute hides it).
            return type(env).gen_obs(env)
        if self.sync.doors:
            self.sync.refresh_doors()

        carrying = env.carrying
        image = gen_obs_image(
            self.enc,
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
            if obs_fn.ready(self.grid) and not (sync := obs_fn.sync).custom:
                if sync.doors:
                    sync.refresh_doors()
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
    if not _is_original(type(base).gen_obs, _env_module, "gen_obs"):
        return  # the class has its own `gen_obs`: leave the env as it is
    if not isinstance(base.__dict__.get("gen_obs"), _RustObservation):
        base.gen_obs = _RustObservation(base)
    if not isinstance(base, _RustStep):
        try:
            base.__class__ = _fast_class(type(base))
        except TypeError:
            pass  # unusual class layout: only the observation is accelerated


# Imported last: `vector` uses the classes above.
from .vector import RustVectorEnv, make_vec  # noqa: E402
