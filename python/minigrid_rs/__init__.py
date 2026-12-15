"""Speed up the observations of a MiniGrid environment with Rust.

Usage:
    env = gym.make("MiniGrid-DoorKey-8x8-v0")
    accelerate(env)  # same behavior, observations computed in Rust

How it works: we keep an encoded copy (numpy, w × h × 3) of the grid,
updated on every change, and Rust computes the agent's view from that
copy instead of walking Python objects.

The objects attached to the environment and its grid are instances of
module-level classes (not closures), so accelerated environments can be
pickled and deep-copied, and copies of a grid stay independent.
"""

from __future__ import annotations

import numpy as np
from minigrid.minigrid_env import MiniGridEnv

from ._core import __version__, gen_obs_image

__all__ = ["__version__", "accelerate", "gen_obs_image"]

_EMPTY = (1, 0, 0)


def _encode(obj) -> tuple[int, int, int]:
    return _EMPTY if obj is None else obj.encode()


class _SyncedSet:
    """Replacement for `Grid.set` on one grid: sets the cell, then updates the mirror.

    It holds its grid and mirror as attributes, so when the grid is copied
    (`Grid.copy()` uses deepcopy) or pickled, the copy gets its own grid and
    mirror instead of writing into the original ones.
    """

    def __init__(self, grid, enc: np.ndarray) -> None:
        self.grid = grid
        self.enc = enc

    def __call__(self, i: int, j: int, v) -> None:
        type(self.grid).set(self.grid, i, j, v)
        self.enc[i, j] = _encode(v)


class _RustObservation:
    """Replacement for `MiniGridEnv.gen_obs`, computing the image in Rust."""

    def __init__(self, env: MiniGridEnv) -> None:
        self.env = env
        self.grid = None
        self.enc: np.ndarray | None = None

    def _attach(self, grid) -> None:
        """Build the mirror of a new grid and keep it in sync through `Grid.set`."""
        self.grid = grid
        self.enc = np.ascontiguousarray(grid.encode())
        grid.set = _SyncedSet(grid, self.enc)  # on this instance only

    def __call__(self) -> dict:
        env = self.env
        grid = env.grid
        if grid is not self.grid:
            self._attach(grid)  # new grid (after reset) or grid replaced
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


def accelerate(env) -> None:
    """Replace the environment's `gen_obs` with the Rust implementation."""
    base = env.unwrapped
    if not isinstance(base, MiniGridEnv):
        raise TypeError("accelerate() expects a MiniGrid environment")
    if not isinstance(base.__dict__.get("gen_obs"), _RustObservation):
        base.gen_obs = _RustObservation(base)
