"""Speed up the observations of a MiniGrid environment with Rust.

Usage:
    env = gym.make("MiniGrid-DoorKey-8x8-v0")
    accelerate(env)  # same behavior, observations computed in Rust

How it works: we keep an encoded copy (numpy, w × h × 3) of the grid,
updated on every change, and Rust computes the agent's view from that
copy instead of walking Python objects.
"""

from __future__ import annotations

import numpy as np
from minigrid.minigrid_env import MiniGridEnv

from ._core import gen_obs_image

__all__ = ["accelerate", "gen_obs_image"]

_EMPTY = (1, 0, 0)


def _encode(obj) -> tuple[int, int, int]:
    return _EMPTY if obj is None else obj.encode()


class _GridCache:
    """Encoded copy of the grid, kept in sync through `Grid.set`."""

    def __init__(self) -> None:
        self.grid = None
        self.enc: np.ndarray | None = None

    def attach(self, grid) -> None:
        self.grid = grid
        self.enc = np.ascontiguousarray(grid.encode())
        enc = self.enc
        original_set = type(grid).set

        def set_and_sync(i: int, j: int, v) -> None:
            original_set(grid, i, j, v)
            enc[i, j] = _encode(v)

        # Replace `set` on this grid instance only (not on the class).
        grid.set = set_and_sync


def accelerate(env) -> None:
    """Replace the environment's `gen_obs` with the Rust implementation."""
    base = env.unwrapped
    if not isinstance(base, MiniGridEnv):
        raise TypeError("accelerate() expects a MiniGrid environment")

    cache = _GridCache()

    def gen_obs():
        grid = base.grid
        if grid is not cache.grid:  # new grid (after reset): resync
            cache.attach(grid)
        enc = cache.enc

        # Opening or unlocking a door mutates the object without going
        # through `Grid.set`; it only ever affects the cell in front of the agent.
        fx, fy = base.front_pos
        if 0 <= fx < grid.width and 0 <= fy < grid.height:
            enc[fx, fy] = _encode(grid.grid[fy * grid.width + fx])

        carrying = base.carrying
        image = gen_obs_image(
            enc,
            int(base.agent_pos[0]),
            int(base.agent_pos[1]),
            int(base.agent_dir),
            base.agent_view_size,
            base.see_through_walls,
            carrying.encode() if carrying else None,
        )
        return {"image": image, "direction": base.agent_dir, "mission": base.mission}

    base.gen_obs = gen_obs
