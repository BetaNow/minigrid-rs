"""Parity: the Rust version must behave exactly like the original.

For every MiniGrid and BabyAI environment, the original and the accelerated
versions run side by side with the same seed and the same actions, and every
observation is compared byte for byte. Further tests cover grid copies,
pickling and deep copies, which must keep both versions in lockstep.
"""

import copy
import importlib.metadata
import pickle

import gymnasium as gym
import minigrid  # noqa: F401  (registers the environments)
import numpy as np
import pytest
from minigrid.core.world_object import Wall
from minigrid.wrappers import ViewSizeWrapper

import minigrid_rs
from minigrid_rs import accelerate, gen_obs_image

ENV_IDS = sorted(
    env_id
    for env_id in gym.registry
    if env_id.startswith(("MiniGrid-", "BabyAI-")) and "Wrapper" not in env_id
)
STEPS = 2_000
MIRROR_CHECK_EVERY = 25

LEFT, RIGHT, FORWARD, PICKUP, DROP, TOGGLE = range(6)
INTERACTIVE = {"key", "ball", "box", "door"}


def random_policy(env, rng) -> int:
    return int(rng.integers(0, env.action_space.n))


def interaction_policy(env, rng) -> int:
    """Random walk that often picks up, drops and toggles objects.

    Pure random actions rarely reach events like unlocking a door with the
    right key; this policy makes them common.
    """
    base = env.unwrapped
    fx, fy = base.front_pos
    in_grid = 0 <= fx < base.grid.width and 0 <= fy < base.grid.height
    fwd = base.grid.get(fx, fy) if in_grid else None
    r = rng.random()
    if fwd is not None and fwd.type in INTERACTIVE and r < 0.6:
        return int(rng.choice([PICKUP, TOGGLE]))
    if base.carrying is not None and fwd is None and r < 0.15:
        return DROP
    return int(rng.integers(0, 3))  # left, right, forward


POLICIES = {"random": random_policy, "interact": interaction_policy}


def make_pair(env_id: str):
    try:
        ref = gym.make(env_id)
    except gym.error.DependencyNotInstalled as e:
        pytest.skip(f"optional dependency missing: {e}")
    fast = gym.make(env_id)
    accelerate(fast)
    return ref, fast


def assert_same_obs(obs_ref, obs_fast) -> None:
    assert obs_fast["image"].dtype == obs_ref["image"].dtype
    assert obs_fast["image"].shape == obs_ref["image"].shape
    np.testing.assert_array_equal(obs_fast["image"], obs_ref["image"])
    assert obs_fast["direction"] == obs_ref["direction"]
    assert obs_fast["mission"] == obs_ref["mission"]


def assert_mirror_in_sync(fast) -> None:
    """The encoded copy of the grid must match the real grid, cell for cell."""
    obs_fn = fast.unwrapped.gen_obs
    enc = getattr(obs_fn, "enc", None)
    if enc is None or obs_fn.grid is not fast.unwrapped.grid:
        return
    np.testing.assert_array_equal(enc, fast.unwrapped.grid.encode())


def run_in_lockstep(ref, fast, steps: int, policy, rng, label: str) -> None:
    for step in range(steps):
        action = policy(ref, rng)
        r1 = ref.step(action)
        r2 = fast.step(action)
        try:
            assert_same_obs(r1[0], r2[0])
            assert r1[1:4] == r2[1:4]  # reward, terminated, truncated
            if step % MIRROR_CHECK_EVERY == 0 or r1[2] or r1[3]:
                assert_mirror_in_sync(fast)
        except AssertionError as e:
            raise AssertionError(f"{label}, step {step}, action {action}") from e
        if r1[2] or r1[3]:
            assert_same_obs(ref.reset()[0], fast.reset()[0])


@pytest.mark.parametrize(
    "policy_name,seed", [("random", 0), ("random", 1), ("interact", 2)]
)
@pytest.mark.parametrize("env_id", ENV_IDS)
def test_parity(env_id: str, policy_name: str, seed: int) -> None:
    ref, fast = make_pair(env_id)
    assert_same_obs(ref.reset(seed=seed)[0], fast.reset(seed=seed)[0])
    assert_mirror_in_sync(fast)
    rng = np.random.default_rng(seed)
    run_in_lockstep(ref, fast, STEPS, POLICIES[policy_name], rng, env_id)


def test_interaction_policy_unlocks_doors() -> None:
    """Make sure the parity tests really exercise key pickup and door unlocking."""
    env = gym.make("MiniGrid-DoorKey-8x8-v0")
    rng = np.random.default_rng(0)
    picked_key = unlocked = 0
    env.reset(seed=0)
    for _ in range(5_000):
        base = env.unwrapped
        doors = [o for o in base.grid.grid if o is not None and o.type == "door"]
        was_locked = any(d.is_locked for d in doors)
        had_key = base.carrying is not None
        _, _, term, trunc, _ = env.step(interaction_policy(env, rng))
        picked_key += not had_key and base.carrying is not None
        unlocked += was_locked and not any(d.is_locked for d in doors)
        if term or trunc:
            env.reset()
    assert picked_key > 0 and unlocked > 0, (picked_key, unlocked)


GRID_ENVS = ["MiniGrid-DoorKey-8x8-v0", "BabyAI-UnlockPickup-v0", "MiniGrid-KeyCorridorS3R3-v0"]


@pytest.mark.parametrize("env_id", GRID_ENVS)
def test_grid_copy_is_independent(env_id: str) -> None:
    ref, fast = make_pair(env_id)
    ref.reset(seed=0)
    fast.reset(seed=0)
    grid = fast.unwrapped.grid
    clone = grid.copy()

    # Put a wall in every empty cell of the copy: the original must not change.
    empty = [(i, j) for j in range(grid.height) for i in range(grid.width) if grid.get(i, j) is None]
    for i, j in empty:
        clone.set(i, j, Wall())
    assert all(grid.get(i, j) is None for i, j in empty)
    assert all(isinstance(clone.get(i, j), Wall) for i, j in empty)
    assert_mirror_in_sync(fast)

    rng = np.random.default_rng(0)
    run_in_lockstep(ref, fast, 500, interaction_policy, rng, env_id)


@pytest.mark.parametrize("view_size", [3, 5, 9, 11])
@pytest.mark.parametrize(
    "env_id", ["MiniGrid-DoorKey-8x8-v0", "MiniGrid-FourRooms-v0", "BabyAI-KeyCorridor-v0"]
)
def test_other_view_sizes(env_id: str, view_size: int) -> None:
    """Every other test uses the default 7×7 view; check other sizes too."""
    ref, fast = (ViewSizeWrapper(env, agent_view_size=view_size) for env in make_pair(env_id))
    obs_ref, obs_fast = ref.reset(seed=0)[0], fast.reset(seed=0)[0]
    assert obs_fast["image"].shape == (view_size, view_size, 3)
    assert_same_obs(obs_ref, obs_fast)
    rng = np.random.default_rng(0)
    run_in_lockstep(ref, fast, 1_000, interaction_policy, rng, f"{env_id} (view {view_size})")


@pytest.mark.parametrize("view_size", [0, 1, 2, 4, 8])
def test_invalid_view_size_is_rejected(view_size: int) -> None:
    grid = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        gen_obs_image(grid, 1, 1, 0, view_size, False)


def test_version_matches_package_metadata() -> None:
    """The version lives in both Cargo.toml and pyproject.toml; they must agree."""
    assert minigrid_rs.__version__ == importlib.metadata.version("minigrid-rs")


@pytest.mark.parametrize("roundtrip", ["pickle", "deepcopy"])
@pytest.mark.parametrize("env_id", GRID_ENVS)
def test_roundtrip_keeps_parity(env_id: str, roundtrip: str) -> None:
    clone = {
        "pickle": lambda env: pickle.loads(pickle.dumps(env)),
        "deepcopy": copy.deepcopy,
    }[roundtrip]
    ref, fast = make_pair(env_id)
    ref.reset(seed=0)
    fast.reset(seed=0)
    rng = np.random.default_rng(0)
    run_in_lockstep(ref, fast, 100, interaction_policy, rng, env_id)

    ref2, fast2 = clone(ref), clone(fast)
    rng2 = np.random.default_rng(1)
    run_in_lockstep(ref2, fast2, 500, interaction_policy, rng2, f"{env_id} ({roundtrip} copy)")
    # the originals must be unaffected by what happened to the copies
    run_in_lockstep(ref, fast, 500, interaction_policy, rng, f"{env_id} (original)")
