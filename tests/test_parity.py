"""Parity: the Rust version must behave exactly like the original.

For every MiniGrid and BabyAI environment, the original and the accelerated
versions run side by side with the same seed and the same actions, and every
observation is compared byte for byte. Further tests cover grid copies,
pickling and deep copies, which must keep both versions in lockstep.
"""

import copy
import gc
import importlib.metadata
import pickle
import subprocess
import sys
import weakref

import gymnasium as gym
import minigrid  # noqa: F401  (registers the environments)
import numpy as np
import pytest
from minigrid.core.constants import COLOR_NAMES, OBJECT_TO_IDX
from minigrid.core.grid import Grid
from minigrid.core.world_object import Ball, Box, Door, Floor, Goal, Key, Lava, Wall
from minigrid.envs import EmptyEnv
from minigrid.minigrid_env import MiniGridEnv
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


def assert_same_agent_state(ref, fast) -> None:
    a, b = ref.unwrapped, fast.unwrapped
    assert tuple(map(int, a.agent_pos)) == tuple(map(int, b.agent_pos))
    assert (a.agent_dir, a.step_count) == (b.agent_dir, b.step_count)
    assert (a.carrying is None) == (b.carrying is None)
    if a.carrying is not None:
        assert a.carrying.encode() == b.carrying.encode()


def run_in_lockstep(ref, fast, steps: int, policy, rng, label: str) -> None:
    for step in range(steps):
        action = policy(ref, rng)
        r1 = ref.step(action)
        r2 = fast.step(action)
        try:
            assert_same_obs(r1[0], r2[0])
            assert r1[1:4] == r2[1:4]  # reward, terminated, truncated
            assert_same_agent_state(ref, fast)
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


def test_fast_step_is_used(monkeypatch) -> None:
    """Moving around an empty room never needs the Python step."""
    ref, fast = make_pair("MiniGrid-Empty-8x8-v0")
    # Patching `MiniGridEnv.step` would turn Rust off (a replaced method is
    # respected), so count the steps Rust completes instead.
    rust_steps = []
    original = minigrid_rs.step_and_observe

    def counting_step_and_observe(*args):
        result = original(*args)
        rust_steps.append(result is not None)
        return result

    monkeypatch.setattr(minigrid_rs, "step_and_observe", counting_step_and_observe)
    ref.reset(seed=0)
    fast.reset(seed=0)
    rng = np.random.default_rng(0)
    # every action is handled in Rust here: there is nothing to pick up or toggle
    run_in_lockstep(ref, fast, 2_000, random_policy, rng, "Empty")
    assert len(rust_steps) == 2_000 and all(rust_steps)


class Portal(Wall):
    """A custom object: looks like a wall, but the agent can walk through it."""

    def can_overlap(self) -> bool:
        return True


def add_portals(env) -> None:
    """Replace every inner wall with a portal (the outer walls keep the agent in)."""
    grid = env.unwrapped.grid
    for j in range(1, grid.height - 1):
        for i in range(1, grid.width - 1):
            if isinstance(grid.get(i, j), Wall):
                grid.set(i, j, Portal())


def test_custom_objects_use_the_python_step() -> None:
    """Rust only knows the built-in objects; anything else must go through Python."""
    ref, fast = make_pair("MiniGrid-FourRooms-v0")
    rng = np.random.default_rng(0)
    on_portal = 0
    for episode in range(30):
        ref.reset(seed=episode)
        fast.reset(seed=episode)
        add_portals(ref)
        add_portals(fast)
        terminated = truncated = False
        while not (terminated or truncated):
            action = int(rng.choice([LEFT, RIGHT, FORWARD, FORWARD, FORWARD]))
            r1, r2 = ref.step(action), fast.step(action)
            assert_same_obs(r1[0], r2[0])
            assert r1[1:4] == r2[1:4]
            assert_same_agent_state(ref, fast)
            terminated, truncated = r1[2], r1[3]
            base = ref.unwrapped
            on_portal += isinstance(base.grid.get(*base.agent_pos), Portal)
    assert on_portal > 0  # the agent really walked through portals


def test_custom_objects_found_in_a_new_grid() -> None:
    """A grid that already holds custom objects when it is attached is detected too."""
    ref, fast = make_pair("MiniGrid-FourRooms-v0")
    ref.reset(seed=0)
    fast.reset(seed=0)
    for env in (ref, fast):
        add_portals(env)
        env.unwrapped.grid = env.unwrapped.grid.copy()  # a new grid object
    r1, r2 = ref.step(FORWARD), fast.step(FORWARD)
    assert_same_obs(r1[0], r2[0])
    assert fast.unwrapped.gen_obs.grid is fast.unwrapped.grid
    assert fast.unwrapped.gen_obs.sync.custom


def hide_goals(get):
    """Wrap a `get` so that goals read as empty cells (they stay in the grid)."""

    def get_without_goals(i, j):
        cell = get(i, j)
        return None if isinstance(cell, Goal) else cell

    return get_without_goals


def get_without_goals(grid, i, j):
    return hide_goals(Grid.__dict__["get"].__get__(grid))(i, j)


class HiddenGoalGrid(Grid):
    get = get_without_goals


def patch_grid(env, patch: str) -> None:
    """Hide the goals of `env` the way a wrapper could, without changing the cells."""
    base = env.unwrapped
    if patch == "subclass":
        grid = HiddenGoalGrid(base.width, base.height)
        grid.grid = base.grid.grid
        base.grid = grid
    elif patch == "instance get":
        base.grid.get = hide_goals(base.grid.get)
    elif patch == "instance slice":
        original_slice = base.grid.slice

        def slice_without_goals(*args):
            view = original_slice(*args)
            view.get = hide_goals(view.get)
            return view

        base.grid.slice = slice_without_goals


# From the agent's start in Empty-5x5: look all around, then walk onto the goal.
TO_THE_GOAL = [RIGHT] * 4 + [FORWARD, FORWARD, RIGHT, FORWARD, FORWARD, LEFT, LEFT]


@pytest.mark.parametrize("patch", ["subclass", "instance get", "instance slice", "class get"])
def test_custom_grid_accessors_are_respected(patch: str, monkeypatch) -> None:
    """MiniGrid builds observations through `Grid.get`, `slice`...; replacing one changes them."""
    ref, fast = make_pair("MiniGrid-Empty-5x5-v0")
    ref.reset(seed=0)
    fast.reset(seed=0)
    if patch == "class get":
        original_get = Grid.get
        monkeypatch.setattr(Grid, "get", lambda grid, i, j: hide_goals(original_get.__get__(grid))(i, j))
    else:
        patch_grid(ref, patch)
        patch_grid(fast, patch)
    for step, action in enumerate(TO_THE_GOAL):
        r1, r2 = ref.step(action), fast.step(action)
        try:
            assert_same_obs(r1[0], r2[0])
            assert r1[1:4] == r2[1:4]
            assert_same_agent_state(ref, fast)
            assert OBJECT_TO_IDX["goal"] not in r2[0]["image"][:, :, 0]
        except AssertionError as e:
            raise AssertionError(f"{patch}, step {step}, action {action}") from e
    grid = fast.unwrapped.grid
    assert isinstance(grid.grid[3 * grid.width + 3], Goal)  # hidden, but still there


def grid_with_everything() -> Grid:
    """Every built-in object in every color, and doors in every state; not square."""
    objects = [Goal(), Lava()]
    for color in COLOR_NAMES:
        objects += [cls(color) for cls in (Wall, Floor, Key, Ball, Box)]
        objects += [Door(color), Door(color, is_open=True), Door(color, is_locked=True)]
    grid = Grid(7, 11)
    for k, obj in enumerate(objects):
        grid.set(k % 7, k // 7, obj)
    return grid


def test_mirror_matches_grid_encode() -> None:
    grid = grid_with_everything()
    enc, custom, doors = minigrid_rs._encode_grid(grid)
    assert enc.dtype == np.uint8 and enc.flags.c_contiguous and enc.flags.writeable
    np.testing.assert_array_equal(enc, grid.encode())
    assert not custom
    expected = {
        (i, j): grid.get(i, j)
        for i in range(grid.width)
        for j in range(grid.height)
        if isinstance(grid.get(i, j), Door)
    }
    assert doors.keys() == expected.keys()
    for pos, (door, state) in doors.items():
        assert door is expected[pos]
        assert state == door.encode()[2]


def purple_encode() -> tuple[int, int, int]:
    return (OBJECT_TO_IDX["wall"], 3, 0)


@pytest.mark.parametrize("patch", ["subclass", "instance"])
def test_mirror_uses_each_custom_object_own_encode(patch: str) -> None:
    """A custom object next to identical-looking built-in ones keeps its own encoding."""
    grid = Grid(4, 3)
    grid.horz_wall(0, 0)
    wall = Portal() if patch == "subclass" else Wall()
    wall.encode = purple_encode
    grid.set(2, 0, wall)
    enc, custom, _ = minigrid_rs._encode_grid(grid)
    assert custom
    np.testing.assert_array_equal(enc, grid.encode())
    assert tuple(enc[2, 0]) == purple_encode()


def test_mirror_follows_changed_attributes() -> None:
    """The encoding is only reused between objects of the same type and color."""
    grid = Grid(4, 3)
    grid.horz_wall(0, 0)
    grid.get(1, 0).color = "red"
    grid.get(3, 0).type = "ball"
    enc, _, _ = minigrid_rs._encode_grid(grid)
    np.testing.assert_array_equal(enc, grid.encode())


def test_finished_episodes_free_their_grid() -> None:
    """A reset frees the previous grid at once, without the garbage collector."""
    _, fast = make_pair("MiniGrid-DoorKey-6x6-v0")
    fast.reset(seed=0)
    previous = weakref.ref(fast.unwrapped.grid)
    gc.disable()
    try:
        fast.reset(seed=1)
        assert previous() is None
    finally:
        gc.enable()


def test_previous_grid_can_be_used_again() -> None:
    """A grid kept from an earlier episode, modified, then put back in the env."""
    ref, fast = make_pair("MiniGrid-DoorKey-6x6-v0")
    kept = []
    for env in (ref, fast):
        env.reset(seed=0)
        kept.append(env.unwrapped.grid)
        env.reset(seed=1)
        kept[-1].set(1, 1, None)
        kept[-1].set(2, 1, Ball("blue"))
        env.unwrapped.grid = kept[-1]
        env.unwrapped.agent_pos, env.unwrapped.agent_dir = (1, 1), 0
    run_in_lockstep(ref, fast, 200, interaction_policy, np.random.default_rng(0), "previous grid")


class GlassWall(Wall):
    """A custom object: a wall the agent can see through."""

    def see_behind(self) -> bool:
        return True


def glass_wall_on_instance() -> Wall:
    wall = Wall()
    wall.see_behind = lambda: True
    return wall


@pytest.mark.parametrize("patch", ["subclass", "instance", "class"])
def test_transparent_walls_are_respected(patch: str, monkeypatch) -> None:
    """A wall made transparent shows the goal behind it, as in Python."""
    ref, fast = make_pair("MiniGrid-Empty-5x5-v0")
    ref.reset(seed=0)
    fast.reset(seed=0)
    if patch == "class":
        monkeypatch.setattr(Wall, "see_behind", lambda self: True)
    make_wall = {"subclass": GlassWall, "instance": glass_wall_on_instance, "class": Wall}[patch]
    for env in (ref, fast):
        env.unwrapped.see_through_walls = False  # True in the Empty envs
        for j in range(1, 4):  # a wall between the agent at (1, 1) and the goal at (3, 3)
            env.unwrapped.grid.set(2, j, make_wall())
    if patch == "class":  # a patched class is seen when the next grid is attached
        fast.unwrapped.grid = fast.unwrapped.grid.copy()
        ref.unwrapped.grid = ref.unwrapped.grid.copy()
    for step, action in enumerate([RIGHT] * 4):
        r1, r2 = ref.step(action), fast.step(action)
        try:
            assert_same_obs(r1[0], r2[0])
        except AssertionError as e:
            raise AssertionError(f"{patch}, step {step}") from e
    assert OBJECT_TO_IDX["goal"] in r1[0]["image"][:, :, 0]  # seen through the wall


@pytest.mark.parametrize("door_state", ["open", "closed", "locked"])
def test_door_changed_by_a_script(door_state: str) -> None:
    """A door opened, closed or locked in place (not through `step`) is seen at once."""
    ref, fast = make_pair("MiniGrid-DoorKey-6x6-v0")
    for seed in range(5):
        ref.reset(seed=seed)
        fast.reset(seed=seed)
        for env in (ref, fast):
            base = env.unwrapped
            grid = base.grid
            k = next(k for k, obj in enumerate(grid.grid) if isinstance(obj, Door))
            x, y = k % grid.width, k // grid.width
            # stand just left of the door, facing it
            base.agent_pos, base.agent_dir = (x - 1, y), 0
            door = grid.get(x, y)
            door.is_open = door_state == "open"
            door.is_locked = door_state == "locked"
        for action in [FORWARD, FORWARD, LEFT, LEFT, FORWARD]:
            r1, r2 = ref.step(action), fast.step(action)
            assert_same_obs(r1[0], r2[0])
            assert r1[1:4] == r2[1:4]
            assert_same_agent_state(ref, fast)
            assert_mirror_in_sync(fast)


GRID_PATCHED_BEFORE_IMPORT = """
import gymnasium as gym
import minigrid
import numpy as np
from minigrid.core.grid import Grid
from minigrid.core.world_object import Goal

original_get = Grid.get

def get_without_goals(grid, i, j):
    cell = original_get(grid, i, j)
    return None if isinstance(cell, Goal) else cell

Grid.get = get_without_goals

import minigrid_rs  # imported after the patch

ref, fast = gym.make("MiniGrid-Empty-5x5-v0"), gym.make("MiniGrid-Empty-5x5-v0")
minigrid_rs.accelerate(fast)
ref.reset(seed=0)
fast.reset(seed=0)
for action in [1, 1, 1, 1, 2, 2, 1, 2, 2]:
    o1, o2 = ref.step(action)[0], fast.step(action)[0]
    assert np.array_equal(o1["image"], o2["image"])
    assert 8 not in o2["image"][:, :, 0]  # OBJECT_TO_IDX["goal"]
print("ok")
"""


def test_grid_patched_before_import() -> None:
    """A `Grid.get` replaced before `minigrid_rs` is imported is respected too."""
    result = subprocess.run(
        [sys.executable, "-c", GRID_PATCHED_BEFORE_IMPORT], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


class EmptyWithPosition(EmptyEnv):
    """An env with its own `gen_obs`: an extra key in the observation."""

    def gen_obs(self):
        obs = super().gen_obs()
        obs["position"] = tuple(self.agent_pos)
        return obs


def test_env_with_its_own_gen_obs_is_left_alone() -> None:
    ref, fast = EmptyWithPosition(size=6), EmptyWithPosition(size=6)
    accelerate(fast)
    assert "gen_obs" not in fast.__dict__
    assert_same_obs(ref.reset(seed=0)[0], fast.reset(seed=0)[0])
    for action in [FORWARD, RIGHT, FORWARD, FORWARD]:
        r1, r2 = ref.step(action), fast.step(action)
        assert_same_obs(r1[0], r2[0])
        assert r1[0]["position"] == r2[0]["position"]


def test_env_method_patched_after_accelerate(monkeypatch) -> None:
    """Patching `gen_obs_grid` on the class takes effect from the next reset."""
    ref, fast = make_pair("MiniGrid-Empty-5x5-v0")
    original = MiniGridEnv.gen_obs_grid

    def blind_gen_obs_grid(self, agent_view_size=None):
        grid, vis_mask = original(self, agent_view_size)
        return grid, np.zeros_like(vis_mask)  # the agent sees nothing

    monkeypatch.setattr(MiniGridEnv, "gen_obs_grid", blind_gen_obs_grid)
    assert_same_obs(ref.reset(seed=0)[0], fast.reset(seed=0)[0])
    for action in [FORWARD, RIGHT, FORWARD]:
        r1, r2 = ref.step(action), fast.step(action)
        assert_same_obs(r1[0], r2[0])
        assert not r2[0]["image"].any()


def test_accelerated_env_keeps_its_class() -> None:
    from minigrid.envs import DoorKeyEnv

    _, fast = make_pair("MiniGrid-DoorKey-8x8-v0")
    base = fast.unwrapped
    assert isinstance(base, DoorKeyEnv)
    assert type(base).__name__ == "DoorKeyEnv"
    fast_class = type(base)
    accelerate(fast)  # a second call changes nothing
    assert type(base) is fast_class
    for clone in (pickle.loads(pickle.dumps(fast)), copy.deepcopy(fast)):
        assert type(clone.unwrapped) is type(base)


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
