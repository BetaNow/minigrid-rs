"""Parity of `RustVectorEnv` with Gymnasium's `SyncVectorEnv`.

Both run the same envs with the same seeds and the same batches of
actions; every batch of observations, rewards and episode ends must be
identical, and so must the Python state of every sub-env.
"""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.error import ResetNeeded
from minigrid.core.world_object import Door
from minigrid.wrappers import (
    DictObservationSpaceWrapper,
    DirectionObsWrapper,
    FlatObsWrapper,
    FullyObsWrapper,
    ImgObsWrapper,
    OneHotPartialObsWrapper,
    RGBImgPartialObsWrapper,
    SymbolicObsWrapper,
    ViewSizeWrapper,
)
from test_parity import ENV_IDS, HiddenGoalGrid, Portal, assert_same_agent_state, interaction_policy

import minigrid_rs
from minigrid_rs import RustVectorEnv, make_vec

NUM_ENVS = 4


def make_pair(env_id: str, num_envs: int = NUM_ENVS):
    try:
        ref = gym.vector.SyncVectorEnv([lambda: gym.make(env_id)] * num_envs)
    except gym.error.DependencyNotInstalled as e:
        pytest.skip(f"optional dependency missing: {e}")
    return ref, make_vec(env_id, num_envs)


def assert_same_obs(obs1, obs2) -> None:
    assert obs1.keys() == obs2.keys()
    for key in ("image", "direction"):
        assert obs1[key].dtype == obs2[key].dtype
        np.testing.assert_array_equal(obs1[key], obs2[key])
    assert obs1["mission"] == obs2["mission"]


def assert_same_infos(info1, info2) -> None:
    assert info1.keys() == info2.keys()
    for key, value in info1.items():
        if key == "t":
            continue  # wall-clock time of the episode (RecordEpisodeStatistics)
        if isinstance(value, dict):
            assert_same_infos(value, info2[key])
        else:
            np.testing.assert_array_equal(value, info2[key])


def assert_same_reset(r1, r2) -> None:
    assert_same_obs(r1[0], r2[0])
    assert_same_infos(r1[1], r2[1])


def assert_same_batch(r1, r2) -> None:
    assert_same_obs(r1[0], r2[0])
    for a, b in zip(r1[1:-1], r2[1:-1]):  # rewards, terminations, truncations
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


def run_in_lockstep(ref, fast, steps: int, policy, rng, label: str) -> None:
    for step in range(steps):
        actions = policy(ref, rng)
        r1, r2 = ref.step(actions), fast.step(actions)
        try:
            assert_same_batch(r1, r2)
            assert_same_infos(r1[-1], r2[-1])
            for env1, env2 in zip(ref.envs, fast.envs):
                assert_same_agent_state(env1, env2)
        except AssertionError as e:
            raise AssertionError(f"{label}, step {step}, actions {actions}") from e


def random_batch(vec, rng) -> np.ndarray:
    return rng.integers(0, vec.single_action_space.n, size=vec.num_envs)


def interaction_batch(vec, rng) -> np.ndarray:
    return np.array([interaction_policy(env, rng) for env in vec.envs])


# With some random states, MiniGrid's own level generation for the BabyAI
# Synth levels retries `place_obj` for minutes in `reset()`, with or without
# minigrid-rs. The single-env tests (other seeds) still cover these envs.
VECTOR_ENV_IDS = [env_id for env_id in ENV_IDS if not env_id.startswith("BabyAI-Synth")]


@pytest.mark.parametrize("env_id", VECTOR_ENV_IDS)
def test_vector_parity(env_id: str) -> None:
    ref, fast = make_pair(env_id)
    assert_same_reset(ref.reset(seed=0), fast.reset(seed=0))
    rng = np.random.default_rng(0)
    run_in_lockstep(ref, fast, 300, random_batch, rng, env_id)
    run_in_lockstep(ref, fast, 300, interaction_batch, rng, f"{env_id} (interact)")


def test_plain_envs_are_stepped_in_rust() -> None:
    _, fast = make_pair("MiniGrid-DoorKey-8x8-v0")
    fast.reset(seed=0)
    assert fast._batched.all()


def test_envs_overriding_step_go_through_python() -> None:
    _, fast = make_pair("BabyAI-GoToRedBall-v0")
    fast.reset(seed=0)
    assert not fast._batched.any()


@pytest.mark.parametrize("num_envs", [1, 64])
def test_batch_sizes(num_envs: int) -> None:
    ref, fast = make_pair("MiniGrid-FourRooms-v0", num_envs)
    ref.reset(seed=3)
    fast.reset(seed=3)
    run_in_lockstep(ref, fast, 500, random_batch, np.random.default_rng(3), f"{num_envs} envs")


def test_seed_list_and_reset_mask() -> None:
    ref, fast = make_pair("MiniGrid-MultiRoom-N6-v0")
    seeds = [10, 20, 30, 40]
    assert_same_reset(ref.reset(seed=seeds), fast.reset(seed=seeds))
    rng = np.random.default_rng(0)
    run_in_lockstep(ref, fast, 50, random_batch, rng, "seed list")
    mask = np.array([True, False, True, False])
    r1 = ref.reset(seed=seeds, options={"reset_mask": mask.copy()})
    r2 = fast.reset(seed=seeds, options={"reset_mask": mask.copy()})
    assert_same_reset(r1, r2)
    run_in_lockstep(ref, fast, 200, random_batch, rng, "after reset_mask")


def test_mixed_vector_of_plain_and_wrapped_envs() -> None:
    """An env with an extra wrapper is stepped in Python, next to batched ones."""
    env_id = "MiniGrid-LavaGapS7-v0"
    fns = [
        lambda: gym.make(env_id),
        lambda: gym.wrappers.RecordEpisodeStatistics(gym.make(env_id)),
        lambda: gym.make(env_id),
    ]
    ref = gym.vector.SyncVectorEnv(fns)
    fast = RustVectorEnv(fns)
    ref.reset(seed=0)
    fast.reset(seed=0)
    assert fast._batched.tolist() == [True, False, True]
    run_in_lockstep(ref, fast, 1_000, random_batch, np.random.default_rng(0), "mixed")


def test_custom_objects_added_through_call() -> None:
    """Changing the grids with `call` moves the envs back to the Python step."""
    ref, fast = make_pair("MiniGrid-FourRooms-v0")
    ref.reset(seed=0)
    fast.reset(seed=0)

    def add_portals(env) -> None:
        grid = env.unwrapped.grid
        for j in range(1, grid.height - 1):
            for i in range(1, grid.width - 1):
                if grid.get(i, j) is not None and grid.get(i, j).type == "wall":
                    grid.set(i, j, Portal())

    for vec in (ref, fast):
        for env in vec.envs:
            add_portals(env)
    fast.call("gen_obs")  # lets the vector env see the change
    assert not fast._batched.any()
    run_in_lockstep(ref, fast, 50, random_batch, np.random.default_rng(0), "portals")


def test_custom_grid_set_through_set_attr() -> None:
    """A grid with its own `get`, set with `set_attr`, moves the envs back to Python."""
    ref, fast = make_pair("MiniGrid-Empty-5x5-v0")
    ref.reset(seed=0)
    fast.reset(seed=0)
    for vec in (ref, fast):
        grids = []
        for env in vec.envs:
            base = env.unwrapped
            grid = HiddenGoalGrid(base.width, base.height)
            grid.grid = base.grid.grid
            grids.append(grid)
        vec.set_attr("grid", grids)
    assert not fast._batched.any()
    run_in_lockstep(ref, fast, 50, random_batch, np.random.default_rng(0), "hidden goals")


def assert_same_tree(a, b) -> None:
    """Observations of any layout: same keys, same values, same dtypes."""
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_same_tree(a[key], b[key])
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b


OBSERVATION_WRAPPERS = {
    "DirectionObsWrapper": DirectionObsWrapper,
    "SymbolicObsWrapper": SymbolicObsWrapper,
    "DictObservationSpaceWrapper": DictObservationSpaceWrapper,
    "ImgObsWrapper": ImgObsWrapper,
    "FlatObsWrapper": FlatObsWrapper,
    "OneHotPartialObsWrapper": OneHotPartialObsWrapper,
    # same layout as MiniGrid's own observations, other values
    "FullyObsWrapper": FullyObsWrapper,
    "ViewSizeWrapper": lambda env: ViewSizeWrapper(env, agent_view_size=5),
    "RGBImgPartialObsWrapper": RGBImgPartialObsWrapper,
}


@pytest.mark.parametrize("wrapper", OBSERVATION_WRAPPERS)
def test_observation_wrappers(wrapper: str) -> None:
    """Whatever a wrapper makes of the observation, the batch matches `SyncVectorEnv`."""
    wrap = OBSERVATION_WRAPPERS[wrapper]
    fns = [lambda: wrap(gym.make("MiniGrid-DoorKey-6x6-v0"))] * 3
    # Two wrappers were broken before MiniGrid 3.2, with or without minigrid-rs,
    # which leaves no reference to compare with.
    space = fns[0]().observation_space
    if wrapper == "DirectionObsWrapper" and "goal_direction" not in space.spaces:
        pytest.skip("this MiniGrid drops the seed given to DirectionObsWrapper.reset")
    if wrapper == "SymbolicObsWrapper" and space["image"].dtype == np.uint8:
        pytest.skip("this MiniGrid declares uint8 symbolic images but returns int64: SyncVectorEnv raises")
    ref, fast = gym.vector.SyncVectorEnv(fns), RustVectorEnv(fns)
    assert fast.single_observation_space == ref.single_observation_space
    assert fast.observation_space == ref.observation_space
    r1, r2 = ref.reset(seed=0), fast.reset(seed=0)
    assert_same_tree(r1[0], r2[0])
    rng = np.random.default_rng(0)
    for step in range(200):
        actions = interaction_batch(ref, rng)
        r1, r2 = ref.step(actions), fast.step(actions)
        try:
            assert_same_tree(r1[0], r2[0])
            for a, b in zip(r1[1:-1], r2[1:-1]):
                np.testing.assert_array_equal(a, b)
            assert_same_infos(r1[-1], r2[-1])
        except AssertionError as e:
            raise AssertionError(f"{wrapper}, step {step}") from e


def test_doors_opened_by_a_script() -> None:
    """Doors opened in place between two steps are seen by the batched step."""
    ref, fast = make_pair("MiniGrid-DoorKey-6x6-v0")
    ref.reset(seed=0)
    fast.reset(seed=0)
    for vec in (ref, fast):
        doors = []
        for env in vec.envs:
            grid = env.unwrapped.grid
            k = next(k for k, obj in enumerate(grid.grid) if isinstance(obj, Door))
            doors.append((k % grid.width, k // grid.width))
        # stand just left of each door, facing it, then open the doors in place
        vec.set_attr("agent_pos", [(x - 1, y) for x, y in doors])
        vec.set_attr("agent_dir", [0] * NUM_ENVS)
        for env, (x, y) in zip(vec.envs, doors):
            env.unwrapped.grid.get(x, y).is_open = True
    assert fast._batched.all()
    forward = np.full(NUM_ENVS, 2)
    r1, r2 = ref.step(forward), fast.step(forward)
    assert_same_batch(r1, r2)
    for env1, env2 in zip(ref.envs, fast.envs):
        assert_same_agent_state(env1, env2)
        assert env2.unwrapped.grid.get(*env2.unwrapped.agent_pos).type == "door"


def test_step_before_reset_raises() -> None:
    fast = make_vec("MiniGrid-Empty-5x5-v0", 2)
    with pytest.raises(ResetNeeded):
        fast.step(np.zeros(2, dtype=np.int64))


def test_spaces_match_sync_vector_env() -> None:
    ref, fast = make_pair("MiniGrid-DoorKey-5x5-v0")
    assert fast.observation_space == ref.observation_space
    assert fast.action_space == ref.action_space
    assert fast.single_observation_space == ref.single_observation_space
    assert fast.metadata["autoreset_mode"] == ref.metadata["autoreset_mode"]
    assert minigrid_rs.make_vec is make_vec
