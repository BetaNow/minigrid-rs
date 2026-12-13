"""Parity: the Rust version must produce exactly the same observations.

For every MiniGrid environment, the original and the accelerated versions
run side by side with the same seed and the same actions, and every
observation is compared byte for byte.
"""

import gymnasium as gym
import minigrid  # noqa: F401  (registers the environments)
import numpy as np
import pytest

from minigrid_rs import accelerate

ENV_IDS = sorted(
    env_id
    for env_id in gym.registry
    if env_id.startswith("MiniGrid-") and "Wrapper" not in env_id
)
STEPS = 2_000
SEEDS = [0, 1]


def _same(obs_ref, obs_fast) -> None:
    assert obs_fast["image"].dtype == obs_ref["image"].dtype
    assert obs_fast["image"].shape == obs_ref["image"].shape
    np.testing.assert_array_equal(obs_fast["image"], obs_ref["image"])
    assert obs_fast["direction"] == obs_ref["direction"]
    assert obs_fast["mission"] == obs_ref["mission"]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("env_id", ENV_IDS)
def test_parity(env_id: str, seed: int) -> None:
    try:
        ref = gym.make(env_id)
    except gym.error.DependencyNotInstalled as e:
        pytest.skip(f"optional dependency missing: {e}")
    fast = gym.make(env_id)
    accelerate(fast)

    obs_ref, _ = ref.reset(seed=seed)
    obs_fast, _ = fast.reset(seed=seed)
    _same(obs_ref, obs_fast)

    rng = np.random.default_rng(seed)
    for step in range(STEPS):
        action = int(rng.integers(0, ref.action_space.n))
        r1 = ref.step(action)
        r2 = fast.step(action)
        try:
            _same(r1[0], r2[0])
        except AssertionError as e:
            raise AssertionError(f"{env_id}, step {step}, action {action}") from e
        assert r1[1:4] == r2[1:4]  # reward, terminated, truncated
        if r1[2] or r1[3]:
            _same(ref.reset()[0], fast.reset()[0])
