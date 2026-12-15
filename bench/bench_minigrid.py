"""Measure MiniGrid speed (steps per second), original vs Rust.

Usage:
    .venv/bin/python bench/bench_minigrid.py                   # compare several environments
    .venv/bin/python bench/bench_minigrid.py --profile         # profile the original version
    .venv/bin/python bench/bench_minigrid.py --profile --fast  # profile the Rust version
    .venv/bin/python bench/bench_minigrid.py --vector 64       # vector envs of 64 envs
"""

import argparse
import cProfile
import pstats
import time

import gymnasium as gym
import minigrid  # noqa: F401  (registers the environments)
import numpy as np

ENVS = [
    "MiniGrid-Empty-8x8-v0",
    "MiniGrid-DoorKey-8x8-v0",
    "MiniGrid-FourRooms-v0",
    "MiniGrid-MultiRoom-N6-v0",
]


def run(env_id: str, n_steps: int, seed: int = 0, fast: bool = False) -> tuple[float, int]:
    """Play n_steps random actions; return (seconds, number of episodes)."""
    env = gym.make(env_id)
    if fast:
        from minigrid_rs import accelerate

        accelerate(env)
    rng = np.random.default_rng(seed)
    actions = rng.integers(0, env.action_space.n, size=n_steps)
    env.reset(seed=seed)
    episodes = 0
    start = time.perf_counter()
    for a in actions:
        _, _, terminated, truncated, _ = env.step(int(a))
        if terminated or truncated:
            env.reset()
            episodes += 1
    elapsed = time.perf_counter() - start
    env.close()
    return elapsed, episodes


def run_vector(make_vec_env, num_envs: int, n_steps: int, seed: int = 0) -> float:
    """Step a vector env with random actions; return env steps per second (best of 3)."""
    vec = make_vec_env()
    rng = np.random.default_rng(seed)
    actions = rng.integers(0, vec.single_action_space.n, size=(n_steps // num_envs, num_envs))
    vec.reset(seed=seed)
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        for batch in actions:
            vec.step(batch)
        best = min(best, time.perf_counter() - start)
    vec.close()
    return actions.size / best


def compare_vector(num_envs: int, n_steps: int) -> None:
    from minigrid_rs import accelerate, make_vec

    def sync(env_id: str, fast: bool):
        def make():
            env = gym.make(env_id)
            if fast:
                accelerate(env)
            return env

        return lambda: gym.vector.SyncVectorEnv([make] * num_envs)

    print(f"{num_envs} envs, env steps per second")
    print(f"{'Environment':<28}{'Sync, Python':>14}{'Sync, accel.':>14}{'RustVectorEnv':>15}{'speedup':>9}")
    for env_id in ENVS:
        python = run_vector(sync(env_id, False), num_envs, n_steps)
        accelerated = run_vector(sync(env_id, True), num_envs, n_steps)
        rust = run_vector(lambda: make_vec(env_id, num_envs), num_envs, n_steps)
        print(f"{env_id:<28}{python:>14,.0f}{accelerated:>14,.0f}{rust:>15,.0f}{rust / python:>8.0f}×")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--env", default="MiniGrid-DoorKey-8x8-v0")
    parser.add_argument("--fast", action="store_true", help="profile the Rust version")
    parser.add_argument("--vector", type=int, metavar="N", help="compare vector envs of N envs")
    args = parser.parse_args()

    if args.vector:
        compare_vector(args.vector, args.steps)
        return

    if args.profile:
        profiler = cProfile.Profile()
        profiler.enable()
        run(args.env, args.steps, fast=args.fast)
        profiler.disable()
        stats = pstats.Stats(profiler).sort_stats("tottime")
        stats.print_stats(15)
        return

    print(f"{'Environment':<28}{'Python steps/s':>16}{'Rust steps/s':>14}{'speedup':>9}")
    for env_id in ENVS:
        sps = {}
        for fast in (False, True):
            run(env_id, 1_000, fast=fast)  # warm-up
            # best of 3 runs, to reduce noise
            best = min(run(env_id, args.steps, fast=fast)[0] for _ in range(3))
            sps[fast] = args.steps / best
        speedup = sps[True] / sps[False]
        print(f"{env_id:<28}{sps[False]:>16,.0f}{sps[True]:>14,.0f}{speedup:>8.1f}×")


if __name__ == "__main__":
    main()
