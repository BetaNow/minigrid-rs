# minigrid-rs

[![PyPI](https://img.shields.io/pypi/v/minigrid-rs)](https://pypi.org/project/minigrid-rs/)
[![Python](https://img.shields.io/pypi/pyversions/minigrid-rs)](https://pypi.org/project/minigrid-rs/)
[![Release](https://github.com/BetaNow/minigrid-rs/actions/workflows/release.yml/badge.svg)](https://github.com/BetaNow/minigrid-rs/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/BetaNow/minigrid-rs/blob/main/LICENSE)

**Rust-accelerated [MiniGrid](https://github.com/Farama-Foundation/Minigrid): a 17–38× faster environment step, up to 94× with many envs at once, with byte-identical results.**

MiniGrid is a widely used collection of grid-world environments for reinforcement learning research. It is written in pure Python, and an RL agent needs millions of environment steps, so the speed of a single step matters.

`minigrid-rs` is a drop-in speedup: one function call, same environments, same observations. For training, `make_vec` steps many environments in a single Rust call.

```bash
pip install minigrid-rs
```

```python
import gymnasium as gym
import minigrid
from minigrid_rs import accelerate, make_vec

# One environment: same env, same observations, computed in Rust
env = gym.make("MiniGrid-DoorKey-8x8-v0")
accelerate(env)  # that's it
obs, info = env.reset(seed=0)

# Many environments at once, like gym.vector.SyncVectorEnv
envs = make_vec("MiniGrid-DoorKey-8x8-v0", num_envs=64)
obs, infos = envs.reset(seed=0)
```

## Results

One environment, full step (random actions, best of 3 runs of 50,000 steps):

| Environment | Python (steps/s) | Rust (steps/s) | Speedup |
|---|---:|---:|---:|
| `MiniGrid-Empty-8x8-v0` | 17,677 | 650,896 | **36.8×** |
| `MiniGrid-DoorKey-8x8-v0` | 15,457 | 589,974 | **38.2×** |
| `MiniGrid-FourRooms-v0` | 12,984 | 404,626 | **31.2×** |
| `MiniGrid-MultiRoom-N6-v0` | 13,368 | 233,345 | **17.5×** |

*Apple M2, Python 3.15.2, MiniGrid 3.3.0, Gymnasium 1.4.0, Rust 1.100.1.*

A step takes about 1.6 µs in every environment, including a check that the grid's methods were not replaced (see [Limitations](#limitations)). What is left is mostly `reset()`, where each new episode generates a new map in Python: 40% of the time in `FourRooms` and 67% in `MultiRoom-N6`, against 6–8% in `Empty` and `DoorKey`.

## Many environments at once

RL training usually steps many copies of an environment together. `make_vec` returns a Gymnasium vector env that behaves like `gym.vector.SyncVectorEnv` (default `NEXT_STEP` autoreset), with the same observations, rewards and episode ends byte for byte, but steps the envs in a single Rust call:

```python
from minigrid_rs import make_vec

envs = make_vec("MiniGrid-DoorKey-8x8-v0", num_envs=64)
obs, infos = envs.reset(seed=0)
obs, rewards, terminations, truncations, infos = envs.step(envs.action_space.sample())
```

`RustVectorEnv(env_fns)` takes a list of env constructors, like `SyncVectorEnv`. Env steps per second, 64 envs, random actions:

| Environment | `SyncVectorEnv` | `SyncVectorEnv` + `accelerate()` | `make_vec` | Speedup |
|---|---:|---:|---:|---:|
| `MiniGrid-Empty-8x8-v0` | 16,637 | 381,534 | 1,558,645 | **94×** |
| `MiniGrid-DoorKey-8x8-v0` | 14,576 | 350,442 | 1,106,913 | **76×** |
| `MiniGrid-FourRooms-v0` | 12,171 | 276,849 | 631,172 | **52×** |
| `MiniGrid-MultiRoom-N6-v0` | 13,068 | 187,207 | 301,466 | **23×** |

One `step_batch` call steps every env it can and writes their observations straight into the `(n, 7, 7, 3)` batch, which removes the per-env Python call and the concatenation `SyncVectorEnv` does. The rest still goes through each env's own Python `step`, one by one: grid-changing actions, custom objects, resets, envs with extra wrappers, and envs whose class overrides `step` (BabyAI, `KeyCorridor`...). For those, `make_vec` is about as fast as `SyncVectorEnv` with `accelerate()`. Each env's Python state (`agent_pos`, `agent_dir`, `step_count`) is kept up to date.

## In a training run

[`bench/train_ppo.py`](https://github.com/BetaNow/minigrid-rs/blob/main/bench/train_ppo.py) trains PPO with the usual MiniGrid setup (a small CNN on the 7×7 view, 16 envs, 128 steps per env per update, 4 epochs, minibatches of 256) and times the whole run, network included. Same seed for the three vector envs:

| Environment, frames | Vector env | Total | Time in the env | Speedup |
|---|---|---:|---:|---:|
| `DoorKey-5x5`, 200k | `SyncVectorEnv` | 46.7 s | 13.0 s (28%) | 1.00× |
| | `SyncVectorEnv` + `accelerate()` | 34.7 s | 1.5 s (4%) | 1.35× |
| | `make_vec` | 32.5 s | 1.0 s (3%) | **1.44×** |
| `DoorKey-8x8`, 1M | `SyncVectorEnv` | 231.8 s | 67.2 s (29%) | 1.00× |
| | `SyncVectorEnv` + `accelerate()` | 165.4 s | 4.0 s (2%) | **1.40×** |
| | `make_vec` | 169.0 s | 1.8 s (1%) | 1.37× |

*Apple M2, PyTorch 2.15 on one CPU thread (the fastest setting for this network: 8 threads were 2.7× slower), Python 3.14, MiniGrid 3.3.0, minigrid-rs 0.1.5.*

The three runs of each environment end with the same network weights and the same learning curve, since the envs give the same observations and rewards. The agent solves `DoorKey-5x5` (mean return 0.93 after 50k frames); on `DoorKey-8x8` it found no reward within 1M frames with these settings, which doesn't affect the timings.

In this setup the network takes most of the time once the env is in Rust, so the whole run is about 1.4× faster. The gain is larger when learning is cheaper relative to stepping, for example with a faster learner or more envs per update.

## Why it was slow

Profiling `DoorKey-8x8` showed that **~88% of the step time** was spent in a single function, `MiniGridEnv.gen_obs_grid`, which builds the agent's 7×7 egocentric view:

- it copies a slice of the grid cell by cell, as Python objects,
- rotates it up to 4 times,
- computes which cells are hidden behind walls,
- then encodes the result into a numpy array.

Over 30,000 steps, that meant around **6 million** grid `get`/`set` calls and **~725,000** temporary `Wall` objects. The game logic (moving, opening doors) was the next largest cost, so it moved to Rust as well, once the observation was fast.

## How it works

1. **A numeric mirror of the grid.** `accelerate()` keeps an encoded copy of the grid (a `width × height × 3` `uint8` array: object type, color, state). It is built once per episode, in a single pass over the occupied cells, and kept in sync by hooking `Grid.set` on that grid instance. Door state changes, which don't go through `Grid.set`, only ever affect the cell in front of the agent, so that cell is refreshed on every step. The hooks are small module-level classes rather than closures, so accelerated environments can be pickled and deep-copied, and a copy of the grid (`Grid.copy()`) gets its own mirror.
2. **The view is computed in Rust** ([`src/lib.rs`](https://github.com/BetaNow/minigrid-rs/blob/main/src/lib.rs)) directly on that array: slice, rotation, visibility and encoding, reproducing the Python algorithm step by step. This takes **~0.3 µs**, against ~50 µs in Python.
3. **The game logic of the step runs in Rust too**, in the same call as the observation: turning, moving, reaching the goal or lava, and the actions that have no effect (picking up in front of an empty cell, and so on). Steps that change the grid (picking up or dropping an object, opening a door or a box) still run the original Python code, and so does any grid that holds an object Rust does not know, such as a custom `WorldObj` subclass.
4. **Environments that override `step` keep their logic.** BabyAI, `KeyCorridor`, `DynamicObstacles` and 10 other families override `step` and call `super().step()`. `accelerate()` gives the environment a generated subclass of its own class, with the Rust step placed just above `MiniGridEnv`, so that `super().step()` reaches it.
5. **Vector envs** run the same Rust step for all their envs in one call, and write the observations straight into the batch (see [Many environments at once](#many-environments-at-once)).
6. **Results are returned as numpy arrays** through [PyO3](https://pyo3.rs) and [rust-numpy](https://github.com/PyO3/rust-numpy).

## Correctness

Speed is worthless if the results change. [`tests/test_parity.py`](https://github.com/BetaNow/minigrid-rs/blob/main/tests/test_parity.py) runs the original and the accelerated environment side by side, with the same seed and the same actions, and compares **every observation byte for byte**, as well as rewards, episode ends and the agent's state (position, direction, step count, carried object).

- **All 172 registered environments (76 MiniGrid + 96 BabyAI), 2,000 steps each, run three times:** twice with random actions (2 seeds) and once with a policy that picks up, drops and toggles objects whenever it faces one, so that rare events like unlocking a door with the right key happen often. A separate test checks that this policy really unlocks doors.
- **Other view sizes:** the same lockstep comparison runs with 3×3, 5×5, 9×9 and 11×11 views (via `ViewSizeWrapper`), not just the default 7×7.
- **The Python fallback:** a test fills `FourRooms` with a custom wall that the agent can walk through, which Rust cannot know about, and checks that the results still match. Another checks that moving around an empty room never needs the Python step.
- **Vector envs:** [`tests/test_vector.py`](https://github.com/BetaNow/minigrid-rs/blob/main/tests/test_vector.py) runs `make_vec` against `SyncVectorEnv` in lockstep for every environment (4 envs, random and interaction policies) and compares every batch, the infos and every sub-env's state. It also covers batches of 1 and 64 envs, seed lists, `reset_mask`, a mix of plain and wrapped envs, and custom objects added through `call`. The BabyAI `Synth` levels are left out of this test: for some random states, MiniGrid's own level generation retries for minutes in `reset()`, with or without minigrid-rs.
- **Custom grid accessors:** a wrapper can change what the agent sees by replacing `Grid.get`, `slice`... (a `Grid` subclass, or a method patched on the class or on one grid). Tests hide the goal in each of these ways and check that the accelerated env and `make_vec` still match the original, which means running the original Python code for those grids.
- **Upcoming MiniGrid versions:** CI also runs the parity tests against MiniGrid's main branch. MiniGrid's pending pure Python speedup ([#594](https://github.com/Farama-Foundation/Minigrid/pull/594)) passes all of them, and MiniGrid's own environment, wrapper and grid tests pass on accelerated envs.
- **The mirror itself is checked against the real grid** every 25 steps and at every episode end, so a desync is caught even when it is outside the agent's view.
- **Grid copies, pickling and deep copies:** after a `Grid.copy()`, the copy can be modified without touching the original; after a `pickle` or `copy.deepcopy` round trip, both the copy and the original keep matching the reference implementation.
- The 6 `WFC` environments are skipped when their optional dependency (`minigrid[wfc]`) is not installed.

## Installation

```bash
pip install minigrid-rs
```

Prebuilt wheels are available for Python ≥ 3.11 on Linux (x86_64, aarch64, glibc and musl), macOS (Intel and Apple Silicon) and Windows (x64). No Rust toolchain needed. `make_vec` needs minigrid-rs 0.1.4 or later.

## API

| Name | What it does | Since |
|---|---|---|
| `accelerate(env)` | Computes the steps and observations of one MiniGrid or BabyAI env in Rust, in place. Accepts a wrapped env. | 0.1.0 (steps since 0.1.2) |
| `make_vec(env_id, num_envs, **kwargs)` | `num_envs` copies of `gym.make(env_id, **kwargs)` in a `RustVectorEnv`. | 0.1.4 |
| `RustVectorEnv(env_fns)` | Gymnasium vector env with the same interface and results as `SyncVectorEnv` (`NEXT_STEP` autoreset), stepped in one Rust call. Also has `call`, `get_attr` and `set_attr`. | 0.1.4 |
| `gen_obs_image(grid, agent_x, agent_y, agent_dir, view_size, see_through_walls, carried=None)` | Low level: the agent's view, from an encoded grid of shape `(width, height, 3)`. | 0.1.0 |
| `__version__` | The installed version. | 0.1.1 |

## Development

To build from source, you need Python ≥ 3.11 and a Rust toolchain ([rustup](https://rustup.rs)).

```bash
python -m venv .venv
.venv/bin/pip install maturin pytest minigrid
.venv/bin/maturin develop --release
```

Run the parity tests (single envs and vector envs):

```bash
.venv/bin/python -m pytest tests/ -q
```

Reproduce the benchmark, or profile either version:

```bash
.venv/bin/python bench/bench_minigrid.py
.venv/bin/python bench/bench_minigrid.py --profile --fast
.venv/bin/python bench/bench_minigrid.py --vector 64
```

Time a PPO training run (needs PyTorch) with each vector env:

```bash
.venv/bin/python bench/train_ppo.py --env MiniGrid-DoorKey-5x5-v0 --frames 200000 --vec python
.venv/bin/python bench/train_ppo.py --env MiniGrid-DoorKey-5x5-v0 --frames 200000 --vec make_vec
```

## Limitations

- `accelerate()` patches a single environment instance (its class, `gen_obs` and its grid's `set`). It assumes the environment changes its grid through `Grid.set`, which all built-in MiniGrid and BabyAI environments do. Custom code that writes to `grid.grid` directly, or changes an object's state anywhere other than the cell in front of the agent (for example opening a door from a script), would get stale observations and wrong steps.
- Grids whose accessors were replaced (a `Grid` subclass, or `get`, `slice`, `rotate_left`, `process_vis`, `encode` patched on the class or on one grid) run the original Python code, so they are not faster. In `make_vec`, such a change is only noticed at reset or through `call`/`set_attr`.
- `make_vec` only supports the `NEXT_STEP` autoreset mode. Change the envs between steps through `envs.call(...)` or `envs.set_attr(...)`, which resynchronize them; editing `envs.envs[i]` directly can leave the vector env with stale state.
- `reset()` (map generation) is still Python, and is now the bottleneck in environments with short episodes.
- `type(env.unwrapped)` is a generated subclass with the same name: `isinstance` checks still work, `type(...) is DoorKeyEnv` does not. After a move, `agent_pos` is a tuple of Python `int`s instead of numpy integers.

## Roadmap

- [x] Targeted parity tests for rare events (unlocking doors, boxes, carrying objects).
- [x] BabyAI environments, pickling and grid copies.
- [x] Move the game logic of `step` to Rust.
- [x] Faster `reset()`: build the grid mirror in one pass.
- [ ] Faster map generation in `reset()` (each environment's own Python code).
- [x] Batched / vectorized environments running many grids at once.
- [x] Publish wheels on PyPI.

## Project layout

```
src/lib.rs                     Rust: observation, step logic, batched step
python/minigrid_rs/__init__.py accelerate(): plugs the Rust code into an env
python/minigrid_rs/vector.py   make_vec(): many envs stepped in one Rust call
tests/test_parity.py           byte-for-byte parity against the original
tests/test_vector.py           parity of make_vec against SyncVectorEnv
bench/bench_minigrid.py        benchmark and profiler
bench/train_ppo.py             PPO training run, timed
CHANGELOG.md                   what changed in each version
```

## Changelog

What changed in each version is in [`CHANGELOG.md`](https://github.com/BetaNow/minigrid-rs/blob/main/CHANGELOG.md) and on the [Releases](https://github.com/BetaNow/minigrid-rs/releases) page.

## License

[MIT](https://github.com/BetaNow/minigrid-rs/blob/main/LICENSE)
