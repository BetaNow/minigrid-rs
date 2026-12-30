# minigrid-rs

[![PyPI](https://img.shields.io/pypi/v/minigrid-rs)](https://pypi.org/project/minigrid-rs/)
[![Python](https://img.shields.io/pypi/pyversions/minigrid-rs)](https://pypi.org/project/minigrid-rs/)
[![Release](https://github.com/BetaNow/minigrid-rs/actions/workflows/release.yml/badge.svg)](https://github.com/BetaNow/minigrid-rs/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/BetaNow/minigrid-rs/blob/main/LICENSE)

**Rust-accelerated [MiniGrid](https://github.com/Farama-Foundation/Minigrid): a 4–14× faster environment step than MiniGrid 3.4, up to 40× with many envs at once, with byte-identical results.**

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

One environment, full step (random actions, best of 6 runs of 200,000 steps):

| Environment | Python (steps/s) | Rust (steps/s) | Speedup |
|---|---:|---:|---:|
| `MiniGrid-Empty-8x8-v0` | 47,994 | 667,560 | **13.9×** |
| `MiniGrid-DoorKey-8x8-v0` | 52,189 | 540,559 | **10.4×** |
| `MiniGrid-FourRooms-v0` | 54,112 | 481,784 | **8.9×** |
| `MiniGrid-MultiRoom-N6-v0` | 53,012 | 227,853 | **4.3×** |

*Apple M2, Python 3.15.2, MiniGrid 3.4.0, Gymnasium 1.4.0, minigrid-rs 0.2.1 from PyPI.*

MiniGrid 3.4.0 brought its own pure Python speedup ([#594](https://github.com/Farama-Foundation/Minigrid/pull/594)): on these benchmarks it is 2.7–4.2× faster than 3.3.0. If you are still on MiniGrid 3.3, minigrid-rs gives 17–38× for one environment and 22–97× with 64.

A step takes about 1.5–2 µs outside of `reset()`, including the checks that keep the results identical: the grid's methods were not replaced, and the state of every door is read (see [Limitations](#limitations)). The rest goes to `reset()`, where each new episode generates a new map in Python: 26% of the time in `FourRooms` and 56% in `MultiRoom-N6`, against 3–4% in `Empty` and `DoorKey`.

## Many environments at once

RL training usually steps many copies of an environment together. `make_vec` returns a Gymnasium vector env that behaves like `gym.vector.SyncVectorEnv` (default `NEXT_STEP` autoreset), with the same observations, rewards and episode ends byte for byte, but steps the envs in a single Rust call:

```python
from minigrid_rs import make_vec

envs = make_vec("MiniGrid-DoorKey-8x8-v0", num_envs=64)
obs, infos = envs.reset(seed=0)
obs, rewards, terminations, truncations, infos = envs.step(envs.action_space.sample())
```

`RustVectorEnv(env_fns)` takes a list of env constructors, like `SyncVectorEnv`. Env steps per second, 64 envs, random actions, best of 6 runs of 200,000 steps:

| Environment | `SyncVectorEnv` | `SyncVectorEnv` + `accelerate()` | `make_vec` | Speedup |
|---|---:|---:|---:|---:|
| `MiniGrid-Empty-8x8-v0` | 40,705 | 380,716 | 1,646,572 | **40×** |
| `MiniGrid-DoorKey-8x8-v0` | 42,838 | 330,174 | 1,083,781 | **25×** |
| `MiniGrid-FourRooms-v0` | 44,063 | 302,963 | 811,684 | **18×** |
| `MiniGrid-MultiRoom-N6-v0` | 43,865 | 180,093 | 304,861 | **7×** |

One `step_batch` call steps every env it can and writes their observations straight into the `(n, 7, 7, 3)` batch, which removes the per-env Python call and the concatenation `SyncVectorEnv` does. The rest still goes through each env's own Python `step`, one by one: grid-changing actions, custom objects, resets, envs with extra wrappers, and envs whose class overrides `step` (BabyAI, `KeyCorridor`...). For those, `make_vec` is about as fast as `SyncVectorEnv` with `accelerate()`. Each env's Python state (`agent_pos`, `agent_dir`, `step_count`) is kept up to date.

Wrappers that change the layout of the observation (`ImgObsWrapper`, `FlatObsWrapper`, `DirectionObsWrapper`, `SymbolicObsWrapper`, `DictObservationSpaceWrapper`...) leave nothing to batch in Rust. `RustVectorEnv` then hands the work to a `SyncVectorEnv` over the same envs, each still accelerated with `accelerate()`.

## In a training run

[`bench/train_ppo.py`](https://github.com/BetaNow/minigrid-rs/blob/main/bench/train_ppo.py) trains PPO with the usual MiniGrid setup (a small CNN on the 7×7 view, 16 envs, 128 steps per env per update, 4 epochs, minibatches of 256) and times the whole run, network included. Same seed for the three vector envs:

| Environment, frames | Vector env | Total | Time in the env | Speedup |
|---|---|---:|---:|---:|
| `DoorKey-5x5`, 200k | `SyncVectorEnv` | 36.4 s | 5.4 s (15%) | 1.00× |
| | `SyncVectorEnv` + `accelerate()` | 32.2 s | 1.3 s (4%) | 1.13× |
| | `make_vec` | 31.9 s | 0.9 s (3%) | **1.14×** |
| `DoorKey-8x8`, 1M | `SyncVectorEnv` | 187.3 s | 25.5 s (14%) | 1.00× |
| | `SyncVectorEnv` + `accelerate()` | 169.2 s | 4.2 s (2%) | 1.11× |
| | `make_vec` | 170.9 s | 1.8 s (1%) | 1.10× |

*Apple M2, PyTorch 2.15 on one CPU thread (the fastest setting for this network: 8 threads were 2.7× slower), Python 3.14, MiniGrid 3.4.0, minigrid-rs 0.2.1. One run each. Another application was using about one core during the `DoorKey-8x8` runs: their learning time, which is the same work in all three, varied from 162 to 169 s, so the 1.11× and 1.10× can't be told apart.*

The three runs of each environment end with the same network weights and the same learning curve, since the envs give the same observations and rewards. The agent solves `DoorKey-5x5` (mean return 0.93 after 50k frames); on `DoorKey-8x8` it found no reward within 1M frames with these settings, which doesn't affect the timings.

In this setup the network takes most of the time, so the whole run is only about 1.1× faster than with MiniGrid 3.4.0, and an env that took no time at all would give less than 1.2×. Against MiniGrid 3.3.0, where the env took 28% of the run, the same training was about 1.4× faster. The gain is larger when learning is cheaper relative to stepping, for example with a faster learner or more envs per update.

## Why it was slow

With MiniGrid 3.3, profiling `DoorKey-8x8` showed that **~88% of the step time** was spent in a single function, `MiniGridEnv.gen_obs_grid`, which builds the agent's 7×7 egocentric view:

- it copies a slice of the grid cell by cell, as Python objects,
- rotates it up to 4 times,
- computes which cells are hidden behind walls,
- then encodes the result into a numpy array.

Over 30,000 steps, that meant around **6 million** grid `get`/`set` calls and **~725,000** temporary `Wall` objects. The game logic (moving, opening doors) was the next largest cost, so it moved to Rust as well, once the observation was fast.

MiniGrid 3.4.0 ([#594](https://github.com/Farama-Foundation/Minigrid/pull/594)) removed the cell-by-cell copies and rotations from the Python version, which divides the number of function calls by more than 3. The view is still where most of the step goes: 72% of it, in the same profile.

## How it works

1. **A numeric mirror of the grid.** `accelerate()` keeps an encoded copy of the grid (a `width × height × 3` `uint8` array: object type, color, state). It is built in Rust once per episode, in a single pass over the grid, and kept in sync by hooking `Grid.set` on that grid instance. Doors are the only built-in objects whose encoding changes without `Grid.set` (opening, closing, locking), so their state is read before every step. The hooks are small module-level classes rather than closures, so accelerated environments can be pickled and deep-copied, and a copy of the grid (`Grid.copy()`) gets its own mirror.
2. **The view is computed in Rust** ([`src/lib.rs`](https://github.com/BetaNow/minigrid-rs/blob/main/src/lib.rs)) directly on that array: slice, rotation, visibility and encoding, reproducing the Python algorithm step by step. This takes **~0.3 µs**, against ~50 µs in MiniGrid 3.3.0 and ~18 µs in 3.4.0.
3. **The game logic of the step runs in Rust too**, in the same call as the observation: turning, moving, reaching the goal or lava, and the actions that have no effect (picking up in front of an empty cell, and so on). Steps that change the grid (picking up or dropping an object, opening a door or a box) still run the original Python code. So does everything, observation included, when Rust might not reproduce MiniGrid's behavior: a grid that holds an object Rust does not know (a custom `WorldObj` subclass, or a built-in object with a method replaced on the instance), or a method Rust reproduces that was replaced on `Grid`, on a built-in object class or on the environment (see [Limitations](#limitations)).
4. **Environments that override `step` keep their logic.** BabyAI, `KeyCorridor`, `DynamicObstacles` and 10 other families override `step` and call `super().step()`. `accelerate()` gives the environment a generated subclass of its own class, with the Rust step placed just above `MiniGridEnv`, so that `super().step()` reaches it.
5. **Vector envs** run the same Rust step for all their envs in one call, and write the observations straight into the batch (see [Many environments at once](#many-environments-at-once)).
6. **Results are returned as numpy arrays** through [PyO3](https://pyo3.rs) and [rust-numpy](https://github.com/PyO3/rust-numpy).

## Correctness

Speed is worthless if the results change. [`tests/test_parity.py`](https://github.com/BetaNow/minigrid-rs/blob/main/tests/test_parity.py) runs the original and the accelerated environment side by side, with the same seed and the same actions, and compares **every observation byte for byte**, as well as rewards, episode ends and the agent's state (position, direction, step count, carried object).

- **All 182 registered environments of MiniGrid 3.4.0 (83 MiniGrid + 99 BabyAI), 2,000 steps each, run three times:** twice with random actions (2 seeds) and once with a policy that picks up, drops and toggles objects whenever it faces one, so that rare events like unlocking a door with the right key happen often. A separate test checks that this policy really unlocks doors.
- **Other view sizes:** the same lockstep comparison runs with 3×3, 5×5, 9×9 and 11×11 views (via `ViewSizeWrapper`), not just the default 7×7.
- **The Python fallback:** a test fills `FourRooms` with a custom wall that the agent can walk through, which Rust cannot know about, and checks that the results still match. Another checks that moving around an empty room never needs the Python step.
- **Vector envs:** [`tests/test_vector.py`](https://github.com/BetaNow/minigrid-rs/blob/main/tests/test_vector.py) runs `make_vec` against `SyncVectorEnv` in lockstep for every environment (4 envs, random and interaction policies) and compares every batch, the infos and every sub-env's state. It also covers batches of 1 and 64 envs, seed lists, `reset_mask`, a mix of plain and wrapped envs, and custom objects added through `call`. The BabyAI `Synth` levels are left out of this test: for some random states, MiniGrid's own level generation retries for minutes in `reset()`, with or without minigrid-rs.
- **Custom grid accessors:** a wrapper can change what the agent sees by replacing `Grid.get`, `slice`... (a `Grid` subclass, or a method patched on the class or on one grid). Tests hide the goal in each of these ways and check that the accelerated env and `make_vec` still match the original, which means running the original Python code for those grids. One test patches `Grid.get` before `minigrid_rs` is even imported.
- **Custom objects and methods:** walls made transparent (a subclass, a method replaced on one wall or on the `Wall` class) must show the goal behind them; an env class with its own `gen_obs`, or `gen_obs_grid` patched on `MiniGridEnv`, must keep its observations.
- **Doors changed by a script:** a door opened, closed or locked directly between two steps must be seen by the next step, in `accelerate()` and in `make_vec`.
- **Observation wrappers in `make_vec`:** `DirectionObsWrapper`, `SymbolicObsWrapper`, `DictObservationSpaceWrapper`, `ImgObsWrapper`, `FlatObsWrapper`, `OneHotPartialObsWrapper`, `FullyObsWrapper`, `ViewSizeWrapper` and `RGBImgPartialObsWrapper` must give the same batches, spaces and infos as `SyncVectorEnv`.
- **MiniGrid's own tests:** the environment, wrapper and world object tests of MiniGrid 3.4.0 (3,547 tests) also pass on accelerated envs.
- **Every supported version:** CI runs the tests on Python 3.11 to 3.15 with the latest MiniGrid, on MiniGrid 3.0.0 and on MiniGrid's main branch. A weekly run catches changes in MiniGrid, Gymnasium or numpy. Two wrappers are skipped before MiniGrid 3.2, where they were broken with or without minigrid-rs (`DirectionObsWrapper` ignored the seed, `SymbolicObsWrapper` made `SyncVectorEnv` raise).
- **The mirror itself is checked against the real grid** every 25 steps and at every episode end, so a desync is caught even when it is outside the agent's view.
- **Grid copies, pickling and deep copies:** after a `Grid.copy()`, the copy can be modified without touching the original; after a `pickle` or `copy.deepcopy` round trip, both the copy and the original keep matching the reference implementation.
- The 6 `WFC` environments are skipped when their optional dependency (`minigrid[wfc]`) is not installed.

## Installation

```bash
pip install minigrid-rs
```

Prebuilt wheels are available for Python ≥ 3.11 on Linux (x86_64, aarch64, glibc and musl), macOS (Intel and Apple Silicon) and Windows (x64). No Rust toolchain needed. Works with MiniGrid 3.0 and later: the parity tests pass on 3.0, 3.1, 3.2, 3.3 and 3.4. `make_vec` needs minigrid-rs 0.1.4 or later.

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
.venv/bin/python bench/bench_minigrid.py --steps 200000
.venv/bin/python bench/bench_minigrid.py --steps 200000 --vector 64
.venv/bin/python bench/bench_minigrid.py --profile --fast
```

Time a PPO training run (needs PyTorch) with each vector env:

```bash
.venv/bin/python bench/train_ppo.py --env MiniGrid-DoorKey-5x5-v0 --frames 200000 --vec python
.venv/bin/python bench/train_ppo.py --env MiniGrid-DoorKey-5x5-v0 --frames 200000 --vec make_vec
```

## Limitations

- `accelerate()` patches a single environment instance (its class, `gen_obs` and its grid's `set`). It assumes the environment puts objects in its grid through `Grid.set`, which all built-in MiniGrid and BabyAI environments do. Doors may change state in place; custom code that writes to `grid.grid` directly, or changes another attribute of an object in the grid (its `color`, for example), would get stale observations and wrong steps.
- Whatever Rust might not reproduce runs the original Python code, so it is not faster: grids whose accessors were replaced (a `Grid` subclass, or `get`, `slice`, `rotate_left`, `process_vis`, `encode` patched on the class or on one grid), custom objects, built-in objects with a method replaced on the instance or on the class (`see_behind`, `can_overlap`, `can_pickup`, `can_contain`, `toggle`, `encode`), and envs with their own `gen_obs`, `gen_obs_grid`, `get_view_exts`, `front_pos`, `dir_vec` or `actions` (or with `MiniGridEnv.step` patched). Patches on `Grid` and on one grid are noticed at every step; patches on object or env classes from the next reset. In `make_vec`, a change to an env is noticed at reset or through `call`/`set_attr`.
- An env class that defines its own `gen_obs` is left as it is by `accelerate()`.
- `make_vec` only supports the `NEXT_STEP` autoreset mode. Change the envs between steps through `envs.call(...)` or `envs.set_attr(...)`, which resynchronize them; editing `envs.envs[i]` directly can leave the vector env with stale state.
- `reset()` (map generation) is still Python, and is now the bottleneck in environments with short episodes.
- `type(env.unwrapped)` is a generated subclass with the same name: `isinstance` checks still work, `type(...) is DoorKeyEnv` does not. After a move, `agent_pos` is a tuple of Python `int`s instead of numpy integers.

## Roadmap

- [x] Targeted parity tests for rare events (unlocking doors, boxes, carrying objects).
- [x] BabyAI environments, pickling and grid copies.
- [x] Move the game logic of `step` to Rust.
- [x] Faster `reset()`: build the grid mirror in one pass, in Rust.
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
