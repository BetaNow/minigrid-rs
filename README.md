# minigrid-rs

[![PyPI](https://img.shields.io/pypi/v/minigrid-rs)](https://pypi.org/project/minigrid-rs/)
[![Release](https://github.com/BetaNow/minigrid-rs/actions/workflows/release.yml/badge.svg)](https://github.com/BetaNow/minigrid-rs/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/BetaNow/minigrid-rs/blob/main/LICENSE)

**Rust-accelerated observations for [MiniGrid](https://github.com/Farama-Foundation/Minigrid): a 9–16× faster environment step, with byte-identical results.**

MiniGrid is a widely used collection of grid-world environments for reinforcement learning research. It is written in pure Python, and an RL agent needs millions of environment steps, so the speed of a single step matters.

`minigrid-rs` is a drop-in speedup: one function call, same environments, same observations.

```bash
pip install minigrid-rs
```

```python
import gymnasium as gym
import minigrid
from minigrid_rs import accelerate

env = gym.make("MiniGrid-DoorKey-8x8-v0")
accelerate(env)  # that's it
obs, info = env.reset(seed=0)
```

## Results

Full environment step (random actions, best of 3 runs of 50,000 steps):

| Environment | Python (steps/s) | Rust (steps/s) | Speedup |
|---|---:|---:|---:|
| `MiniGrid-Empty-8x8-v0` | 17,269 | 262,168 | **15.2×** |
| `MiniGrid-DoorKey-8x8-v0` | 15,319 | 244,599 | **16.0×** |
| `MiniGrid-FourRooms-v0` | 12,468 | 175,945 | **14.1×** |
| `MiniGrid-MultiRoom-N6-v0` | 13,215 | 119,830 | **9.1×** |

*Apple M2, Python 3.15.2, MiniGrid 3.3.0, Gymnasium 1.4.0, Rust 1.100.1.*

## Why it was slow

Profiling `DoorKey-8x8` showed that **~88% of the step time** was spent in a single function, `MiniGridEnv.gen_obs_grid`, which builds the agent's 7×7 egocentric view:

- it copies a slice of the grid cell by cell, as Python objects,
- rotates it up to 4 times,
- computes which cells are hidden behind walls,
- then encodes the result into a numpy array.

Over 30,000 steps, that meant around **6 million** grid `get`/`set` calls and **~725,000** temporary `Wall` objects. The game logic itself (moving, opening doors) costs almost nothing.

## How it works

1. **A numeric mirror of the grid.** `accelerate()` keeps an encoded copy of the grid (a `width × height × 3` `uint8` array: object type, color, state). It is built once per episode and kept in sync by hooking `Grid.set` on that grid instance. Door state changes, which don't go through `Grid.set`, only ever affect the cell in front of the agent, so that cell is refreshed on every step. The hooks are small module-level classes rather than closures, so accelerated environments can be pickled and deep-copied, and a copy of the grid (`Grid.copy()`) gets its own mirror.
2. **The view is computed in Rust** ([`src/lib.rs`](https://github.com/BetaNow/minigrid-rs/blob/main/src/lib.rs)) directly on that array: slice, rotation, visibility and encoding, reproducing the Python algorithm step by step. This now takes **~0.6 µs** per step, down from ~50 µs.
3. **The result is returned as a numpy array** through [PyO3](https://pyo3.rs) and [rust-numpy](https://github.com/PyO3/rust-numpy).

## Correctness

Speed is worthless if the results change. [`tests/test_parity.py`](https://github.com/BetaNow/minigrid-rs/blob/main/tests/test_parity.py) runs the original and the accelerated environment side by side, with the same seed and the same actions, and compares **every observation byte for byte**, as well as rewards and episode ends.

- **All 172 registered environments (76 MiniGrid + 96 BabyAI), 2,000 steps each, run three times:** twice with random actions (2 seeds) and once with a policy that picks up, drops and toggles objects whenever it faces one, so that rare events like unlocking a door with the right key happen often. A separate test checks that this policy really unlocks doors.
- **Other view sizes:** the same lockstep comparison runs with 3×3, 5×5, 9×9 and 11×11 views (via `ViewSizeWrapper`), not just the default 7×7.
- **The mirror itself is checked against the real grid** every 25 steps and at every episode end, so a desync is caught even when it is outside the agent's view.
- **Grid copies, pickling and deep copies:** after a `Grid.copy()`, the copy can be modified without touching the original; after a `pickle` or `copy.deepcopy` round trip, both the copy and the original keep matching the reference implementation.
- The 6 `WFC` environments are skipped when their optional dependency (`minigrid[wfc]`) is not installed.

## Installation

```bash
pip install minigrid-rs
```

Prebuilt wheels are available for Python ≥ 3.11 on Linux (x86_64, aarch64, glibc and musl), macOS (Intel and Apple Silicon) and Windows (x64). No Rust toolchain needed.

## Development

To build from source, you need Python ≥ 3.11 and a Rust toolchain ([rustup](https://rustup.rs)).

```bash
python -m venv .venv
.venv/bin/pip install maturin pytest minigrid
.venv/bin/maturin develop --release
```

Run the parity tests:

```bash
.venv/bin/python -m pytest tests/ -q
```

Reproduce the benchmark, or profile either version:

```bash
.venv/bin/python bench/bench_minigrid.py
.venv/bin/python bench/bench_minigrid.py --profile --fast
```

## Limitations

- `accelerate()` patches a single environment instance (`gen_obs` and its grid's `set`). It assumes the environment changes its grid through `Grid.set`, which all built-in MiniGrid and BabyAI environments do. Custom code that writes to `grid.grid` directly, or changes an object's state anywhere other than the cell in front of the agent (for example opening a door from a script), would get stale observations.
- Only the observation is accelerated. The rest of the step (game logic, Gymnasium wrappers) is still Python, and is now the bottleneck.

## Roadmap

- [x] Targeted parity tests for rare events (unlocking doors, boxes, carrying objects).
- [x] BabyAI environments, pickling and grid copies.
- [ ] Move the whole `step` to Rust for a much larger speedup.
- [ ] Batched / vectorized environments running many grids at once.
- [x] Publish wheels on PyPI.

## Project layout

```
src/lib.rs                     Rust implementation of the observation
python/minigrid_rs/__init__.py accelerate(): plugs the Rust code into an env
tests/test_parity.py           byte-for-byte parity against the original
bench/bench_minigrid.py        benchmark and profiler
```

## License

[MIT](https://github.com/BetaNow/minigrid-rs/blob/main/LICENSE)
