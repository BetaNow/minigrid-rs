# minigrid-rs

[![PyPI](https://img.shields.io/pypi/v/minigrid-rs)](https://pypi.org/project/minigrid-rs/)
[![Release](https://github.com/BetaNow/minigrid-rs/actions/workflows/release.yml/badge.svg)](https://github.com/BetaNow/minigrid-rs/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Rust-accelerated observations for [MiniGrid](https://github.com/Farama-Foundation/Minigrid): a 9–17× faster environment step, with byte-identical results.**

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
| `MiniGrid-Empty-8x8-v0` | 17,748 | 276,812 | **15.6×** |
| `MiniGrid-DoorKey-8x8-v0` | 15,603 | 263,620 | **16.9×** |
| `MiniGrid-FourRooms-v0` | 12,949 | 180,608 | **13.9×** |
| `MiniGrid-MultiRoom-N6-v0` | 13,749 | 128,040 | **9.3×** |

*Apple M2, Python 3.15.2, MiniGrid 3.3.0, Gymnasium 1.4.0, Rust 1.100.1.*

## Why it was slow

Profiling `DoorKey-8x8` showed that **~88% of the step time** was spent in a single function, `MiniGridEnv.gen_obs_grid`, which builds the agent's 7×7 egocentric view:

- it copies a slice of the grid cell by cell, as Python objects,
- rotates it up to 4 times,
- computes which cells are hidden behind walls,
- then encodes the result into a numpy array.

Over 30,000 steps, that meant around **6 million** grid `get`/`set` calls and **~725,000** temporary `Wall` objects. The game logic itself (moving, opening doors) costs almost nothing.

## How it works

1. **A numeric mirror of the grid.** `accelerate()` keeps an encoded copy of the grid (a `width × height × 3` `uint8` array: object type, color, state). It is built once per episode and kept in sync by hooking `Grid.set`. Door state changes, which don't go through `Grid.set`, only ever affect the cell in front of the agent, so that cell is refreshed on every step.
2. **The view is computed in Rust** ([`src/lib.rs`](src/lib.rs)) directly on that array: slice, rotation, visibility and encoding, reproducing the Python algorithm step by step. This now takes **~0.6 µs** per step, down from ~50 µs.
3. **The result is returned as a numpy array** through [PyO3](https://pyo3.rs) and [rust-numpy](https://github.com/PyO3/rust-numpy).

## Correctness

Speed is worthless if the results change. [`tests/test_parity.py`](tests/test_parity.py) runs the original and the accelerated environment side by side, with the same seed and the same actions, and compares **every observation byte for byte**, as well as rewards and episode ends.

- **76 MiniGrid environments × 2 seeds × 2,000 steps: all identical.**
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

- `accelerate()` patches a single environment instance (`gen_obs` and its grid's `set`). It assumes the environment changes its grid through `Grid.set`, which all built-in MiniGrid environments do. Custom environments that write to `grid.grid` directly would get stale observations.
- The parity tests use random actions, so rare situations (e.g. unlocking a door with the right key) are covered less often than common ones.
- Only the observation is accelerated. The rest of the step (game logic, Gymnasium wrappers) is still Python, and is now the bottleneck.

## Roadmap

- [ ] Targeted parity tests for rare events (unlocking doors, boxes, carrying objects).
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

[MIT](LICENSE)
