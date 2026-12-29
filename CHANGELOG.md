# Changelog

Speedups are for a full environment step with random actions, compared with pure Python MiniGrid, on an Apple M2.

## 0.2.1 (2026-12-29)

- `reset()` is 1.2–2× faster than in 0.2.0. The numeric mirror of each new grid is now built in Rust, in 2–8 µs. Encodings still come from each object's own `encode()`, called once for all the built-in objects of the same type and color. `MultiRoom` gains the least, because generating its map in Python takes most of the reset.
- Fixed: the grid of a finished episode stayed in memory until Python's garbage collector ran, because the grid and its `set` hook pointed to each other. It is now freed at the next reset.
- Compared with MiniGrid's main branch, whose own reset got faster, a reset was often slower in 0.2.0 than without minigrid-rs. It is now as fast (`MultiRoom-N6`, `FourRooms`) or up to 2.4× faster (`Empty-5x5`). With 10-step episodes in `FourRooms`, stepping and resetting is 12.6× faster than MiniGrid 3.3.0 (7.3× before), and 3.5× faster than its main branch (2× before).

## 0.2.0 (2026-12-18)

Fixes for the cases the MiniGrid maintainers reported after testing 0.1.5:

- Fixed: `make_vec` and `RustVectorEnv` with observation wrappers. The vector env rebuilt each observation from `image`, `direction` and `mission` instead of using what the wrapper returned: it dropped `goal_direction` (`DirectionObsWrapper`), turned the −1 of `SymbolicObsWrapper` into 255, returned mission strings instead of the missions encoded by `DictObservationSpaceWrapper`, and raised `TypeError` with `ImgObsWrapper` or `FlatObsWrapper`. When a wrapper changes the layout of the observation, `RustVectorEnv` now hands the work to a `SyncVectorEnv` over the same accelerated envs. When the layout is MiniGrid's own, it takes the values from the observation each env returns.
- Fixed: custom objects in the agent's view. The observation was still computed in Rust when the grid held an object Rust does not know, so a `Wall` subclass the agent can see through hid the goal behind it. Such grids now compute the observation in Python too. Built-in objects with a method replaced on the instance count as custom objects.
- Fixed: doors changed in place. Opening a door from a script (setting `is_open`) was not seen by the Rust step, and the agent stayed in front of the open door. Door states are now read before every step.
- Fixed: methods replaced before `import minigrid_rs`. Replaced `Grid` methods were detected by comparing them with the methods found at import, so a patch made before the import went unnoticed. MiniGrid's own methods are now recognized by their source file. The same check covers the built-in object classes (`see_behind`, `can_overlap`...) and the environment (`gen_obs`, `gen_obs_grid`, `get_view_exts`, `front_pos`, `dir_vec`, `MiniGridEnv.step`). An env class with its own `gen_obs` is left as it is.
- Tested against MiniGrid's main branch, which now includes [Farama-Foundation/Minigrid#594](https://github.com/Farama-Foundation/Minigrid/pull/594): all parity tests pass, and so do MiniGrid's own environment, wrapper and world object tests (3,503 tests) run on accelerated envs.
- These checks cost some speed. Compared with 0.1.5 on the same machine, a single env runs 0–13% fewer steps per second (the most in envs with doors, whose state is read on every step) and `make_vec` 4–9% fewer. The full step is now 15–38× faster than Python, and `make_vec` 21–82× faster than `SyncVectorEnv` with 64 envs.
- `bench/train_ppo.py`: a PPO training run on MiniGrid, timed with `SyncVectorEnv`, `SyncVectorEnv` + `accelerate()` or `make_vec`. On an Apple M2 with PyTorch on one CPU thread, a whole run is about 1.4× faster, the time spent in the env drops from 28–29% to 1–4%, and the three runs end with the same network weights.

## 0.1.5 (2026-12-16)

- Fixed: custom grid accessors were ignored. MiniGrid builds observations and steps through `Grid.get`, `slice`, `rotate_left`, `process_vis` and `encode`, and a wrapper can replace them (a `Grid` subclass, or a method patched on the class or on one grid), for example to hide cells from the agent. minigrid-rs read its own copy of the grid instead. Such grids now run the original Python code, in `accelerate()` and in `make_vec`.
- Tested against MiniGrid's pending pure Python speedup ([Farama-Foundation/Minigrid#594](https://github.com/Farama-Foundation/Minigrid/pull/594)): all parity tests pass, and so do MiniGrid's own environment, wrapper and grid tests run on accelerated envs. CI also runs the parity tests against MiniGrid's main branch.
- Checking the grid on every step costs about 0.15 µs: a single env runs about 10% fewer steps per second, and the full step is now 17–38× faster than Python. `make_vec` checks at reset and after `call`/`set_attr` only, and keeps its speed (23–94× faster than `SyncVectorEnv` with 64 envs).

## 0.1.4 (2026-12-15)

- `make_vec(env_id, num_envs)` and `RustVectorEnv(env_fns)`: a Gymnasium vector env that behaves like `SyncVectorEnv` (`NEXT_STEP` autoreset) and steps all its envs in one Rust call. With 64 envs it runs 23–96× faster than `SyncVectorEnv`.
- The observation code reuses its working buffers across the envs of a batch.
- `tests/test_vector.py`: parity of `make_vec` with `SyncVectorEnv` on every environment except the BabyAI `Synth` levels, whose own level generation can retry for minutes in `reset()`.

## 0.1.3 (2026-12-15)

- The grid mirror is built in a single pass over the occupied cells instead of `Grid.encode()`. `reset()` is 1.3–2.1× faster, and the full step is now 17–43× faster than Python.

## 0.1.2 (2026-12-15)

- The game logic of `step` runs in Rust, in the same call as the observation, for every action that leaves the grid unchanged. Grid-changing actions and custom objects still run the original Python code. The full step is now 13–41× faster than Python.
- Environments that override `step` and call `super().step()` (BabyAI, `KeyCorridor`, `DynamicObstacles`...) keep their own logic: `accelerate()` gives the env a generated subclass with the Rust step just above `MiniGridEnv`.
- The parity tests also compare the agent's position, direction, step count and carried object.

## 0.1.1 (2026-12-15)

- Fixed: copying a grid of an accelerated env (`Grid.copy()`) changed the original grid, deep copies wrote into the original env, and accelerated envs could not be pickled.
- `gen_obs_image` rejects even view sizes, as `MiniGridEnv` does.
- `minigrid_rs.__version__`.
- Parity tests for all BabyAI environments, object interactions (picking up keys, unlocking doors), other view sizes, grid copies, pickling and deep copies. CI runs them on Python 3.11, 3.12 and 3.13.
- PyPI page: project links, keywords and classifiers.

## 0.1.0 (2026-12-13)

- First release: `accelerate(env)` computes the agent's observation in Rust from a numeric mirror of the grid. The full step is 9–17× faster than Python.
- Wheels for Linux (glibc and musl, x86_64 and aarch64), macOS (Intel and Apple Silicon) and Windows (x64), for Python 3.11 and later.
