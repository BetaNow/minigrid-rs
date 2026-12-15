//! Rust implementation of `MiniGridEnv.gen_obs_grid` + `Grid.encode`.
//!
//! Instead of walking Python objects cell by cell, we work directly on the
//! numeric encoding of the grid: a `width × height × 3` byte array holding
//! (object type, color, state) for every cell.

use numpy::ndarray::Array3;
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Cell = [u8; 3];

// Same values as `minigrid.core.constants`.
const UNSEEN: Cell = [0, 0, 0];
const EMPTY: Cell = [1, 0, 0];
const WALL: Cell = [2, 5, 0]; // grey wall, seen outside the grid bounds
const TYPE_WALL: u8 = 2;
const TYPE_DOOR: u8 = 4;
const STATE_OPEN: u8 = 0;

/// Equivalent of `WorldObj.see_behind()`, computed from the encoding.
#[inline]
fn see_behind(c: Cell) -> bool {
    match c[0] {
        TYPE_WALL => false,
        TYPE_DOOR => c[2] == STATE_OPEN,
        _ => true,
    }
}

/// Computes the agent's `v × v` observation, indexed `[i][j]` like numpy.
///
/// `grid` is the encoding of the full grid, contiguous, with shape `(w, h, 3)`.
#[allow(clippy::too_many_arguments)]
pub fn observe(
    grid: &[u8],
    w: usize,
    h: usize,
    agent: (i64, i64),
    dir: u8,
    v: usize,
    see_through_walls: bool,
    carried: Option<Cell>,
) -> Vec<u8> {
    let vi = v as i64;
    let half = vi / 2;

    // 1. Top-left corner of the view (MiniGridEnv.get_view_exts).
    let (top_x, top_y) = match dir {
        0 => (agent.0, agent.1 - half),
        1 => (agent.0 - half, agent.1),
        2 => (agent.0 - vi + 1, agent.1 - half),
        _ => (agent.0 - half, agent.1 - vi + 1),
    };

    // 2. Cut out the view (Grid.slice); outside the grid, the agent sees a wall.
    let idx = |i: usize, j: usize| i * v + j;
    let mut view = vec![EMPTY; v * v];
    for i in 0..v {
        for j in 0..v {
            let x = top_x + i as i64;
            let y = top_y + j as i64;
            view[idx(i, j)] = if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                let o = ((x as usize) * h + y as usize) * 3;
                [grid[o], grid[o + 1], grid[o + 2]]
            } else {
                WALL
            };
        }
    }

    // 3. Rotate left (dir + 1) times (Grid.rotate_left).
    //    One rotation: new[j][v-1-i] = old[i][j].
    let mut rotated = vec![EMPTY; v * v];
    for _ in 0..((dir as usize + 1) % 4) {
        for i in 0..v {
            for j in 0..v {
                rotated[idx(j, v - 1 - i)] = view[idx(i, j)];
            }
        }
        std::mem::swap(&mut view, &mut rotated);
    }

    // 4. Visibility (Grid.process_vis), reproduced exactly.
    let mut mask = vec![see_through_walls; v * v];
    if !see_through_walls {
        mask[idx(v / 2, v - 1)] = true;
        for j in (0..v).rev() {
            for i in 0..v - 1 {
                if !mask[idx(i, j)] || !see_behind(view[idx(i, j)]) {
                    continue;
                }
                mask[idx(i + 1, j)] = true;
                if j > 0 {
                    mask[idx(i + 1, j - 1)] = true;
                    mask[idx(i, j - 1)] = true;
                }
            }
            for i in (1..v).rev() {
                if !mask[idx(i, j)] || !see_behind(view[idx(i, j)]) {
                    continue;
                }
                mask[idx(i - 1, j)] = true;
                if j > 0 {
                    mask[idx(i - 1, j - 1)] = true;
                    mask[idx(i, j - 1)] = true;
                }
            }
        }
    }

    // 5. The agent sees the object it carries, at its own position.
    view[idx(v / 2, v - 1)] = carried.unwrap_or(EMPTY);

    // 6. Final encoding (Grid.encode with the visibility mask).
    let mut out = Vec::with_capacity(v * v * 3);
    for k in 0..v * v {
        out.extend_from_slice(if mask[k] { &view[k] } else { &UNSEEN });
    }
    out
}

/// The agent's observation, callable from Python.
#[pyfunction]
#[pyo3(signature = (grid, agent_x, agent_y, agent_dir, view_size, see_through_walls, carried=None))]
#[allow(clippy::too_many_arguments)]
fn gen_obs_image<'py>(
    py: Python<'py>,
    grid: PyReadonlyArray3<'py, u8>,
    agent_x: i64,
    agent_y: i64,
    agent_dir: u8,
    view_size: usize,
    see_through_walls: bool,
    carried: Option<(u8, u8, u8)>,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let shape = grid.shape();
    if shape[2] != 3 {
        return Err(PyValueError::new_err("grid must have shape (w, h, 3)"));
    }
    if agent_dir > 3 {
        return Err(PyValueError::new_err("agent direction must be 0, 1, 2 or 3"));
    }
    // Same rule as MiniGridEnv: the agent sits in the middle of the bottom row.
    if view_size < 3 || view_size % 2 == 0 {
        return Err(PyValueError::new_err("view size must be odd and at least 3"));
    }
    let (w, h) = (shape[0], shape[1]);
    let data = grid
        .as_slice()
        .map_err(|_| PyValueError::new_err("grid must be C-contiguous"))?;
    let carried = carried.map(|(t, c, s)| [t, c, s]);
    let out = observe(
        data,
        w,
        h,
        (agent_x, agent_y),
        agent_dir,
        view_size,
        see_through_walls,
        carried,
    );
    let arr = Array3::from_shape_vec((view_size, view_size, 3), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gen_obs_image, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
