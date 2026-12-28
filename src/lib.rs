//! Rust core of minigrid-rs: the agent's observation (`MiniGridEnv.gen_obs_grid`
//! + `Grid.encode`), the game logic of `MiniGridEnv.step`, and a batched step
//! for vector envs.
//!
//! Instead of walking Python objects cell by cell, we work directly on the
//! numeric encoding of the grid: a `width × height × 3` byte array holding
//! (object type, color, state) for every cell.

use numpy::ndarray::Array3;
use numpy::{
    IntoPyArray, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadwriteArray1, PyReadwriteArray2, PyReadwriteArray4, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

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
    let mut out = vec![0; v * v * 3];
    let mut scratch = Scratch::default();
    observe_into(grid, w, h, agent, dir, v, see_through_walls, carried, &mut out, &mut scratch);
    out
}

/// Working memory of `observe_into`, reused across the envs of a batch.
#[derive(Default)]
pub struct Scratch {
    view: Vec<Cell>,
    rotated: Vec<Cell>,
    mask: Vec<bool>,
}

/// Same as `observe`, but writes the observation into `out` (length `v * v * 3`).
#[allow(clippy::too_many_arguments)]
pub fn observe_into(
    grid: &[u8],
    w: usize,
    h: usize,
    agent: (i64, i64),
    dir: u8,
    v: usize,
    see_through_walls: bool,
    carried: Option<Cell>,
    out: &mut [u8],
    scratch: &mut Scratch,
) {
    let Scratch { view, rotated, mask } = scratch;
    view.clear();
    view.resize(v * v, EMPTY);
    rotated.clear();
    rotated.resize(v * v, EMPTY);
    mask.clear();
    mask.resize(v * v, see_through_walls);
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
    for _ in 0..((dir as usize + 1) % 4) {
        for i in 0..v {
            for j in 0..v {
                rotated[idx(j, v - 1 - i)] = view[idx(i, j)];
            }
        }
        std::mem::swap(view, rotated);
    }

    // 4. Visibility (Grid.process_vis), reproduced exactly.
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
    for k in 0..v * v {
        out[k * 3..k * 3 + 3].copy_from_slice(if mask[k] { &view[k] } else { &UNSEEN });
    }
}

// More object types (`minigrid.core.constants.OBJECT_TO_IDX`).
const TYPE_EMPTY: u8 = 1;
const TYPE_FLOOR: u8 = 3;
const TYPE_KEY: u8 = 5;
const TYPE_BALL: u8 = 6;
const TYPE_BOX: u8 = 7;
const TYPE_GOAL: u8 = 8;
const TYPE_LAVA: u8 = 9;

// `MiniGridEnv.Actions`.
const LEFT: i64 = 0;
const RIGHT: i64 = 1;
const FORWARD: i64 = 2;
const PICKUP: i64 = 3;
const DROP: i64 = 4;
const TOGGLE: i64 = 5;
const DONE: i64 = 6;

/// What a step did besides moving or turning the agent.
pub const EVENT_NONE: u8 = 0;
pub const EVENT_GOAL: u8 = 1;
pub const EVENT_LAVA: u8 = 2;

/// `DIR_TO_VEC`: 0 = right, 1 = down, 2 = left, 3 = up.
const DIR_TO_VEC: [(i64, i64); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];

/// Equivalent of `WorldObj.can_overlap()` for the built-in objects.
#[inline]
fn can_overlap(c: Cell) -> bool {
    match c[0] {
        TYPE_EMPTY | TYPE_FLOOR | TYPE_GOAL | TYPE_LAVA => true,
        TYPE_DOOR => c[2] == STATE_OPEN,
        _ => false,
    }
}

/// The game logic of `MiniGridEnv.step`, for the actions that leave the grid unchanged.
///
/// Returns the agent's new position and direction, and an `EVENT_*`.
/// Returns `None` when the action changes the grid (picking up or dropping
/// an object, opening a door or a box) or when the cell in front of the
/// agent is outside the grid: the original Python code handles those.
/// Only valid when every object in the grid is a built-in MiniGrid object.
pub fn step_logic(
    grid: &[u8],
    w: usize,
    h: usize,
    agent: (i64, i64),
    dir: u8,
    action: i64,
    carrying: bool,
) -> Option<((i64, i64), u8, u8)> {
    let (dx, dy) = DIR_TO_VEC[dir as usize];
    let (fx, fy) = (agent.0 + dx, agent.1 + dy);
    if fx < 0 || fy < 0 || fx as usize >= w || fy as usize >= h {
        return None;
    }
    let o = ((fx as usize) * h + fy as usize) * 3;
    let front: Cell = [grid[o], grid[o + 1], grid[o + 2]];
    let kind = front[0];
    let empty = kind == TYPE_EMPTY;
    let unchanged = Some((agent, dir, EVENT_NONE));
    match action {
        LEFT => Some((agent, (dir + 3) % 4, EVENT_NONE)),
        RIGHT => Some((agent, (dir + 1) % 4, EVENT_NONE)),
        FORWARD => {
            let pos = if can_overlap(front) { (fx, fy) } else { agent };
            let event = match kind {
                TYPE_GOAL => EVENT_GOAL,
                TYPE_LAVA => EVENT_LAVA,
                _ => EVENT_NONE,
            };
            Some((pos, dir, event))
        }
        // Nothing to pick up, or the hands are full.
        PICKUP if empty || carrying || !matches!(kind, TYPE_KEY | TYPE_BALL | TYPE_BOX) => unchanged,
        // Nothing to drop, or no room to drop it.
        DROP if !empty || !carrying => unchanged,
        // Only doors and boxes react to `toggle`.
        TOGGLE if !matches!(kind, TYPE_DOOR | TYPE_BOX) => unchanged,
        DONE => unchanged,
        _ => None,
    }
}

/// Checks the arguments shared by the Python functions; returns the grid and its size.
fn check_args<'a>(
    grid: &'a PyReadonlyArray3<'_, u8>,
    view_size: usize,
) -> PyResult<(&'a [u8], usize, usize)> {
    let shape = grid.shape();
    if shape[2] != 3 {
        return Err(PyValueError::new_err("grid must have shape (w, h, 3)"));
    }
    // Same rule as MiniGridEnv: the agent sits in the middle of the bottom row.
    if view_size < 3 || view_size % 2 == 0 {
        return Err(PyValueError::new_err("view size must be odd and at least 3"));
    }
    let data = grid
        .as_slice()
        .map_err(|_| PyValueError::new_err("grid must be C-contiguous"))?;
    Ok((data, shape[0], shape[1]))
}

fn to_numpy<'py>(py: Python<'py>, v: usize, out: Vec<u8>) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let arr = Array3::from_shape_vec((v, v, 3), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Reads an encoding returned by `WorldObj.encode()`.
fn read_code(code: &Bound<'_, PyAny>) -> PyResult<Cell> {
    Ok([
        code.get_item(0)?.extract()?,
        code.get_item(1)?.extract()?,
        code.get_item(2)?.extract()?,
    ])
}

/// Builds the numeric mirror of a grid, in one pass over `Grid.grid`.
///
/// `cells` is indexed `[j * width + i]`; the mirror is indexed `[i, j]`.
/// `builtins` maps each built-in object class to the number of attributes of
/// a fresh instance, and `methods` holds the names of the methods Rust
/// reproduces: an object of another class, or with one of these names among
/// its own attributes, is custom.
///
/// Returns the mirror, whether the grid holds custom objects, and its doors
/// as `{(i, j): [door, state]}`.
///
/// Every encoding comes from the object's own `encode()`. For the built-in
/// objects other than doors it only depends on `type` and `color`, so it is
/// called once per pair: a grid is mostly made of identical walls.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn encode_grid<'py>(
    py: Python<'py>,
    cells: &Bound<'py, PyAny>,
    width: usize,
    height: usize,
    builtins: &Bound<'py, PyDict>,
    methods: &Bound<'py, PyAny>,
    door_class: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray3<u8>>, bool, Bound<'py, PyDict>)> {
    let mut classes = Vec::with_capacity(builtins.len());
    for (class, attrs) in builtins.iter() {
        let is_door = class.is(door_class);
        classes.push((class, attrs.extract::<usize>()?, is_door));
    }
    let mut out = EMPTY.repeat(width * height);
    let doors = PyDict::new(py);
    let mut custom = false;
    // (class, type, color, encoding) of the objects met so far. The values are
    // compared by identity; owning them keeps an address from being reused.
    let mut seen: Vec<(usize, Bound<'py, PyAny>, Bound<'py, PyAny>, Cell)> = Vec::new();

    for (k, obj) in cells.try_iter()?.enumerate() {
        let obj = obj?;
        if obj.is_none() {
            continue;
        }
        if k >= width * height {
            return Err(PyIndexError::new_err("the grid has more cells than width * height"));
        }
        let (i, j) = (k % width, k / width);
        let encode = || read_code(&obj.call_method0(intern!(py, "encode"))?);

        let class = obj.get_type();
        let code = 'code: {
            let Some(c) = classes.iter().position(|(known, _, _)| known.is(&class)) else {
                custom = true;
                break 'code encode()?;
            };
            let (_, expected, is_door) = classes[c];
            let attrs = obj.getattr(intern!(py, "__dict__"))?.cast_into::<PyDict>()?;
            if attrs.len() > expected
                && !methods
                    .call_method1(intern!(py, "isdisjoint"), (&attrs,))?
                    .extract::<bool>()?
            {
                custom = true;
                break 'code encode()?;
            }
            if is_door {
                let code = encode()?;
                let entry = PyList::new(py, [obj.clone(), code[2].into_pyobject(py)?.into_any()])?;
                doors.set_item((i, j), entry)?;
                break 'code code;
            }
            let kind = attrs.get_item(intern!(py, "type"))?;
            let color = attrs.get_item(intern!(py, "color"))?;
            let (Some(kind), Some(color)) = (kind, color) else {
                break 'code encode()?;
            };
            let known = seen
                .iter()
                .find(|(c2, kind2, color2, _)| *c2 == c && kind2.is(&kind) && color2.is(&color));
            if let Some(entry) = known {
                break 'code entry.3;
            }
            let code = encode()?;
            seen.push((c, kind, color, code));
            code
        };
        let o = (i * height + j) * 3;
        out[o..o + 3].copy_from_slice(&code);
    }

    let mirror = Array3::from_shape_vec((width, height, 3), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((mirror.into_pyarray(py), custom, doors))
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
    if agent_dir > 3 {
        return Err(PyValueError::new_err("agent direction must be 0, 1, 2 or 3"));
    }
    let (data, w, h) = check_args(&grid, view_size)?;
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
    to_numpy(py, view_size, out)
}

/// One step and the observation that follows it, in a single call.
///
/// Returns `(x, y, direction, event, image)`, or `None` when the step must
/// be done by the original Python code (see `step_logic`).
#[pyfunction]
#[pyo3(signature = (grid, agent_x, agent_y, agent_dir, action, view_size, see_through_walls, carried=None))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn step_and_observe<'py>(
    py: Python<'py>,
    grid: PyReadonlyArray3<'py, u8>,
    agent_x: i64,
    agent_y: i64,
    agent_dir: i64,
    action: i64,
    view_size: usize,
    see_through_walls: bool,
    carried: Option<(u8, u8, u8)>,
) -> PyResult<Option<(i64, i64, u8, u8, Bound<'py, PyArray3<u8>>)>> {
    let (data, w, h) = check_args(&grid, view_size)?;
    if !(0..4).contains(&agent_dir) {
        return Ok(None); // the original code raises the right error
    }
    let carried = carried.map(|(t, c, s)| [t, c, s]);
    let Some((pos, dir, event)) = step_logic(
        data,
        w,
        h,
        (agent_x, agent_y),
        agent_dir as u8,
        action,
        carried.is_some(),
    ) else {
        return Ok(None);
    };
    let out = observe(data, w, h, pos, dir, view_size, see_through_walls, carried);
    Ok(Some((pos.0, pos.1, dir, event, to_numpy(py, view_size, out)?)))
}

/// `events` value for an env that `step_batch` left to Python.
pub const EVENT_PYTHON: u8 = 255;

/// Steps many environments at once, for the vector env.
///
/// All arrays have one row per env; only the envs listed in `indices` are
/// stepped. For each of them, `pos` and `dirs` are updated in place, the
/// observation is written into `images[i]` and the outcome into
/// `events[i]`: an `EVENT_*`, or `EVENT_PYTHON` when the step must be done
/// by the original Python code (then nothing else is written for that env).
/// `carried[i]` is the encoding of the carried object, or `[0, 0, 0]`
/// (type "unseen") when the agent carries nothing.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn step_batch<'py>(
    grids: Vec<PyReadonlyArray3<'py, u8>>,
    indices: PyReadonlyArray1<'py, i64>,
    actions: PyReadonlyArray1<'py, i64>,
    mut pos: PyReadwriteArray2<'py, i64>,
    mut dirs: PyReadwriteArray1<'py, i64>,
    carried: PyReadonlyArray2<'py, u8>,
    see_through_walls: PyReadonlyArray1<'py, bool>,
    mut events: PyReadwriteArray1<'py, u8>,
    mut images: PyReadwriteArray4<'py, u8>,
) -> PyResult<()> {
    let n = grids.len();
    let shape = images.shape();
    let v = shape[1];
    if shape[0] != n || shape[2] != v || shape[3] != 3 || v < 3 || v % 2 == 0 {
        return Err(PyValueError::new_err("images must have shape (n, v, v, 3), v odd and >= 3"));
    }
    let same_len = [actions.len(), dirs.len(), see_through_walls.len(), events.len()];
    if same_len.iter().any(|&len| len != n) || pos.shape() != [n, 2] || carried.shape() != [n, 3] {
        return Err(PyValueError::new_err("every array needs one row per env"));
    }
    let not_contiguous = |_| PyValueError::new_err("arrays must be C-contiguous");
    let indices = indices.as_slice().map_err(not_contiguous)?;
    let actions = actions.as_slice().map_err(not_contiguous)?;
    let carried = carried.as_slice().map_err(not_contiguous)?;
    let see_through_walls = see_through_walls.as_slice().map_err(not_contiguous)?;
    let pos = pos.as_slice_mut().map_err(not_contiguous)?;
    let dirs = dirs.as_slice_mut().map_err(not_contiguous)?;
    let events = events.as_slice_mut().map_err(not_contiguous)?;
    let images = images.as_slice_mut().map_err(not_contiguous)?;
    let obs_len = v * v * 3;
    let mut scratch = Scratch::default();

    for &i in indices {
        let i = usize::try_from(i)
            .ok()
            .filter(|&i| i < n)
            .ok_or_else(|| PyValueError::new_err("env index out of range"))?;
        let grid = &grids[i];
        let gshape = grid.shape();
        if gshape[2] != 3 {
            return Err(PyValueError::new_err("grids must have shape (w, h, 3)"));
        }
        let (w, h) = (gshape[0], gshape[1]);
        let data = grid.as_slice().map_err(not_contiguous)?;
        let dir = dirs[i];
        let c = &carried[i * 3..i * 3 + 3];
        let carried_obj = (c[0] != 0).then(|| [c[0], c[1], c[2]]);
        let agent = (pos[i * 2], pos[i * 2 + 1]);
        let result = if (0..4).contains(&dir) {
            step_logic(data, w, h, agent, dir as u8, actions[i], carried_obj.is_some())
        } else {
            None
        };
        let Some((new_pos, new_dir, event)) = result else {
            events[i] = EVENT_PYTHON;
            continue;
        };
        pos[i * 2] = new_pos.0;
        pos[i * 2 + 1] = new_pos.1;
        dirs[i] = new_dir as i64;
        events[i] = event;
        let out = &mut images[i * obs_len..(i + 1) * obs_len];
        observe_into(data, w, h, new_pos, new_dir, v, see_through_walls[i], carried_obj, out, &mut scratch);
    }
    Ok(())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_grid, m)?)?;
    m.add_function(wrap_pyfunction!(gen_obs_image, m)?)?;
    m.add_function(wrap_pyfunction!(step_and_observe, m)?)?;
    m.add_function(wrap_pyfunction!(step_batch, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
