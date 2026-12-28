use killscreen_sim_core::{Action, Board, Sim, StartState};
use killscreen_sim_search::{plan, SearchConfig};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3::IntoPyObjectExt;

fn value_error(message: String) -> PyErr {
    PyValueError::new_err(message)
}

fn json_to_py(py: Python<'_>, value: &serde_json::Value) -> PyResult<Py<PyAny>> {
    use serde_json::Value;
    match value {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => b.into_py_any(py),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                u.into_py_any(py)
            } else if let Some(i) = n.as_i64() {
                i.into_py_any(py)
            } else if let Some(f) = n.as_f64() {
                f.into_py_any(py)
            } else {
                Err(value_error(format!("unsupported number: {n}")))
            }
        }
        Value::String(s) => s.as_str().into_py_any(py),
        Value::Array(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(json_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (key, item) in map {
                dict.set_item(key, json_to_py(py, item)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

/// Clean-room Pac-Man rules engine. A `PySim` owns a board and a plain-data state, so
/// `clone()` is a save state.
#[pyclass]
struct PySim {
    inner: Sim,
}

#[pymethods]
impl PySim {
    /// Build a fresh game on `board_json` at `level` (display level 1..=256).
    #[new]
    fn new(board_json: &str, level: u8) -> PyResult<Self> {
        let board = Board::from_json(board_json).map_err(value_error)?;
        let inner = Sim::new(board, level).map_err(value_error)?;
        Ok(Self { inner })
    }

    /// Build a fresh game from a frame-0 snapshot JSON (used for routes that start
    /// one boot frame after the normal starts).
    #[staticmethod]
    fn new_with_start(board_json: &str, level: u8, start_json: &str) -> PyResult<Self> {
        let board = Board::from_json(board_json).map_err(value_error)?;
        let start: StartState =
            serde_json::from_str(start_json).map_err(|e| value_error(e.to_string()))?;
        let inner = Sim::new_with_start(board, level, start).map_err(value_error)?;
        Ok(Self { inner })
    }

    /// Restore a sim from a board JSON and a state JSON produced by `state_json()`.
    #[staticmethod]
    fn from_json(board_json: &str, state_json: &str) -> PyResult<Self> {
        let inner = Sim::from_json(board_json, state_json).map_err(value_error)?;
        Ok(Self { inner })
    }

    /// Return an independent copy of this sim (a save state).
    #[pyo3(name = "clone")]
    fn clone_sim(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }

    fn __copy__(&self) -> Self {
        self.clone_sim()
    }

    /// The board this sim was built with, as JSON.
    fn board_json(&self) -> PyResult<String> {
        self.inner.board.to_json().map_err(value_error)
    }

    /// The current state as JSON.
    fn state_json(&self) -> PyResult<String> {
        self.inner.to_state_json().map_err(value_error)
    }

    /// The current state as a Python dict (same fields as `state_json()`).
    fn state(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value: serde_json::Value =
            serde_json::from_str(&self.inner.to_state_json().map_err(value_error)?)
                .map_err(|e| value_error(e.to_string()))?;
        json_to_py(py, &value)
    }

    /// Hold `action` (0 noop, 1 up, 2 down, 3 left, 4 right) for `frames` frames.
    /// Returns the step result as JSON: `{"events": [...], "done": bool}`.
    fn step(&mut self, action: u8, frames: u8) -> PyResult<String> {
        let action =
            Action::from_u8(action).ok_or_else(|| PyValueError::new_err("action must be 0..=4"))?;
        let result = self.inner.step(action, frames);
        serde_json::to_string(&result).map_err(|e| value_error(e.to_string()))
    }

    /// Plan an action sequence over `horizon_frames` with `beam_width` and `action_frames`
    /// per decision. Returns the action bytes as a JSON list.
    fn plan(&self, horizon_frames: u32, beam_width: usize, action_frames: u8) -> PyResult<String> {
        let config = SearchConfig {
            horizon_frames,
            beam_width,
            action_frames,
            ..SearchConfig::default()
        };
        let actions = plan(&self.inner.board, &self.inner.state, &config);
        let values: Vec<u8> = actions.into_iter().map(Action::as_u8).collect();
        serde_json::to_string(&values).map_err(|e| value_error(e.to_string()))
    }
}

#[pymodule]
fn killscreen_sim(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySim>()?;
    Ok(())
}
