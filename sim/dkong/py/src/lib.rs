use killscreen_dkong_core::{Action, RngState, Scene, Sim};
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

/// Clean-room Donkey Kong rules engine. A `PySim` owns a scene and a plain-data state, so
/// `clone()` is a save state.
#[pyclass]
struct PySim {
    inner: Sim,
}

#[pymethods]
impl PySim {
    #[new]
    fn new(scene_json: &str) -> PyResult<Self> {
        let scene = Scene::from_json(scene_json).map_err(value_error)?;
        let inner = Sim::new(scene).map_err(value_error)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_json(scene_json: &str, state_json: &str) -> PyResult<Self> {
        let inner = Sim::from_json(scene_json, state_json).map_err(value_error)?;
        Ok(Self { inner })
    }

    #[pyo3(name = "clone")]
    fn clone_sim(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }

    fn __copy__(&self) -> Self {
        self.clone_sim()
    }

    fn scene_json(&self) -> PyResult<String> {
        self.inner.scene.to_json().map_err(value_error)
    }

    fn set_scene_json(&mut self, scene_json: &str) -> PyResult<()> {
        let scene = Scene::from_json(scene_json).map_err(value_error)?;
        self.inner.set_scene(scene).map_err(value_error)
    }

    fn state_json(&self) -> PyResult<String> {
        self.inner.to_state_json().map_err(value_error)
    }

    fn state(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value: serde_json::Value =
            serde_json::from_str(&self.inner.to_state_json().map_err(value_error)?)
                .map_err(|e| value_error(e.to_string()))?;
        json_to_py(py, &value)
    }

    fn set_rng(&mut self, random: u8, frame_clock: u8, idle_loops: u8) {
        self.inner.set_rng(RngState {
            random,
            frame_clock,
            idle_loops,
        });
    }

    /// Hold `action` (0 noop, 1 left, 2 right, 3 up, 4 down, 5 jump, 6 jump_left,
    /// 7 jump_right) for `frames` frames. Returns `{"events": [...], "done": bool}`.
    fn step(&mut self, action: u8, frames: u8) -> PyResult<String> {
        let action =
            Action::from_u8(action).ok_or_else(|| PyValueError::new_err("action must be 0..=7"))?;
        let result = self.inner.step(action, frames);
        serde_json::to_string(&result).map_err(|e| value_error(e.to_string()))
    }

    fn step_frame(&mut self, action: u8) -> PyResult<String> {
        let action =
            Action::from_u8(action).ok_or_else(|| PyValueError::new_err("action must be 0..=7"))?;
        let result = self.inner.step_frame(action);
        serde_json::to_string(&result).map_err(|e| value_error(e.to_string()))
    }
}

#[pymodule]
fn killscreen_dkong_sim(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySim>()?;
    module.add("PySim", module.getattr("PySim")?)?;
    module.add("Sim", module.getattr("PySim")?)?;
    Ok(())
}
