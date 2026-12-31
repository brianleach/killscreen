use killscreen_qbert_core::{Action, Scene, Sim};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

fn value_error(message: String) -> PyErr { PyValueError::new_err(message) }

fn json_to_py(py: Python<'_>, value: &serde_json::Value) -> PyResult<Py<PyAny>> {
    use pyo3::IntoPyObjectExt;
    use serde_json::Value;
    match value {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => b.into_py_any(py),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() { u.into_py_any(py) }
            else if let Some(i) = n.as_i64() { i.into_py_any(py) }
            else if let Some(f) = n.as_f64() { f.into_py_any(py) }
            else { Err(value_error(format!("unsupported number: {n}"))) }
        }
        Value::String(s) => s.as_str().into_py_any(py),
        Value::Array(items) => {
            let list = PyList::empty(py);
            for item in items { list.append(json_to_py(py, item)?)?; }
            Ok(list.into_any().unbind())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map { dict.set_item(k, json_to_py(py, v)?)?; }
            Ok(dict.into_any().unbind())
        }
    }
}

#[pyclass]
struct PySim { inner: Sim }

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
    fn clone_sim(&self) -> Self { Self { inner: self.inner.clone() } }
    fn __copy__(&self) -> Self { self.clone_sim() }
    fn scene_json(&self) -> PyResult<String> { self.inner.scene.to_json().map_err(value_error) }
    fn set_scene_json(&mut self, scene_json: &str) -> PyResult<()> {
        let scene = Scene::from_json(scene_json).map_err(value_error)?;
        self.inner.set_scene(scene).map_err(value_error)
    }
    fn state_json(&self) -> PyResult<String> { self.inner.to_state_json().map_err(value_error) }
    fn state(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value: serde_json::Value = serde_json::from_str(&self.inner.to_state_json().map_err(value_error)?)
            .map_err(|e| value_error(e.to_string()))?;
        json_to_py(py, &value)
    }
    fn reset(&mut self) { self.inner.reset(); }
    fn step(&mut self, action: u8, frames: u8) -> PyResult<String> {
        let action = Action::from_u8(action).ok_or_else(|| PyValueError::new_err("action must be 0..=4"))?;
        let result = self.inner.step(action, frames);
        serde_json::to_string(&result).map_err(|e| value_error(e.to_string()))
    }
    fn step_frame(&mut self, action: u8) -> PyResult<String> {
        let action = Action::from_u8(action).ok_or_else(|| PyValueError::new_err("action must be 0..=4"))?;
        let result = self.inner.step_frame(action);
        serde_json::to_string(&result).map_err(|e| value_error(e.to_string()))
    }
}

#[pymodule]
fn killscreen_qbert_sim(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySim>()?;
    module.add("PySim", module.getattr("PySim")?)?;
    module.add("Sim", module.getattr("PySim")?)?;
    Ok(())
}
