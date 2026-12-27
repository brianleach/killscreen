use killscreen_sim_core::{Action, Board, Sim};
use killscreen_sim_search::{plan, SearchConfig};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn value_error(message: String) -> PyErr {
    PyValueError::new_err(message)
}

#[pyclass]
struct PySim {
    inner: Sim,
}

#[pymethods]
impl PySim {
    #[new]
    fn new(board_json: &str, level: u8) -> PyResult<Self> {
        let board = Board::from_json(board_json).map_err(value_error)?;
        let inner = Sim::new(board, level).map_err(value_error)?;
        Ok(Self { inner })
    }

    fn state_json(&self) -> PyResult<String> {
        self.inner.to_state_json().map_err(value_error)
    }

    fn step(&mut self, action: u8, frames: u8) -> PyResult<String> {
        let action = Action::from_u8(action)
            .ok_or_else(|| PyValueError::new_err("action must be 0..=4"))?;
        let result = self.inner.step(action, frames);
        serde_json::to_string(&result).map_err(|e| value_error(e.to_string()))
    }

    fn plan(
        &self,
        horizon_frames: u32,
        beam_width: usize,
        action_frames: u8,
    ) -> PyResult<String> {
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
