use std::sync::Arc;

use killscreen_sim_core::{Action, Board, Sim, StartState, State};
use killscreen_sim_search::{
    best_candidate, evaluate_action_candidates, evaluate_tile_candidates, feature_bytes,
    gumbel_action, plan, rollout_action_sequence, rollout_tile_path, scalar_bytes, ActionContext,
    BatchSim, CandidateScore, Evaluator, GumbelConfig, HeuristicEvaluator, RolloutConfig,
    SearchConfig,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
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

fn parse_config(config_json: Option<&str>) -> PyResult<RolloutConfig> {
    match config_json {
        Some(text) if !text.trim().is_empty() => {
            serde_json::from_str(text).map_err(|e| value_error(format!("invalid config: {e}")))
        }
        _ => Ok(RolloutConfig::default()),
    }
}

fn scores_to_py(
    py: Python<'_>,
    scores: &[CandidateScore],
    risk_weight: f64,
) -> PyResult<Py<PyAny>> {
    let best = best_candidate(scores, risk_weight);
    let value = serde_json::json!({
        "scores": scores,
        "best": best,
    });
    json_to_py(py, &value)
}

fn outcome_to_py(
    py: Python<'_>,
    outcome: &killscreen_sim_search::RolloutOutcome,
) -> PyResult<Py<PyAny>> {
    let value = serde_json::to_value(outcome).map_err(|e| value_error(e.to_string()))?;
    json_to_py(py, &value)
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

    /// Evaluate tile-path candidates from this sim's current state. Returns a dict with
    /// `scores` (one entry per candidate) and `best` (index of the best aggregate score).
    #[pyo3(signature = (candidates, config_json=None))]
    fn evaluate_paths(
        &self,
        py: Python<'_>,
        candidates: Vec<Vec<u16>>,
        config_json: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let config = parse_config(config_json)?;
        let scores =
            evaluate_tile_candidates(&self.inner.board, &self.inner.state, &candidates, &config);
        scores_to_py(py, &scores, config.risk_weight)
    }

    /// Evaluate held-action-sequence candidates from this sim's current state.
    #[pyo3(signature = (candidates, config_json=None))]
    fn evaluate_actions(
        &self,
        py: Python<'_>,
        candidates: Vec<Vec<u8>>,
        config_json: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let config = parse_config(config_json)?;
        let scores =
            evaluate_action_candidates(&self.inner.board, &self.inner.state, &candidates, &config);
        scores_to_py(py, &scores, config.risk_weight)
    }

    /// Roll out one tile path once from this sim's current state.
    #[pyo3(signature = (path, config_json=None))]
    fn rollout_path(
        &self,
        py: Python<'_>,
        path: Vec<u16>,
        config_json: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let config = parse_config(config_json)?;
        let outcome = rollout_tile_path(&self.inner.board, &self.inner.state, &path, &config, None);
        outcome_to_py(py, &outcome)
    }

    /// Roll out one held-action sequence once from this sim's current state.
    #[pyo3(signature = (actions, config_json=None))]
    fn rollout_actions(
        &self,
        py: Python<'_>,
        actions: Vec<u8>,
        config_json: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let config = parse_config(config_json)?;
        let outcome = rollout_action_sequence(
            &self.inner.board,
            &self.inner.state,
            &actions,
            &config,
            None,
        );
        outcome_to_py(py, &outcome)
    }

    /// Rust-computed scalar block bytes for this sim's current state.
    fn scalar_bytes(
        &self,
        py: Python<'_>,
        last_action: u8,
        last_requested: u8,
        last_override: bool,
    ) -> PyResult<Py<PyAny>> {
        let context = ActionContext {
            requested: last_requested,
            played: last_action,
            sticky_override: last_override,
        };
        let bytes = scalar_bytes(&self.inner.state, context);
        Ok(PyBytes::new(py, &bytes).unbind().into_any())
    }

    /// Rust-computed spatial/scalar feature bytes for this sim's current state.
    fn feature_bytes(
        &self,
        py: Python<'_>,
        last_action: u8,
        last_requested: u8,
        last_override: bool,
    ) -> PyResult<Py<PyAny>> {
        let context = ActionContext {
            requested: last_requested,
            played: last_action,
            sticky_override: last_override,
        };
        let bytes = feature_bytes(&self.inner.board, &self.inner.state, context);
        Ok(PyBytes::new(py, &bytes).unbind().into_any())
    }

    /// Run Gumbel search with a Python callback evaluator.
    #[pyo3(signature = (last_action, last_requested, last_override, callback, sims=16, action_frames=4, sticky_prob=0.25, seed=1, c_puct=1.5, max_depth=24))]
    fn gumbel_action_with_model(
        &self,
        py: Python<'_>,
        last_action: u8,
        last_requested: u8,
        last_override: bool,
        callback: Py<PyAny>,
        sims: usize,
        action_frames: u8,
        sticky_prob: f64,
        seed: u64,
        c_puct: f32,
        max_depth: usize,
    ) -> PyResult<Py<PyAny>> {
        struct PyEvaluator<'py> {
            py: Python<'py>,
            callback: Py<PyAny>,
        }
        impl Evaluator for PyEvaluator<'_> {
            fn evaluate(
                &mut self,
                sim: &Sim,
                context: ActionContext,
            ) -> Result<([f32; 5], f32), String> {
                let bytes = feature_bytes(&sim.board, &sim.state, context);
                let payload = PyBytes::new(self.py, &bytes);
                let result = self
                    .callback
                    .call1(self.py, (payload, context.played))
                    .map_err(|e| e.to_string())?;
                let extracted: Result<(Vec<f32>, f32), _> = result.extract(self.py);
                let (prior, value) = extracted.map_err(|e| e.to_string())?;
                if prior.len() != 5 {
                    return Err("evaluator must return five priors".into());
                }
                Ok(([prior[0], prior[1], prior[2], prior[3], prior[4]], value))
            }
        }
        let config = GumbelConfig {
            sims,
            action_frames,
            sticky_prob,
            seed,
            c_puct,
            max_depth,
        };
        let context = ActionContext {
            requested: last_requested,
            played: last_action,
            sticky_override: last_override,
        };
        let mut evaluator = PyEvaluator { py, callback };
        let result = gumbel_action(
            self.inner.board.clone(),
            &self.inner.state,
            context,
            &config,
            &mut evaluator,
        )
        .map_err(value_error)?;
        let value = serde_json::json!({
            "action": result.action,
            "visits": result.visits,
            "mean_values": result.mean_values,
            "simulations": result.simulations,
        });
        json_to_py(py, &value)
    }

    /// Run the heuristic Gumbel search prototype from this sim's current state.
    #[pyo3(signature = (last_action, sims=16, action_frames=4, sticky_prob=0.25, seed=1, c_puct=1.5, max_depth=24))]
    fn gumbel_action(
        &self,
        py: Python<'_>,
        last_action: u8,
        sims: usize,
        action_frames: u8,
        sticky_prob: f64,
        seed: u64,
        c_puct: f32,
        max_depth: usize,
    ) -> PyResult<Py<PyAny>> {
        let config = GumbelConfig {
            sims,
            action_frames,
            sticky_prob,
            seed,
            c_puct,
            max_depth,
        };
        let context = ActionContext {
            requested: last_action,
            played: last_action,
            sticky_override: false,
        };
        let result = py
            .detach(|| {
                let mut evaluator = HeuristicEvaluator::new(&self.inner.board);
                gumbel_action(
                    self.inner.board.clone(),
                    &self.inner.state,
                    context,
                    &config,
                    &mut evaluator,
                )
            })
            .map_err(value_error)?;
        let value = serde_json::json!({
            "action": result.action,
            "visits": result.visits,
            "mean_values": result.mean_values,
            "simulations": result.simulations,
        });
        json_to_py(py, &value)
    }
}

/// Batched simulator over one shared board.
#[pyclass]
struct PyBatchSim {
    inner: BatchSim,
}

#[pymethods]
impl PyBatchSim {
    #[new]
    fn new(board_json: &str, level: u8, count: usize) -> PyResult<Self> {
        let board = Arc::new(Board::from_json(board_json).map_err(value_error)?);
        let inner = BatchSim::new_copies(board, level, count).map_err(value_error)?;
        Ok(Self { inner })
    }

    fn len(&self) -> usize {
        self.inner.len()
    }

    fn step_batch(&mut self, actions: Vec<u8>, frames: u8) -> PyResult<Vec<u8>> {
        let results = self
            .inner
            .step_batch(&actions, frames)
            .map_err(value_error)?;
        Ok(results.iter().map(|r| u8::from(r.done)).collect())
    }

    fn lives(&self) -> Vec<u8> {
        self.inner.sims.iter().map(|sim| sim.state.lives).collect()
    }

    /// Time `steps` parallel batch steps with pseudo-random actions, returning seconds.
    fn bench_steps(
        &mut self,
        py: Python<'_>,
        steps: usize,
        frames: u8,
        seed: u64,
    ) -> PyResult<f64> {
        py.detach(|| {
            let began = std::time::Instant::now();
            let n = self.inner.len();
            let mut state = seed.max(1);
            for _ in 0..steps {
                let mut actions = Vec::with_capacity(n);
                for _ in 0..n {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    actions.push((state % 5) as u8);
                }
                self.inner.reset_done();
                self.inner
                    .step_batch(&actions, frames)
                    .map_err(value_error)?;
            }
            Ok(began.elapsed().as_secs_f64())
        })
    }
}

/// Standalone rollout/search engine that holds a board and evaluates candidates from state JSON.
#[pyclass]
struct PyRolloutEngine {
    board: Board,
}

#[pymethods]
impl PyRolloutEngine {
    #[new]
    fn new(board_json: &str) -> PyResult<Self> {
        let board = Board::from_json(board_json).map_err(value_error)?;
        Ok(Self { board })
    }

    fn board_json(&self) -> PyResult<String> {
        self.board.to_json().map_err(value_error)
    }

    #[pyo3(signature = (state_json, candidates, config_json=None))]
    fn evaluate_paths(
        &self,
        py: Python<'_>,
        state_json: &str,
        candidates: Vec<Vec<u16>>,
        config_json: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let state: State =
            serde_json::from_str(state_json).map_err(|e| value_error(e.to_string()))?;
        let config = parse_config(config_json)?;
        let scores = evaluate_tile_candidates(&self.board, &state, &candidates, &config);
        scores_to_py(py, &scores, config.risk_weight)
    }

    #[pyo3(signature = (state_json, candidates, config_json=None))]
    fn evaluate_actions(
        &self,
        py: Python<'_>,
        state_json: &str,
        candidates: Vec<Vec<u8>>,
        config_json: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let state: State =
            serde_json::from_str(state_json).map_err(|e| value_error(e.to_string()))?;
        let config = parse_config(config_json)?;
        let scores = evaluate_action_candidates(&self.board, &state, &candidates, &config);
        scores_to_py(py, &scores, config.risk_weight)
    }

    #[pyo3(signature = (state_json, path, config_json=None))]
    fn rollout_path(
        &self,
        py: Python<'_>,
        state_json: &str,
        path: Vec<u16>,
        config_json: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let state: State =
            serde_json::from_str(state_json).map_err(|e| value_error(e.to_string()))?;
        let config = parse_config(config_json)?;
        let outcome = rollout_tile_path(&self.board, &state, &path, &config, None);
        outcome_to_py(py, &outcome)
    }

    #[pyo3(signature = (state_json, actions, config_json=None))]
    fn rollout_actions(
        &self,
        py: Python<'_>,
        state_json: &str,
        actions: Vec<u8>,
        config_json: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let state: State =
            serde_json::from_str(state_json).map_err(|e| value_error(e.to_string()))?;
        let config = parse_config(config_json)?;
        let outcome = rollout_action_sequence(&self.board, &state, &actions, &config, None);
        outcome_to_py(py, &outcome)
    }
}

#[pymodule]
fn killscreen_sim(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySim>()?;
    module.add_class::<PyRolloutEngine>()?;
    module.add_class::<PyBatchSim>()?;
    Ok(())
}
