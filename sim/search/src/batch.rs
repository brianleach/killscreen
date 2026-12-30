//! Batched simulation over a shared board, parallelized with rayon.

use std::sync::Arc;

use killscreen_sim_core::{Action, Board, Sim, State, StepResult};
use rayon::prelude::*;

/// A set of independent simulations that share one immutable board.
#[derive(Clone)]
pub struct BatchSim {
    pub board: Arc<Board>,
    pub sims: Vec<Sim>,
    pub initial: Option<State>,
}

impl BatchSim {
    pub fn from_states(board: Arc<Board>, states: Vec<State>) -> Result<Self, String> {
        let initial = states.first().cloned();
        let sims = states
            .into_iter()
            .map(|state| Sim::from_shared(board.clone(), state))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            board,
            sims,
            initial,
        })
    }

    pub fn new_copies(board: Arc<Board>, display_level: u8, count: usize) -> Result<Self, String> {
        let first = Sim::new((*board).clone(), display_level)?;
        Ok(Self {
            board,
            initial: Some(first.state.clone()),
            sims: (0..count).map(|_| first.clone()).collect(),
        })
    }

    /// Reset any finished sims back to the initial state.
    pub fn reset_done(&mut self) {
        if let Some(initial) = &self.initial {
            self.sims.par_iter_mut().for_each(|sim| {
                if sim.state.done || sim.state.lives == 0 {
                    let _ = sim.reset_state(initial);
                }
            });
        }
    }

    pub fn len(&self) -> usize {
        self.sims.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sims.is_empty()
    }

    /// Step every sim with its own action. The action list must match the sim count.
    pub fn step_batch(&mut self, actions: &[u8], frames: u8) -> Result<Vec<StepResult>, String> {
        if actions.len() != self.sims.len() {
            return Err("actions length does not match sim count".into());
        }
        self.sims
            .par_iter_mut()
            .zip(actions.par_iter())
            .map(|(sim, byte)| {
                let action = Action::from_u8(*byte).ok_or_else(|| format!("bad action {byte}"))?;
                Ok(sim.step(action, frames))
            })
            .collect()
    }
}
