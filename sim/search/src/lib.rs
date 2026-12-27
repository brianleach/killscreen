use killscreen_sim_core::{Action, Board, State};

/// Search settings for one decision from a state.
#[derive(Clone, Debug)]
pub struct SearchConfig {
    pub horizon_frames: u32,
    pub beam_width: usize,
    pub action_frames: u8,
    pub max_nodes: usize,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            horizon_frames: 120,
            beam_width: 32,
            action_frames: 4,
            max_nodes: 10_000,
        }
    }
}

/// Return an action sequence for the next `horizon_frames`. The search agent replaces this
/// stub with a beam/MCTS recovery planner using the core simulator.
pub fn plan(_board: &Board, _state: &State, _config: &SearchConfig) -> Vec<Action> {
    Vec::new()
}
