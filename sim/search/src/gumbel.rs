//! Gumbel/sequential-halving search prototype with explicit sticky-action chance nodes.

use std::sync::Arc;

use killscreen_sim_core::{Action, Board, Event, Sim, State};

use crate::features::ActionContext;

/// Evaluator for a non-terminal state. Returns priors over requested actions 0..=4 and a
/// value in [-1, 1] from Pac-Man's point of view.
pub trait Evaluator {
    fn evaluate(&mut self, sim: &Sim, context: ActionContext) -> Result<([f32; 5], f32), String>;
}

#[derive(Clone, Debug)]
pub struct GumbelConfig {
    pub sims: usize,
    pub action_frames: u8,
    pub sticky_prob: f64,
    pub seed: u64,
    pub c_puct: f32,
    pub max_depth: usize,
}

impl Default for GumbelConfig {
    fn default() -> Self {
        Self {
            sims: 16,
            action_frames: 4,
            sticky_prob: 0.25,
            seed: 1,
            c_puct: 1.5,
            max_depth: 24,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GumbelResult {
    pub action: u8,
    pub visits: [u32; 5],
    pub mean_values: [f32; 5],
    pub simulations: usize,
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn gumbel(&mut self) -> f32 {
        let u = self.uniform().clamp(1e-12, 1.0 - 1e-12);
        -((-u.ln()).ln()) as f32
    }
}

/// A simple state heuristic for search-mechanics tests, not the final learned evaluator.
pub struct HeuristicEvaluator {
    total_dots: u16,
}

impl HeuristicEvaluator {
    pub fn new(board: &Board) -> Self {
        let total_dots = board
            .tiles
            .iter()
            .filter(|tile| {
                matches!(
                    tile,
                    killscreen_sim_core::Tile::Dot | killscreen_sim_core::Tile::Energizer
                )
            })
            .count() as u16;
        Self { total_dots }
    }
}

impl Evaluator for HeuristicEvaluator {
    fn evaluate(&mut self, sim: &Sim, _context: ActionContext) -> Result<([f32; 5], f32), String> {
        let state = &sim.state;
        let progress = if self.total_dots == 0 {
            0.0
        } else {
            1.0 - state.dots_remaining as f32 / self.total_dots as f32
        };
        let mut nearest = 1000.0f32;
        for ghost in &state.ghosts {
            if ghost.status != killscreen_sim_core::GhostStatus::Alive || ghost.frightened {
                continue;
            }
            let dx = (ghost.x as i32 - state.pacman.x as i32).abs() as f32;
            let dy = (ghost.y as i32 - state.pacman.y as i32).abs() as f32;
            nearest = nearest.min(dx + dy);
        }
        let safety = (nearest / 160.0).clamp(0.0, 1.0);
        let value = (0.55 * progress + 0.35 * safety - 0.1).clamp(-1.0, 1.0);
        Ok(([0.2; 5], value))
    }
}

struct Node {
    sim: Sim,
    context: ActionContext,
    prior: [f32; 5],
    value: f32,
    visits: u32,
    action_visits: [u32; 5],
    action_value_sum: [f32; 5],
    children: Vec<(u8, u8, Box<Node>)>,
    /// Pac-Man died or cleared the board on the way here.
    terminal: bool,
}

impl Node {
    fn new(sim: Sim, context: ActionContext, prior: [f32; 5], value: f32) -> Self {
        Self {
            sim,
            context,
            prior,
            value,
            visits: 0,
            action_visits: [0; 5],
            action_value_sum: [0.0; 5],
            children: Vec::new(),
            terminal: false,
        }
    }

    fn action_value(&self, action: usize) -> f32 {
        if self.action_visits[action] == 0 {
            0.0
        } else {
            self.action_value_sum[action] / self.action_visits[action] as f32
        }
    }

    fn puct_action(&self, c_puct: f32) -> usize {
        let parent = self.visits.max(1) as f32;
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for action in 0..5 {
            let prior = self.prior[action].max(1e-6);
            let exploration = c_puct * parent.sqrt() / (1.0 + self.action_visits[action] as f32);
            let score = self.action_value(action) + exploration * prior;
            if score > best_score {
                best_score = score;
                best = action;
            }
        }
        best
    }
}

fn played_action(requested: u8, last_action: u8, sticky_prob: f64, rng: &mut Rng) -> u8 {
    if requested == last_action || rng.uniform() >= sticky_prob {
        requested
    } else {
        last_action
    }
}

fn step_terminal(result: &killscreen_sim_core::StepResult) -> Option<f32> {
    let mut died = false;
    let mut cleared = false;
    for event in &result.events {
        match event {
            Event::PacmanDied => died = true,
            Event::LevelCleared => cleared = true,
            _ => {}
        }
    }
    if cleared {
        Some(1.0)
    } else if died {
        Some(-1.0)
    } else {
        None
    }
}

fn get_or_create_child<'a>(
    node: &'a mut Node,
    requested: u8,
    played: u8,
    action_frames: u8,
    evaluator: &mut dyn Evaluator,
) -> Result<&'a mut Node, String> {
    if let Some(index) = node
        .children
        .iter()
        .position(|(req, play, _)| *req == requested && *play == played)
    {
        return Ok(&mut node.children[index].2);
    }
    let mut child_sim = Sim::from_shared(node.sim.board.clone(), node.sim.state.clone())?;
    let action = Action::from_u8(played).ok_or_else(|| format!("bad action {played}"))?;
    let result = child_sim.step(action, action_frames);
    if let Some(value) = step_terminal(&result) {
        // Terminal transitions are stored as a leaf with the terminal value.
        let context = ActionContext {
            requested,
            played,
            sticky_override: requested != played,
        };
        let mut leaf = Node::new(child_sim, context, [0.2; 5], value);
        leaf.visits = 1;
        leaf.terminal = true;
        node.children.push((requested, played, Box::new(leaf)));
        let index = node.children.len() - 1;
        return Ok(&mut node.children[index].2);
    }
    let context = ActionContext {
        requested,
        played,
        sticky_override: requested != played,
    };
    let (prior, value) = evaluator.evaluate(&child_sim, context)?;
    let mut leaf = Node::new(child_sim, context, prior, value);
    leaf.visits = 1;
    node.children.push((requested, played, Box::new(leaf)));
    let index = node.children.len() - 1;
    Ok(&mut node.children[index].2)
}

fn simulate(
    node: &mut Node,
    requested_at_root: Option<u8>,
    config: &GumbelConfig,
    rng: &mut Rng,
    evaluator: &mut dyn Evaluator,
) -> Result<f32, String> {
    let mut path: Vec<(usize, u8)> = Vec::new();
    let mut current: &mut Node = &mut *node;
    let mut depth = 0usize;
    let value;
    loop {
        let requested = if depth == 0 {
            if let Some(action) = requested_at_root {
                action
            } else {
                current.puct_action(config.c_puct) as u8
            }
        } else {
            current.puct_action(config.c_puct) as u8
        };
        let played = played_action(requested, current.context.played, config.sticky_prob, rng);
        let was_existing = current
            .children
            .iter()
            .any(|(req, play, _)| *req == requested && *play == played);
        let child =
            get_or_create_child(current, requested, played, config.action_frames, evaluator)?;
        if !was_existing {
            value = child.value;
            path.push((requested as usize, played));
            break;
        }
        if child.visits == 0 || child.terminal {
            value = child.value;
            path.push((requested as usize, played));
            break;
        }
        if depth + 1 >= config.max_depth {
            value = child.value;
            path.push((requested as usize, played));
            break;
        }
        path.push((requested as usize, played));
        current = child;
        depth += 1;
    }
    // Re-walk from the root to back up along the selected path.
    let mut backup: &mut Node = &mut *node;
    for (index, (action, played)) in path.iter().enumerate() {
        backup.visits += 1;
        backup.action_visits[*action] += 1;
        backup.action_value_sum[*action] += value;
        let previous_visits = backup.visits - 1;
        backup.value = (backup.value * previous_visits as f32 + value) / backup.visits as f32;
        if index + 1 < path.len() {
            let child_index = backup
                .children
                .iter()
                .position(|(req, play, _)| *req == *action as u8 && *play == *played)
                .ok_or_else(|| "missing search child".to_string())?;
            backup = &mut backup.children[child_index].2;
        }
    }
    Ok(value)
}

/// Run root sequential-halving Gumbel search and return the chosen requested action.
pub fn gumbel_action(
    board: Arc<Board>,
    state: &State,
    context: ActionContext,
    config: &GumbelConfig,
    evaluator: &mut dyn Evaluator,
) -> Result<GumbelResult, String> {
    if config.sims == 0 || state.done {
        return Ok(GumbelResult {
            action: 0,
            visits: [0; 5],
            mean_values: [0.0; 5],
            simulations: 0,
        });
    }
    let sim = Sim::from_shared(board, state.clone())?;
    let (prior, value) = evaluator.evaluate(&sim, context)?;
    let mut root = Node::new(sim, context, prior, value);
    let mut rng = Rng(config.seed.max(1));
    let gumbel: [f32; 5] = std::array::from_fn(|_| rng.gumbel());
    let mut remaining: Vec<usize> = (0..5).collect();
    let mut used = 0usize;
    while !remaining.is_empty() && used < config.sims {
        let left = config.sims - used;
        let per_action = (left / remaining.len()).max(1);
        for &action in &remaining {
            let runs = per_action.min(config.sims - used);
            for _ in 0..runs {
                simulate(&mut root, Some(action as u8), config, &mut rng, evaluator)?;
                used += 1;
            }
        }
        if remaining.len() == 1 {
            break;
        }
        let max_visits = root.action_visits.iter().copied().max().unwrap_or(0) as f32;
        remaining.sort_by(|&a, &b| {
            let score = |action: usize| {
                let logit = root.prior[action].max(1e-6).ln();
                let q = root.action_value(action);
                let sigma = (50.0 + max_visits) * q;
                gumbel[action] + logit + sigma
            };
            score(b)
                .partial_cmp(&score(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let keep = (remaining.len() + 1) / 2;
        remaining.truncate(keep);
    }
    let action = remaining.first().copied().unwrap_or(0);
    let mut visits = [0u32; 5];
    let mut mean_values = [0.0f32; 5];
    for i in 0..5 {
        visits[i] = root.action_visits[i];
        mean_values[i] = root.action_value(i);
    }
    Ok(GumbelResult {
        action: action as u8,
        visits,
        mean_values,
        simulations: used,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{synthetic_board, synthetic_state};

    fn root() -> Node {
        let board = Arc::new(synthetic_board());
        let state = synthetic_state(&board);
        let sim = Sim::from_shared(board, state).unwrap();
        Node::new(sim, ActionContext::default(), [0.2; 5], 0.0)
    }

    #[test]
    fn a_likely_action_not_tried_yet_beats_one_tried_often() {
        let mut node = root();
        node.prior = [0.05, 0.6, 0.25, 0.05, 0.05];
        node.visits = 100;
        node.action_visits[1] = 90;
        node.action_value_sum[1] = 9.0;
        assert_eq!(node.puct_action(1.5), 2);
    }

    #[test]
    fn between_equal_priors_and_visits_the_better_value_wins() {
        let mut node = root();
        node.visits = 50;
        node.action_visits = [10; 5];
        node.action_value_sum = [1.0, 1.0, 1.0, 4.0, 1.0];
        assert_eq!(node.puct_action(1.5), 3);
    }

    #[test]
    fn a_search_does_not_play_on_after_the_game_ends() {
        struct NoCalls;
        impl Evaluator for NoCalls {
            fn evaluate(&mut self, _: &Sim, _: ActionContext) -> Result<([f32; 5], f32), String> {
                Err("played on".into())
            }
        }
        let mut node = root();
        node.sim = Sim::new(synthetic_board(), 21).unwrap();
        let (x, y) = (node.sim.state.pacman.x, node.sim.state.pacman.y);
        let ghost = &mut node.sim.state.ghosts[0];
        (ghost.x, ghost.y, ghost.in_house) = (x, y, false);
        let config = GumbelConfig {
            sticky_prob: 0.0,
            ..GumbelConfig::default()
        };
        for _ in 0..2 {
            let value = simulate(&mut node, Some(0), &config, &mut Rng(1), &mut NoCalls);
            assert_eq!(value, Ok(-1.0));
        }
    }
}
