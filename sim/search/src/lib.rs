use std::cmp::Ordering;
use std::collections::VecDeque;

pub mod batch;
pub mod features;
pub mod gumbel;
pub mod rollout;

pub use batch::BatchSim;
pub use features::{
    feature_bytes, feature_dim, features, scalar_bytes, ActionContext, GRID_CHANNELS, SCALAR_DIM,
};
pub use gumbel::{gumbel_action, Evaluator, GumbelConfig, GumbelResult, HeuristicEvaluator};
pub use rollout::{
    best_candidate, evaluate_action_candidates, evaluate_tile_candidates, rollout_action_sequence,
    rollout_tile_path, CandidateScore, RolloutConfig, RolloutOutcome,
};

use killscreen_sim_core::{Action, Board, Event, GhostStatus, Sim, State, StepResult, Tile};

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

// Scoring weights are integers so ordering is exact and deterministic across runs.
const SURVIVAL_REWARD: i64 = 5;
const DOT_REWARD: i64 = 10;
const ENERGIZER_BONUS: i64 = 40;
const GHOST_EAT_REWARD: i64 = 200;
const DEATH_PENALTY: i64 = -1_000_000;
const CLEAR_BONUS: i64 = 1_000_000;
const PROGRESS_WEIGHT: i64 = 20;
const UNREACHABLE_DOT_PENALTY: i64 = 2_000;
const DANGER_RADIUS: i64 = 10;
const DANGER_WEIGHT: i64 = 12;
const FRIGHT_RADIUS: i64 = 6;
const FRIGHT_WEIGHT: i64 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Terminal {
    None,
    Death,
    Clear,
}

#[derive(Clone)]
struct Node {
    sim: Sim,
    actions: Vec<Action>,
    score: i64,
}

/// Return an action sequence for the next `horizon_frames`. The search is a deterministic beam
/// search over actions 0..=4, each held for `action_frames` frames (the final step is shortened
/// when the horizon is not a multiple of `action_frames`). Deaths and level clears end a branch;
/// the returned sequence is the best branch, one `Action` per decision step, up to the horizon.
pub fn plan(board: &Board, state: &State, config: &SearchConfig) -> Vec<Action> {
    if config.horizon_frames == 0 || config.beam_width == 0 || config.max_nodes <= 1 || state.done {
        return Vec::new();
    }
    let expected_tiles = board.width as usize * board.height as usize;
    if board.width == 0 || board.height == 0 || board.tiles.len() != expected_tiles {
        return Vec::new();
    }

    let action_frames = config.action_frames.max(1);
    let root = match Sim::from_state(board.clone(), state.clone()) {
        Ok(sim) => sim,
        Err(_) => return Vec::new(),
    };

    let dot_distances = nearest_dot_distances(board);
    let dots_active = state.dots_remaining > 0 && dot_distances.iter().any(Option::is_some);
    let root_score = score_state(board, &root.state, &dot_distances, dots_active);
    let mut beam = vec![Node {
        sim: root,
        actions: Vec::new(),
        score: root_score,
    }];
    let mut best_terminal: Option<(i64, Vec<Action>)> = None;

    let total_steps =
        ((config.horizon_frames as u64 + action_frames as u64 - 1) / action_frames as u64) as usize;
    // The root counts as one node so max_nodes is a hard cap on simulated states.
    let mut nodes_used: usize = 1;

    for depth in 0..total_steps {
        if beam.is_empty() {
            break;
        }
        let elapsed = depth as u64 * action_frames as u64;
        if elapsed >= config.horizon_frames as u64 {
            break;
        }
        let remaining = config.horizon_frames as u64 - elapsed;
        let frames = remaining.min(action_frames as u64) as u8;

        let mut candidates: Vec<Node> = Vec::new();
        'expand: for node in &beam {
            for action_byte in 0..=4u8 {
                if nodes_used >= config.max_nodes {
                    break 'expand;
                }
                let Some(action) = Action::from_u8(action_byte) else {
                    continue;
                };
                let mut child_sim = match Sim::from_state(board.clone(), node.sim.state.clone()) {
                    Ok(sim) => sim,
                    Err(_) => continue,
                };
                let result = child_sim.step(action, frames);
                nodes_used += 1;

                let (step_score, terminal) = evaluate_step(&node.sim, &child_sim, &result);
                let mut score = node.score.saturating_add(step_score);
                if terminal == Terminal::None {
                    score = score.saturating_add(score_state(
                        board,
                        &child_sim.state,
                        &dot_distances,
                        dots_active,
                    ));
                }

                let mut actions = node.actions.clone();
                actions.push(action);
                match terminal {
                    Terminal::None => candidates.push(Node {
                        sim: child_sim,
                        actions,
                        score,
                    }),
                    Terminal::Death | Terminal::Clear => {
                        update_best_terminal(&mut best_terminal, score, actions);
                    }
                }
            }
        }

        if candidates.is_empty() {
            break;
        }
        candidates.sort_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| compare_actions(&a.actions, &b.actions))
        });
        candidates.truncate(config.beam_width);
        beam = candidates;
    }

    let mut best: Option<(i64, Vec<Action>)> =
        beam.first().map(|node| (node.score, node.actions.clone()));
    if let Some((score, actions)) = best_terminal {
        let take = best.as_ref().map_or(true, |(best_score, best_actions)| {
            is_better_final(score, &actions, *best_score, best_actions)
        });
        if take {
            best = Some((score, actions));
        }
    }
    best.map(|(_, actions)| actions).unwrap_or_default()
}

fn update_best_terminal(best: &mut Option<(i64, Vec<Action>)>, score: i64, actions: Vec<Action>) {
    let take = match best {
        None => true,
        Some((best_score, best_actions)) => {
            is_better_final(score, &actions, *best_score, best_actions)
        }
    };
    if take {
        *best = Some((score, actions));
    }
}

/// Higher score wins; ties prefer the shorter plan, then lexicographically smaller actions.
fn is_better_final(
    score: i64,
    actions: &[Action],
    best_score: i64,
    best_actions: &[Action],
) -> bool {
    score
        .cmp(&best_score)
        .then_with(|| best_actions.len().cmp(&actions.len()))
        .then_with(|| compare_actions(actions, best_actions))
        == Ordering::Greater
}

fn compare_actions(a: &[Action], b: &[Action]) -> Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        let order = x.as_u8().cmp(&y.as_u8());
        if order != Ordering::Equal {
            return order;
        }
    }
    a.len().cmp(&b.len())
}

fn evaluate_step(parent: &Sim, child: &Sim, result: &StepResult) -> (i64, Terminal) {
    let mut dot_events = 0i64;
    let mut energizer_events = 0i64;
    let mut ghost_events = 0i64;
    let mut died_event = false;
    let mut cleared_event = false;
    for event in &result.events {
        match event {
            Event::DotEaten => dot_events += 1,
            Event::EnergizerEaten => energizer_events += 1,
            Event::GhostEaten { .. } => ghost_events += 1,
            Event::PacmanDied => died_event = true,
            Event::LevelCleared => cleared_event = true,
        }
    }

    let eaten_delta = child
        .state
        .dots_eaten
        .saturating_sub(parent.state.dots_eaten) as i64;
    let remaining_delta = parent
        .state
        .dots_remaining
        .saturating_sub(child.state.dots_remaining) as i64;
    let state_dots = eaten_delta.max(remaining_delta);
    let event_dots = dot_events + energizer_events;
    let dots = event_dots.max(state_dots);

    let mut reward = SURVIVAL_REWARD
        + dots * DOT_REWARD
        + energizer_events * ENERGIZER_BONUS
        + ghost_events * GHOST_EAT_REWARD;
    let score_delta = child.state.score.saturating_sub(parent.state.score) as i64;
    if score_delta > 0 {
        reward += score_delta;
    }

    let cleared = cleared_event
        || child.state.level > parent.state.level
        || (parent.state.dots_remaining > 0 && child.state.dots_remaining == 0);
    let died = died_event || child.state.lives < parent.state.lives;
    let terminal = if died {
        reward += DEATH_PENALTY;
        Terminal::Death
    } else if cleared {
        reward += CLEAR_BONUS;
        Terminal::Clear
    } else if result.done || child.state.done {
        reward += DEATH_PENALTY;
        Terminal::Death
    } else {
        Terminal::None
    };
    (reward, terminal)
}

fn score_state(
    board: &Board,
    state: &State,
    dot_distances: &[Option<u32>],
    dots_active: bool,
) -> i64 {
    let mut score = 0i64;
    let pacman_tile = tile_of_pixel(board, state.pacman.x, state.pacman.y);

    if dots_active {
        if let Some((col, row)) = pacman_tile {
            let index = row as usize * board.width as usize + col as usize;
            match dot_distances.get(index).copied().flatten() {
                Some(distance) => score -= distance as i64 * PROGRESS_WEIGHT,
                None => score -= UNREACHABLE_DOT_PENALTY,
            }
        }
    }

    if let Some((pac_col, pac_row)) = pacman_tile {
        for ghost in &state.ghosts {
            if ghost.status != GhostStatus::Alive {
                continue;
            }
            let Some((ghost_col, ghost_row)) = tile_of_pixel(board, ghost.x, ghost.y) else {
                continue;
            };
            let distance = (pac_col as i64 - ghost_col as i64).abs()
                + (pac_row as i64 - ghost_row as i64).abs();
            if ghost.frightened {
                if distance < FRIGHT_RADIUS {
                    let closeness = FRIGHT_RADIUS - distance;
                    score += closeness * closeness * FRIGHT_WEIGHT;
                }
            } else if distance < DANGER_RADIUS {
                let closeness = DANGER_RADIUS - distance;
                score -= closeness * closeness * DANGER_WEIGHT;
            }
        }
    }
    score
}

fn tile_of_pixel(board: &Board, x: u16, y: u16) -> Option<(u16, u16)> {
    let (mut col, row) = board.tile_at_pixel(x, y);
    if row < 0 || row as u16 >= board.height {
        return None;
    }
    if col < 0 || col as u16 >= board.width {
        let tunnel = board.tunnel.as_ref()?;
        if row as u16 != tunnel.row {
            return None;
        }
        if col < 0 {
            col = tunnel.right_col as i16;
        } else {
            col = tunnel.left_col as i16;
        }
    }
    if col < 0 || row < 0 || col as u16 >= board.width || row as u16 >= board.height {
        return None;
    }
    Some((col as u16, row as u16))
}

fn passable(tile: Tile) -> bool {
    matches!(tile, Tile::Floor | Tile::Dot | Tile::Energizer)
}

/// Multi-source BFS from every dot and energizer on the board. Distances are tile steps through
/// walkable tiles (floor, dots, energizers), with tunnel wrap on the tunnel row.
fn nearest_dot_distances(board: &Board) -> Vec<Option<u32>> {
    let width = board.width as usize;
    let height = board.height as usize;
    let mut distances = vec![None; width * height];
    if width == 0 || height == 0 || board.tiles.len() != width * height {
        return distances;
    }
    let mut queue = VecDeque::new();
    for row in 0..height {
        for col in 0..width {
            let index = row * width + col;
            if matches!(board.tiles[index], Tile::Dot | Tile::Energizer) {
                distances[index] = Some(0);
                queue.push_back((col, row));
            }
        }
    }
    const DIRS: [(i32, i32); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];
    while let Some((col, row)) = queue.pop_front() {
        let index = row * width + col;
        let distance = match distances[index] {
            Some(distance) => distance,
            None => continue,
        };
        for (dc, dr) in DIRS {
            let Some((next_col, next_row)) = neighbor(board, col, row, dc, dr) else {
                continue;
            };
            let next_index = next_row * width + next_col;
            if distances[next_index].is_some() {
                continue;
            }
            let tile = board.tiles[next_index];
            if !passable(tile) {
                continue;
            }
            distances[next_index] = Some(distance + 1);
            queue.push_back((next_col, next_row));
        }
    }
    distances
}

fn neighbor(board: &Board, col: usize, row: usize, dc: i32, dr: i32) -> Option<(usize, usize)> {
    let width = board.width as i32;
    let height = board.height as i32;
    let mut next_col = col as i32 + dc;
    let next_row = row as i32 + dr;
    if next_row < 0 || next_row >= height {
        return None;
    }
    if let Some(tunnel) = board.tunnel.as_ref() {
        if next_row as u16 == tunnel.row {
            if dc < 0 && col as u16 == tunnel.left_col {
                next_col = tunnel.right_col as i32;
            } else if dc > 0 && col as u16 == tunnel.right_col {
                next_col = tunnel.left_col as i32;
            } else if next_col < 0 {
                next_col = tunnel.right_col as i32;
            } else if next_col >= width {
                next_col = tunnel.left_col as i32;
            }
        }
    }
    if next_col < 0 || next_col >= width {
        return None;
    }
    Some((next_col as usize, next_row as usize))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use killscreen_sim_core::{Direction, GhostHouse, GhostState, PacmanState, Tunnel};

    pub(crate) fn synthetic_board() -> Board {
        // 7x5 synthetic board. '#' wall, '.' dot, ' ' floor, 'E' energizer, 'T' tunnel row.
        // Row 2 wraps left/right through the tunnel.
        let rows = ["#######", "#..#..#", "T     T", "#.#.#.#", "#.....#"];
        let mut tiles = Vec::new();
        for row in rows {
            for ch in row.chars() {
                tiles.push(match ch {
                    '#' => Tile::Wall,
                    '.' => Tile::Dot,
                    'E' => Tile::Energizer,
                    _ => Tile::Floor,
                });
            }
        }
        Board {
            width: 7,
            height: 5,
            tiles,
            tile_x_offset: 0,
            tile_y_offset: 0,
            pacman_start: [8, 16],
            ghost_starts: [[8, 8], [24, 16], [40, 8], [48, 32]],
            ghost_house: GhostHouse {
                door: [3, 1],
                exit: [3, 0],
                min: [2, 1],
                max: [4, 2],
            },
            tunnel: Some(Tunnel {
                row: 2,
                left_col: 0,
                right_col: 6,
                offscreen_pixels: 8,
            }),
            no_up_tiles: Vec::new(),
            scatter_targets: [[0, 0], [6, 0], [6, 4], [0, 4]],
            random_directions: None,
            kill_screen_tiles: None,
        }
    }

    pub(crate) fn synthetic_state(board: &Board) -> State {
        let dots = board
            .tiles
            .iter()
            .filter(|t| matches!(t, Tile::Dot | Tile::Energizer))
            .count() as u16;
        State {
            level: 0,
            lives: 3,
            dots_remaining: dots,
            pacman: PacmanState {
                x: board.pacman_start[0],
                y: board.pacman_start[1],
                dir: Some(Direction::Left),
                desired: None,
                ..Default::default()
            },
            ghosts: std::array::from_fn(|i| GhostState {
                x: board.ghost_starts[i][0],
                y: board.ghost_starts[i][1],
                dir: Direction::Left,
                status: GhostStatus::Alive,
                frightened: false,
                ..Default::default()
            }),
            ..State::default()
        }
    }

    #[test]
    fn bfs_finds_nearest_dot_and_uses_tunnel() {
        let board = synthetic_board();
        let distances = nearest_dot_distances(&board);
        // Pac-Man start at pixel (8,16) -> tile (1,2) on the tunnel row; nearest dot at (1,1).
        let start = 2 * board.width as usize + 1;
        assert_eq!(distances[start], Some(1));
        // Tile (0,2) reaches the dot at (1,1) in two steps, and wraps through the tunnel.
        let left_tunnel = 2 * board.width as usize;
        assert_eq!(distances[left_tunnel], Some(2));
        assert_eq!(neighbor(&board, 0, 2, -1, 0), Some((6, 2)));
        assert_eq!(neighbor(&board, 6, 2, 1, 0), Some((0, 2)));
        // Walls have no dot distance.
        assert_eq!(distances[0], None);
    }

    #[test]
    fn plan_returns_bounded_deterministic_action_sequence() {
        let board = synthetic_board();
        let state = synthetic_state(&board);
        let config = SearchConfig {
            horizon_frames: 12,
            beam_width: 4,
            action_frames: 4,
            max_nodes: 200,
        };
        let first = plan(&board, &state, &config);
        let second = plan(&board, &state, &config);
        assert_eq!(first, second);
        assert_eq!(first.len(), 3);
        for action in &first {
            assert!(action.as_u8() <= 4);
        }
    }

    #[test]
    fn plan_shortens_final_step_and_handles_small_limits() {
        let board = synthetic_board();
        let state = synthetic_state(&board);
        let config = SearchConfig {
            horizon_frames: 10,
            beam_width: 3,
            action_frames: 4,
            max_nodes: 100,
        };
        let actions = plan(&board, &state, &config);
        assert_eq!(actions.len(), 3);

        assert!(plan(
            &board,
            &state,
            &SearchConfig {
                horizon_frames: 0,
                ..config.clone()
            }
        )
        .is_empty());
        assert!(plan(
            &board,
            &state,
            &SearchConfig {
                beam_width: 0,
                ..config.clone()
            }
        )
        .is_empty());
        assert!(plan(
            &board,
            &state,
            &SearchConfig {
                max_nodes: 1,
                ..config.clone()
            }
        )
        .is_empty());

        let mut done_state = state.clone();
        done_state.done = true;
        assert!(plan(&board, &done_state, &config).is_empty());
    }

    #[test]
    fn plan_respects_max_nodes_and_action_frames_zero() {
        let board = synthetic_board();
        let state = synthetic_state(&board);
        let tight = SearchConfig {
            horizon_frames: 40,
            beam_width: 8,
            action_frames: 4,
            max_nodes: 7,
        };
        let actions = plan(&board, &state, &tight);
        // Root plus 6 expansions: only the first depth can be expanded (5 actions), then one
        // action at the next depth, so the best branch is still bounded by the horizon.
        assert!(!actions.is_empty());
        assert!(actions.len() <= 10);

        let zero_frames = SearchConfig {
            horizon_frames: 4,
            beam_width: 2,
            action_frames: 0,
            max_nodes: 100,
        };
        assert_eq!(plan(&board, &state, &zero_frames).len(), 4);
    }

    #[test]
    fn terminal_classification_handles_death_and_clear() {
        let board = synthetic_board();
        let state = synthetic_state(&board);
        let parent = Sim::from_state(board.clone(), state.clone()).unwrap();

        let mut dead_state = state.clone();
        dead_state.lives = 2;
        let dead_child = Sim::from_state(board.clone(), dead_state).unwrap();
        let died = StepResult {
            events: vec![Event::PacmanDied],
            done: false,
        };
        let (score, terminal) = evaluate_step(&parent, &dead_child, &died);
        assert_eq!(terminal, Terminal::Death);
        assert!(score < 0);

        let mut cleared_state = state.clone();
        cleared_state.dots_remaining = 0;
        let cleared_child = Sim::from_state(board.clone(), cleared_state).unwrap();
        let cleared = StepResult {
            events: vec![Event::LevelCleared],
            done: true,
        };
        let (score, terminal) = evaluate_step(&parent, &cleared_child, &cleared);
        assert_eq!(terminal, Terminal::Clear);
        assert!(score > 0);
    }

    #[test]
    fn scoring_prefers_far_from_dangerous_ghost() {
        let board = synthetic_board();
        let state = synthetic_state(&board);
        let distances = nearest_dot_distances(&board);
        let safe = score_state(&board, &state, &distances, true);

        let mut near = state.clone();
        near.ghosts[0].x = state.pacman.x;
        near.ghosts[0].y = state.pacman.y;
        let dangerous = score_state(&board, &near, &distances, true);
        assert!(safe > dangerous);

        let mut frightened = near.clone();
        frightened.ghosts[0].frightened = true;
        let edible = score_state(&board, &frightened, &distances, true);
        assert!(edible > dangerous);
    }
    #[test]
    fn gumbel_prototype_is_deterministic_and_respects_sims() {
        let board = std::sync::Arc::new(synthetic_board());
        let state = synthetic_state(&board);
        let config = GumbelConfig {
            sims: 8,
            action_frames: 4,
            sticky_prob: 0.25,
            seed: 7,
            c_puct: 1.5,
            max_depth: 8,
        };
        let context = ActionContext::default();
        let mut first_eval = HeuristicEvaluator::new(&board);
        let first =
            gumbel_action(board.clone(), &state, context, &config, &mut first_eval).unwrap();
        let mut second_eval = HeuristicEvaluator::new(&board);
        let second = gumbel_action(board, &state, context, &config, &mut second_eval).unwrap();
        assert_eq!(first.action, second.action);
        assert_eq!(first.visits, second.visits);
        assert_eq!(first.simulations, 8);
        assert!(first.action <= 4);
    }

    #[test]
    fn batch_sim_steps_all_copies_on_one_board() {
        let board = std::sync::Arc::new(synthetic_board());
        let mut batch = BatchSim::new_copies(board, 1, 4).unwrap();
        let results = batch.step_batch(&[3, 3, 3, 3], 4).unwrap();
        assert_eq!(results.len(), 4);
        batch.reset_done();
        assert!(batch.sims.iter().all(|sim| sim.state.lives > 0));
    }
}
