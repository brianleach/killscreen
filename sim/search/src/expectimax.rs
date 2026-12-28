//! One-step expectimax action selection with a beam-search continuation value.
//!
//! At a live decision, the current action may be replaced by the previous action with
//! probability `sticky_prob`.  The value after each *actual* action is estimated by a
//! deterministic beam search over future actions using the exact simulator and a
//! dot-progress / ghost-danger heuristic.  Intended actions are then scored with their
//! sticky mixture, optionally with a risk weight on the worse sticky outcome.

use std::collections::VecDeque;

use killscreen_sim_core::{Action, Board, Event, GhostStatus, Sim, State, Tile};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ExpectimaxConfig {
    /// Decision steps in the beam-search continuation.
    pub horizon_steps: usize,
    /// Frames per decision step.
    pub action_frames: u8,
    /// Probability that the previous action repeats instead of the intended action.
    pub sticky_prob: f64,
    /// Weight of the worse sticky outcome (0 = expected value, 1 = worst case).
    pub chance_risk_weight: f64,
    /// Beam width of each continuation search.
    pub beam_width: usize,
    /// Penalty for a death inside the continuation search.
    pub death_penalty: f64,
    /// Bonus for a level clear inside the continuation search.
    pub clear_bonus: f64,
    /// Small reward per decision step survived (prefers later deaths).
    pub survival_reward: f64,
    /// Reward per dot or energizer eaten.
    pub dot_reward: f64,
    /// Extra reward for an energizer.
    pub energizer_bonus: f64,
    /// Reward for eating a ghost.
    pub ghost_eat_reward: f64,
    /// Weight of distance to the nearest remaining dot in the leaf heuristic.
    pub progress_weight: f64,
    /// Cap on the dot-distance penalty.
    pub progress_cap: f64,
    /// Weight of nearby dangerous ghosts in the leaf heuristic.
    pub danger_weight: f64,
    /// Manhattan tile radius for the ghost-danger heuristic.
    pub danger_radius: f64,
    /// Weight of nearby frightened ghosts in the leaf heuristic.
    pub fright_weight: f64,
    /// Radius for the frightened-ghost bonus.
    pub fright_radius: f64,
    /// Action held before the current decision.
    pub last_action: u8,
    /// Worker threads for evaluating the five actual actions.
    pub threads: usize,
}

impl Default for ExpectimaxConfig {
    fn default() -> Self {
        Self {
            horizon_steps: 20,
            action_frames: 4,
            sticky_prob: 0.25,
            chance_risk_weight: 0.25,
            beam_width: 24,
            death_penalty: 1000.0,
            clear_bonus: 500.0,
            survival_reward: 1.0,
            dot_reward: 10.0,
            energizer_bonus: 40.0,
            ghost_eat_reward: 200.0,
            progress_weight: 1.0,
            progress_cap: 30.0,
            danger_weight: 1.0,
            danger_radius: 8.0,
            fright_weight: 0.5,
            fright_radius: 6.0,
            last_action: 0,
            threads: 1,
        }
    }
}

impl ExpectimaxConfig {
    fn normalized(&self) -> Self {
        let mut config = self.clone();
        config.horizon_steps = config.horizon_steps.max(1);
        config.action_frames = config.action_frames.max(1);
        config.sticky_prob = config.sticky_prob.clamp(0.0, 1.0);
        config.chance_risk_weight = config.chance_risk_weight.clamp(0.0, 1.0);
        config.beam_width = config.beam_width.max(1);
        config.progress_cap = config.progress_cap.max(0.0);
        config.danger_radius = config.danger_radius.max(0.0);
        config.fright_radius = config.fright_radius.max(0.0);
        if config.last_action > 4 {
            config.last_action = 0;
        }
        config.threads = config.threads.max(1);
        config
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExpectimaxChoice {
    pub action: u8,
    pub values: [f64; 5],
    pub q_values: [f64; 5],
}

fn passable(tile: Tile) -> bool {
    matches!(tile, Tile::Floor | Tile::Dot | Tile::Energizer)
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

fn tile_coords(board: &Board, x: u16, y: u16) -> Option<(i32, i32)> {
    let (col_i, row_i) = board.tile_at_pixel(x, y);
    let mut col = col_i as i32;
    let row = row_i as i32;
    let width = board.width as i32;
    if row < 0 || row >= board.height as i32 {
        return None;
    }
    if col < 0 || col >= width {
        let tunnel = board.tunnel.as_ref()?;
        if row as u16 != tunnel.row {
            return None;
        }
        if col < 0 {
            col = tunnel.right_col as i32;
        } else {
            col = tunnel.left_col as i32;
        }
    }
    Some((col, row))
}

fn dot_present(board: &Board, state: &State, index: usize) -> bool {
    if !matches!(board.tiles[index], Tile::Dot | Tile::Energizer) {
        return false;
    }
    let byte = index / 8;
    if byte < state.eaten_mask.len() {
        (state.eaten_mask[byte] >> (index % 8)) & 1 == 0
    } else {
        true
    }
}

struct Adjacency {
    width: usize,
    height: usize,
    neighbors: Vec<Vec<u16>>,
}

impl Adjacency {
    fn new(board: &Board) -> Self {
        let width = board.width as usize;
        let height = board.height as usize;
        let mut neighbors = vec![Vec::new(); width * height];
        for row in 0..height {
            for col in 0..width {
                let index = row * width + col;
                if !passable(board.tiles[index]) {
                    continue;
                }
                for (dc, dr) in [(0i32, -1i32), (0, 1), (-1, 0), (1, 0)] {
                    let Some((nc, nr)) = neighbor(board, col, row, dc, dr) else {
                        continue;
                    };
                    let next = nr * width + nc;
                    if passable(board.tiles[next]) {
                        neighbors[index].push(next as u16);
                    }
                }
            }
        }
        Self {
            width,
            height,
            neighbors,
        }
    }
}

struct NearestDotScratch {
    seen: Vec<u32>,
    queue: VecDeque<u16>,
    generation: u32,
}

impl NearestDotScratch {
    fn new(total: usize) -> Self {
        Self {
            seen: vec![0; total],
            queue: VecDeque::with_capacity(total),
            generation: 0,
        }
    }

    fn nearest(&mut self, board: &Board, state: &State, adjacency: &Adjacency) -> Option<u32> {
        let (col, row) = tile_coords(board, state.pacman.x, state.pacman.y)?;
        let width = adjacency.width;
        let height = adjacency.height;
        if col < 0 || row < 0 || col as usize >= width || row as usize >= height {
            return None;
        }
        let start = row as usize * width + col as usize;
        if dot_present(board, state, start) {
            return Some(0);
        }
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.seen.fill(0);
            self.generation = 1;
        }
        let generation = self.generation;
        self.queue.clear();
        self.seen[start] = generation;
        self.queue.push_back(start as u16);
        let mut depth = 0u32;
        while !self.queue.is_empty() {
            depth += 1;
            for _ in 0..self.queue.len() {
                let at = self.queue.pop_front().unwrap() as usize;
                for &next in &adjacency.neighbors[at] {
                    let next = next as usize;
                    if self.seen[next] == generation {
                        continue;
                    }
                    self.seen[next] = generation;
                    if dot_present(board, state, next) {
                        return Some(depth);
                    }
                    self.queue.push_back(next as u16);
                }
            }
        }
        None
    }
}

fn heuristic(
    board: &Board,
    state: &State,
    config: &ExpectimaxConfig,
    adjacency: &Adjacency,
    scratch: &mut NearestDotScratch,
) -> f64 {
    let mut value = 0.0;
    if state.dots_remaining > 0 {
        match scratch.nearest(board, state, adjacency) {
            Some(distance) => {
                value -= config.progress_weight * (distance as f64).min(config.progress_cap);
            }
            None => value -= 100.0,
        }
    }
    let Some((pac_col, pac_row)) = tile_coords(board, state.pacman.x, state.pacman.y) else {
        return value;
    };
    for ghost in &state.ghosts {
        if ghost.status != GhostStatus::Alive || ghost.in_house {
            continue;
        }
        let Some((ghost_col, ghost_row)) = tile_coords(board, ghost.x, ghost.y) else {
            continue;
        };
        let gap = (pac_col - ghost_col).abs() + (pac_row - ghost_row).abs();
        if ghost.frightened {
            if (gap as f64) < config.fright_radius {
                let closeness = config.fright_radius - gap as f64;
                value += config.fright_weight * closeness * closeness;
            }
        } else if (gap as f64) < config.danger_radius {
            let closeness = config.danger_radius - gap as f64;
            value -= config.danger_weight * closeness * closeness;
        }
    }
    value
}

struct StepScore {
    reward: f64,
    died: bool,
    cleared: bool,
}

fn score_step(
    parent: &State,
    child: &State,
    result: &killscreen_sim_core::StepResult,
    config: &ExpectimaxConfig,
) -> StepScore {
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
    let eaten_delta = child.dots_eaten.saturating_sub(parent.dots_eaten) as i64;
    let remaining_delta = parent.dots_remaining.saturating_sub(child.dots_remaining) as i64;
    let dots = (dot_events + energizer_events).max(eaten_delta.max(remaining_delta));
    let mut reward = config.survival_reward
        + dots as f64 * config.dot_reward
        + energizer_events as f64 * config.energizer_bonus
        + ghost_events as f64 * config.ghost_eat_reward;
    let cleared = cleared_event
        || child.level > parent.level
        || (parent.dots_remaining > 0 && child.dots_remaining == 0);
    let died = died_event || child.lives < parent.lives || (result.done && !cleared);
    if died {
        reward -= config.death_penalty;
    } else if cleared {
        reward += config.clear_bonus;
    }
    StepScore {
        reward,
        died,
        cleared,
    }
}

fn mix_hash(hash: &mut u64, value: u64) {
    *hash ^= value;
    *hash = hash.wrapping_mul(0x100_0000_01b3);
}

fn direction_code(dir: Option<killscreen_sim_core::Direction>) -> u64 {
    use killscreen_sim_core::Direction;
    match dir {
        None => 0,
        Some(Direction::Up) => 1,
        Some(Direction::Down) => 2,
        Some(Direction::Left) => 3,
        Some(Direction::Right) => 4,
    }
}

fn status_code(status: GhostStatus) -> u64 {
    match status {
        GhostStatus::Alive => 0,
        GhostStatus::Eyes => 1,
        GhostStatus::EnteringHouse => 2,
        GhostStatus::LeavingHouse => 3,
        GhostStatus::ReturningHome => 4,
    }
}

fn state_hash(state: &State) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    mix_hash(&mut h, state.pacman.x as u64);
    mix_hash(&mut h, state.pacman.y as u64);
    mix_hash(&mut h, direction_code(state.pacman.dir));
    mix_hash(&mut h, direction_code(state.pacman.desired));
    mix_hash(&mut h, state.pacman.speed_phase as u64);
    mix_hash(&mut h, state.pacman.pause_frames as u64);
    mix_hash(&mut h, direction_code(state.pacman.corner_from));
    mix_hash(&mut h, state.pacman.normal_pattern as u64);
    mix_hash(&mut h, state.pacman.fright_pattern as u64);
    for ghost in &state.ghosts {
        mix_hash(&mut h, ghost.x as u64);
        mix_hash(&mut h, ghost.y as u64);
        mix_hash(&mut h, direction_code(Some(ghost.dir)));
        mix_hash(&mut h, status_code(ghost.status));
        mix_hash(&mut h, ghost.frightened as u64);
        mix_hash(&mut h, ghost.in_house as u64);
        mix_hash(&mut h, direction_code(ghost.planned_dir));
        mix_hash(&mut h, ghost.speed_phase as u64);
        mix_hash(&mut h, ghost.normal_phase as u64);
        mix_hash(&mut h, ghost.in_tunnel as u64);
        mix_hash(&mut h, ghost.released as u64);
        mix_hash(&mut h, ghost.house_phase as u64);
        mix_hash(&mut h, ghost.normal_pattern as u64);
        mix_hash(&mut h, ghost.fright_pattern as u64);
        mix_hash(&mut h, ghost.tunnel_pattern as u64);
        mix_hash(&mut h, ghost.elroy1_pattern as u64);
        mix_hash(&mut h, ghost.elroy2_pattern as u64);
    }
    mix_hash(&mut h, state.dots_eaten as u64);
    mix_hash(&mut h, state.dots_remaining as u64);
    mix_hash(&mut h, state.mode_timer as u64);
    mix_hash(&mut h, state.energizer_timer as u64);
    mix_hash(&mut h, state.ghosts_eaten as u64);
    mix_hash(&mut h, state.ghost_freeze as u64);
    mix_hash(&mut h, state.freeze_ticks as u64);
    mix_hash(&mut h, state.elroy1 as u64);
    mix_hash(&mut h, state.elroy2 as u64);
    mix_hash(&mut h, state.elroy_suspended as u64);
    mix_hash(&mut h, state.level_substate as u64);
    mix_hash(&mut h, state.death_flag as u64);
    mix_hash(&mut h, state.release.global_dot_counter as u64);
    mix_hash(&mut h, state.release.pinky_counter as u64);
    mix_hash(&mut h, state.release.inky_counter as u64);
    mix_hash(&mut h, state.release.clyde_counter as u64);
    mix_hash(&mut h, state.release.died_in_level as u64);
    mix_hash(&mut h, state.release.home_timer as u64);
    mix_hash(&mut h, state.house_move_phase as u64);
    mix_hash(&mut h, state.level_clear_age as u64);
    mix_hash(&mut h, state.death_age as u64);
    h
}

struct BeamNode {
    state: State,
    reward: f64,
    priority: f64,
    hash: u64,
}

fn beam_value(
    board: &Board,
    root: &State,
    config: &ExpectimaxConfig,
    adjacency: &Adjacency,
    workspace: &mut Sim,
    scratch: &mut NearestDotScratch,
) -> f64 {
    let root_priority = heuristic(board, root, config, adjacency, scratch);
    let mut beam = vec![BeamNode {
        state: root.clone(),
        reward: 0.0,
        priority: root_priority,
        hash: state_hash(root),
    }];
    let mut best_terminal = f64::NEG_INFINITY;
    for _depth in 0..config.horizon_steps {
        let mut candidates: Vec<BeamNode> = Vec::with_capacity(beam.len() * 5);
        for node in &beam {
            for action_byte in 0..=4u8 {
                let Some(action) = Action::from_u8(action_byte) else {
                    continue;
                };
                if workspace.reset_state(&node.state).is_err() {
                    continue;
                }
                let result = workspace.step(action, config.action_frames);
                let child_state = workspace.state().clone();
                let step = score_step(&node.state, &child_state, &result, config);
                if step.died || step.cleared {
                    let value = node.reward + step.reward;
                    if value > best_terminal {
                        best_terminal = value;
                    }
                    continue;
                }
                let child_reward = node.reward + step.reward;
                let priority =
                    child_reward + heuristic(board, &child_state, config, adjacency, scratch);
                let hash = state_hash(&child_state);
                candidates.push(BeamNode {
                    state: child_state,
                    reward: child_reward,
                    priority,
                    hash,
                });
            }
        }
        if candidates.is_empty() {
            break;
        }
        candidates.sort_by(|a, b| b.priority.total_cmp(&a.priority));
        let mut seen = std::collections::HashSet::with_capacity(config.beam_width * 2);
        let mut unique = Vec::with_capacity(config.beam_width);
        for node in candidates {
            if seen.insert(node.hash) {
                unique.push(node);
                if unique.len() >= config.beam_width {
                    break;
                }
            }
        }
        beam = unique;
    }
    let best_beam = beam
        .first()
        .map(|node| node.priority)
        .unwrap_or(f64::NEG_INFINITY);
    best_beam.max(best_terminal)
}

fn value_after_action(
    board: &Board,
    state: &State,
    action_byte: u8,
    config: &ExpectimaxConfig,
    adjacency: &Adjacency,
    workspace: &mut Sim,
    scratch: &mut NearestDotScratch,
) -> f64 {
    let action = Action::from_u8(action_byte).unwrap_or(Action::Noop);
    if workspace.reset_state(state).is_err() {
        return f64::NEG_INFINITY;
    }
    let result = workspace.step(action, config.action_frames);
    let child_state = workspace.state().clone();
    let step = score_step(state, &child_state, &result, config);
    if step.died || step.cleared {
        return step.reward;
    }
    step.reward + beam_value(board, &child_state, config, adjacency, workspace, scratch)
}

pub fn plan_expectimax(
    board: &Board,
    state: &State,
    config: &ExpectimaxConfig,
) -> ExpectimaxChoice {
    let config = config.normalized();
    let adjacency = Adjacency::new(board);
    let mut workspace = match Sim::from_state(board.clone(), state.clone()) {
        Ok(sim) => sim,
        Err(_) => {
            return ExpectimaxChoice {
                action: 0,
                values: [0.0; 5],
                q_values: [0.0; 5],
            };
        }
    };
    let mut scratch = NearestDotScratch::new(board.width as usize * board.height as usize);
    let mut values = [0.0f64; 5];
    for action in 0..=4u8 {
        values[action as usize] = value_after_action(
            board,
            state,
            action,
            &config,
            &adjacency,
            &mut workspace,
            &mut scratch,
        );
    }
    let last = config.last_action as usize;
    let sticky = config.sticky_prob;
    let risk = config.chance_risk_weight;
    let mut q_values = [0.0f64; 5];
    for action in 0..5usize {
        if sticky > 0.0 && action != last {
            let intended = values[action];
            let repeated = values[last];
            let mean = (1.0 - sticky) * intended + sticky * repeated;
            let worst = intended.min(repeated);
            q_values[action] = (1.0 - risk) * mean + risk * worst;
        } else {
            q_values[action] = values[action];
        }
    }
    let mut best_action = 0usize;
    let mut best_value = f64::NEG_INFINITY;
    for action in 0..5usize {
        let value = q_values[action];
        if value > best_value + 1e-9 {
            best_value = value;
            best_action = action;
        }
    }
    ExpectimaxChoice {
        action: best_action as u8,
        values,
        q_values,
    }
}
