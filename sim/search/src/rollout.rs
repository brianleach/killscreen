//! Fast candidate rollout evaluation for Pac-Man planning.
//!
//! A candidate is either a tile path (the planner follows the path tile by tile) or a
//! sequence of held actions. Rollouts model sticky actions with deterministic masks so
//! candidate comparisons can share random numbers.

use std::collections::VecDeque;

use killscreen_sim_core::{Action, Board, Event, GhostStatus, Sim, State, Tile};
use serde::{Deserialize, Serialize};

/// Settings for one batch of candidate rollouts.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RolloutConfig {
    /// Decision steps per rollout.
    pub steps: usize,
    /// Frames per decision step.
    pub action_frames: u8,
    /// Probability that the previous action repeats instead of the candidate's action.
    pub sticky_prob: f64,
    /// Penalty subtracted when Pac-Man dies.
    pub death_penalty: f64,
    /// Added per decision step survived before a death (tie-break toward later deaths).
    pub death_step_bonus: f64,
    /// Bonus added when the level is cleared.
    pub clear_bonus: f64,
    /// Weight of each dot or energizer eaten.
    pub dot_weight: f64,
    /// Step count at which the dot weight decays to zero.
    pub dot_decay_steps: f64,
    /// Weight of the distance to the nearest remaining dot at the end of a rollout.
    pub progress_weight: f64,
    /// Cap on the end-of-rollout dot distance.
    pub progress_cap: f64,
    /// Weight of the end-of-rollout ghost danger penalty.
    pub danger_weight: f64,
    /// Manhattan tile radius used by the ghost danger penalty.
    pub danger_radius: f64,
    /// Weight of ghost danger applied at every rollout step.
    pub step_danger_weight: f64,
    /// Number of stochastic trials per candidate.
    pub trials: usize,
    /// Base seed for the sticky masks.
    pub seed: u64,
    /// Share every trial's sticky mask across candidates.
    pub common_random: bool,
    /// Action held before the candidate begins.
    pub last_action: u8,
    /// Stop a rollout when its path or action sequence runs out.
    pub stop_at_end: bool,
    /// Weight of the worst trial in the aggregate score (0 = mean, 1 = min).
    pub risk_weight: f64,
    /// When a sticky miss takes Pac-Man off the candidate path, steer back to the
    /// nearest upcoming path tile instead of holding the previous action.
    pub recover_path: bool,
    /// Number of leading decision steps for which one extra trial forces a single
    /// sticky action at that step, exposing missed-turn deaths to the score.
    pub adversarial_stickies: usize,
    /// Number of leading decision steps for which one extra trial forces two
    /// consecutive sticky actions, exposing back-to-back missed turns.
    pub adversarial_double_stickies: usize,
    /// Number of leading decision steps for which one extra trial forces three
    /// consecutive sticky actions, exposing corner stalls.
    pub adversarial_triple_stickies: usize,
    /// Penalty per tile of closeness to a dangerous ghost while recovering to a path.
    pub recover_ghost_weight: f64,
    /// After a sticky miss off the path, choose a greedy safe move toward the nearest dot.
    pub recover_greedy: bool,
    /// Worker threads used to evaluate candidates in one batch (1 = sequential).
    pub threads: usize,
    /// Tiles of lookahead when re-matching a tile path after a deviation.
    pub path_lookahead: usize,
}

impl Default for RolloutConfig {
    fn default() -> Self {
        Self {
            steps: 64,
            action_frames: 4,
            sticky_prob: 0.25,
            death_penalty: 120.0,
            death_step_bonus: 1.0,
            clear_bonus: 40.0,
            dot_weight: 1.0,
            dot_decay_steps: 200.0,
            progress_weight: 0.25,
            progress_cap: 40.0,
            danger_weight: 0.0,
            danger_radius: 4.0,
            step_danger_weight: 0.0,
            trials: 1,
            seed: 0,
            common_random: false,
            last_action: 0,
            stop_at_end: true,
            risk_weight: 0.0,
            recover_path: false,
            recover_greedy: false,
            adversarial_stickies: 0,
            adversarial_double_stickies: 0,
            adversarial_triple_stickies: 0,
            recover_ghost_weight: 0.0,
            threads: 1,
            path_lookahead: 4,
        }
    }
}

impl RolloutConfig {
    fn normalized(&self) -> Self {
        let mut config = self.clone();
        config.steps = config.steps.max(1);
        config.action_frames = config.action_frames.max(1);
        config.sticky_prob = config.sticky_prob.clamp(0.0, 1.0);
        config.trials = config.trials.max(1);
        config.dot_decay_steps = config.dot_decay_steps.max(1.0);
        config.risk_weight = config.risk_weight.clamp(0.0, 1.0);
        if config.last_action > 4 {
            config.last_action = 0;
        }
        config
    }
}

/// Result of one stochastic rollout.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RolloutOutcome {
    pub value: f64,
    pub died: bool,
    pub cleared: bool,
    pub steps: usize,
    pub dots: u32,
    pub score_gain: i64,
    pub end_distance: Option<u32>,
    pub death_step: Option<usize>,
}

/// Aggregate result over all trials of one candidate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateScore {
    pub mean: f64,
    pub min: f64,
    pub max: f64,
    pub death_rate: f64,
    pub clear_rate: f64,
    pub mean_dots: f64,
    pub mean_steps: f64,
    pub outcomes: Vec<RolloutOutcome>,
}

impl CandidateScore {
    /// Aggregate score used to pick the best candidate.
    pub fn aggregate(&self, risk_weight: f64) -> f64 {
        let risk = risk_weight.clamp(0.0, 1.0);
        (1.0 - risk) * self.mean + risk * self.min
    }
}

/// Small deterministic 64-bit generator (SplitMix64).
#[derive(Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }
}

fn mask_seed(seed: u64, trial: usize, candidate: usize, common: bool) -> u64 {
    let mut value = seed ^ (trial as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    if !common {
        value ^= (candidate as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    }
    value
}

fn make_mask(seed: u64, steps: usize, sticky_prob: f64) -> Vec<bool> {
    let mut rng = SplitMix64::new(seed);
    (0..steps).map(|_| rng.next_f64() < sticky_prob).collect()
}

fn masks_for(config: &RolloutConfig, candidates: usize) -> Vec<Vec<Vec<bool>>> {
    let single = if config.sticky_prob > 0.0 {
        config.adversarial_stickies.min(config.steps)
    } else {
        0
    };
    let double = if config.sticky_prob > 0.0 && config.steps > 1 {
        config.adversarial_double_stickies.min(config.steps - 1)
    } else {
        0
    };
    let triple = if config.sticky_prob > 0.0 && config.steps > 2 {
        config.adversarial_triple_stickies.min(config.steps - 2)
    } else {
        0
    };
    let mut masks = Vec::with_capacity(candidates);
    for candidate in 0..candidates {
        let mut trials = Vec::with_capacity(config.trials + single + double + triple);
        for trial in 0..config.trials {
            let seed = mask_seed(config.seed, trial, candidate, config.common_random);
            trials.push(make_mask(seed, config.steps, config.sticky_prob));
        }
        for step in 0..single {
            let mut mask = vec![false; config.steps];
            mask[step] = true;
            trials.push(mask);
        }
        for step in 0..double {
            let mut mask = vec![false; config.steps];
            mask[step] = true;
            mask[step + 1] = true;
            trials.push(mask);
        }
        for step in 0..triple {
            let mut mask = vec![false; config.steps];
            mask[step] = true;
            mask[step + 1] = true;
            mask[step + 2] = true;
            trials.push(mask);
        }
        masks.push(trials);
    }
    masks
}

fn summarize(outcomes: Vec<RolloutOutcome>) -> CandidateScore {
    let count = outcomes.len().max(1) as f64;
    let mean = outcomes.iter().map(|o| o.value).sum::<f64>() / count;
    let min = outcomes
        .iter()
        .map(|o| o.value)
        .fold(f64::INFINITY, f64::min);
    let max = outcomes
        .iter()
        .map(|o| o.value)
        .fold(f64::NEG_INFINITY, f64::max);
    let death_rate = outcomes.iter().filter(|o| o.died).count() as f64 / count;
    let clear_rate = outcomes.iter().filter(|o| o.cleared).count() as f64 / count;
    let mean_dots = outcomes.iter().map(|o| o.dots as f64).sum::<f64>() / count;
    let mean_steps = outcomes.iter().map(|o| o.steps as f64).sum::<f64>() / count;
    CandidateScore {
        mean,
        min: if min.is_finite() { min } else { 0.0 },
        max: if max.is_finite() { max } else { 0.0 },
        death_rate,
        clear_rate,
        mean_dots,
        mean_steps,
        outcomes,
    }
}

fn tile_of_pixel(board: &Board, x: u16, y: u16) -> Option<u16> {
    let (col, row) = board.tile_at_pixel(x, y);
    if col < 0 || row < 0 || col as u16 >= board.width || row as u16 >= board.height {
        return None;
    }
    Some(row as u16 * board.width + col as u16)
}

fn edge_move(board: &Board, start: u16, end: u16) -> Option<u8> {
    let width = board.width as i32;
    if width == 0 || board.height == 0 {
        return None;
    }
    if start as usize >= board.width as usize * board.height as usize
        || end as usize >= board.width as usize * board.height as usize
    {
        return None;
    }
    let start_col = (start % board.width) as i32;
    let start_row = (start / board.width) as i32;
    let end_col = (end % board.width) as i32;
    let end_row = (end / board.width) as i32;
    if start_row == end_row {
        if end_col == (start_col + 1).rem_euclid(width) {
            return Some(Action::Left.as_u8());
        }
        if end_col == (start_col - 1).rem_euclid(width) {
            return Some(Action::Right.as_u8());
        }
    } else if start_col == end_col {
        if end_row == start_row - 1 {
            return Some(Action::Up.as_u8());
        }
        if end_row == start_row + 1 {
            return Some(Action::Down.as_u8());
        }
    }
    None
}

fn action_delta(action: u8) -> Option<(i32, i32)> {
    match action {
        x if x == Action::Up.as_u8() => Some((0, -1)),
        x if x == Action::Down.as_u8() => Some((0, 1)),
        x if x == Action::Left.as_u8() => Some((1, 0)),
        x if x == Action::Right.as_u8() => Some((-1, 0)),
        _ => None,
    }
}

fn direction_legal(board: &Board, tile: u16, action: u8) -> bool {
    let Some((dc, dr)) = action_delta(action) else {
        return false;
    };
    let width = board.width as usize;
    let height = board.height as usize;
    let total = width * height;
    if tile as usize >= total {
        return false;
    }
    let col = (tile as usize) % width;
    let row = (tile as usize) / width;
    let Some((nc, nr)) = neighbor(board, col, row, dc, dr) else {
        return false;
    };
    passable(board.tiles[nr * width + nc])
}

/// If the path's next turn direction is blocked until the turn tile, request that
/// direction early so a sticky repeat does not always miss the turn.
fn early_path_action(
    board: &Board,
    state: &State,
    path: &[u16],
    index: usize,
    here: u16,
) -> Option<u8> {
    if index + 2 >= path.len() || path[index] != here {
        return None;
    }
    let current_dir = match state.pacman.dir {
        Some(killscreen_sim_core::Direction::Up) => Action::Up.as_u8(),
        Some(killscreen_sim_core::Direction::Down) => Action::Down.as_u8(),
        Some(killscreen_sim_core::Direction::Left) => Action::Left.as_u8(),
        Some(killscreen_sim_core::Direction::Right) => Action::Right.as_u8(),
        None => return None,
    };
    if !direction_legal(board, here, current_dir) {
        return None;
    }
    let first = edge_move(board, path[index], path[index + 1])?;
    let mut current = first;
    let mut k = index + 1;
    while k + 1 < path.len() {
        let next = edge_move(board, path[k], path[k + 1])?;
        if next != current {
            if direction_legal(board, here, next) {
                return None;
            }
            for &tile in &path[index + 1..k] {
                if direction_legal(board, tile, next) {
                    return None;
                }
            }
            return Some(next);
        }
        current = next;
        k += 1;
    }
    None
}

fn follow_path_on(
    board: &Board,
    path: &[u16],
    here: Option<u16>,
    index: usize,
    lookahead: usize,
) -> (usize, Option<u8>) {
    let end = (index + lookahead.max(1)).min(path.len());
    for candidate in index..end {
        if Some(path[candidate]) == here {
            if candidate + 1 < path.len() {
                let next = Some(path[candidate + 1]);
                return (
                    candidate,
                    here.and_then(|h| next.and_then(|n| edge_move(board, h, n))),
                );
            }
            return (candidate, None);
        }
    }
    if index < path.len() {
        let next = path[index];
        return (index, here.and_then(|h| edge_move(board, h, next)));
    }
    (index, None)
}

fn passable(tile: Tile) -> bool {
    matches!(tile, Tile::Floor | Tile::Dot | Tile::Energizer)
}

/// First action from `from` along a shortest walkable route to `to`.
fn first_move_toward(board: &Board, from: u16, to: u16) -> Option<u8> {
    let width = board.width as usize;
    let height = board.height as usize;
    let total = width * height;
    if from as usize >= total || to as usize >= total || from == to {
        return None;
    }
    let mut parent = vec![u16::MAX; total];
    let mut queue = VecDeque::new();
    parent[from as usize] = from;
    queue.push_back(from);
    while let Some(at) = queue.pop_front() {
        if at == to {
            break;
        }
        let col = (at as usize) % width;
        let row = (at as usize) / width;
        for (dc, dr) in [(0i32, -1i32), (0, 1), (-1, 0), (1, 0)] {
            let Some((nc, nr)) = neighbor(board, col, row, dc, dr) else {
                continue;
            };
            let next = nr * width + nc;
            if parent[next] != u16::MAX {
                continue;
            }
            if !passable(board.tiles[next]) {
                continue;
            }
            parent[next] = at;
            if next as u16 == to {
                let mut step = to;
                while parent[step as usize] != from {
                    step = parent[step as usize];
                }
                return edge_move(board, from, step);
            }
            queue.push_back(next as u16);
        }
    }
    None
}

/// Recovery move when Pac-Man has left the candidate path: head for the nearest
/// upcoming path tile, optionally steering away from nearby dangerous ghosts.
fn recover_path_move(
    board: &Board,
    state: &State,
    path: &[u16],
    here: u16,
    index: usize,
    ghost_weight: f64,
) -> Option<u8> {
    let end = (index + 8).min(path.len());
    let mut best: Option<(u32, u16)> = None;
    for &target in &path[index.min(path.len())..end] {
        if target == here {
            continue;
        }
        // Manhattan tile distance is enough to pick a nearby target; the actual
        // route is then computed below.
        let width = board.width as i32;
        let hc = (here % board.width) as i32;
        let hr = (here / board.width) as i32;
        let tc = (target % board.width) as i32;
        let tr = (target / board.width) as i32;
        let mut dc = (hc - tc).abs();
        dc = dc.min((width - dc).abs());
        let distance = (dc + (hr - tr).abs()) as u32;
        if best.is_none_or(|(best_distance, _)| distance < best_distance) {
            best = Some((distance, target));
        }
    }
    let (_, target) = best?;
    if ghost_weight <= 0.0 {
        return first_move_toward(board, here, target);
    }
    let width = board.width as usize;
    let height = board.height as usize;
    let total = width * height;
    if here as usize >= total || target as usize >= total || here == target {
        return None;
    }
    let mut distance = vec![u32::MAX; total];
    let mut queue = VecDeque::new();
    distance[target as usize] = 0;
    queue.push_back(target);
    while let Some(at) = queue.pop_front() {
        let col = (at as usize) % width;
        let row = (at as usize) / width;
        for (dc, dr) in [(0i32, -1i32), (0, 1), (-1, 0), (1, 0)] {
            let Some((nc, nr)) = neighbor(board, col, row, dc, dr) else {
                continue;
            };
            let next = nr * width + nc;
            if distance[next] != u32::MAX || !passable(board.tiles[next]) {
                continue;
            }
            distance[next] = distance[at as usize] + 1;
            queue.push_back(next as u16);
        }
    }
    let here_col = (here as usize) % width;
    let here_row = (here as usize) / width;
    let mut best_move: Option<(f64, u8)> = None;
    for (dc, dr) in [(0i32, -1i32), (0, 1), (-1, 0), (1, 0)] {
        let Some((nc, nr)) = neighbor(board, here_col, here_row, dc, dr) else {
            continue;
        };
        let next = nr * width + nc;
        if !passable(board.tiles[next]) || distance[next] == u32::MAX {
            continue;
        }
        let mut penalty = 0.0;
        for ghost in &state.ghosts {
            if ghost.status != GhostStatus::Alive || ghost.frightened {
                continue;
            }
            let (gc, gr) = board.tile_at_pixel(ghost.x, ghost.y);
            let gap = (nc as i64 - gc as i64).abs() + (nr as i64 - gr as i64).abs();
            if gap < 5 {
                penalty += (5 - gap) as f64;
            }
        }
        let value = distance[next] as f64 + ghost_weight * penalty;
        let Some(action) = edge_move(board, here, next as u16) else {
            continue;
        };
        if best_move.is_none_or(|(best_value, _)| value < best_value) {
            best_move = Some((value, action));
        }
    }
    best_move.map(|(_, action)| action)
}

/// Greedy recovery after leaving the candidate path: head for the nearest remaining dot,
/// steering away from nearby dangerous ghosts.
fn greedy_recovery_move(board: &Board, state: &State, here: u16, ghost_weight: f64) -> Option<u8> {
    let width = board.width as usize;
    let height = board.height as usize;
    let total = width * height;
    if here as usize >= total {
        return None;
    }
    let mut distance = vec![u32::MAX; total];
    let mut queue = VecDeque::new();
    for row in 0..height {
        for col in 0..width {
            let index = row * width + col;
            if matches!(board.tiles[index], Tile::Dot | Tile::Energizer)
                && dot_present(board, state, col, row)
            {
                distance[index] = 0;
                queue.push_back(index as u16);
            }
        }
    }
    if queue.is_empty() {
        return None;
    }
    while let Some(at) = queue.pop_front() {
        let col = (at as usize) % width;
        let row = (at as usize) / width;
        for (dc, dr) in [(0i32, -1i32), (0, 1), (-1, 0), (1, 0)] {
            let Some((nc, nr)) = neighbor(board, col, row, dc, dr) else {
                continue;
            };
            let next = nr * width + nc;
            if distance[next] != u32::MAX || !passable(board.tiles[next]) {
                continue;
            }
            distance[next] = distance[at as usize] + 1;
            queue.push_back(next as u16);
        }
    }
    let here_col = (here as usize) % width;
    let here_row = (here as usize) / width;
    let mut best: Option<(f64, u8)> = None;
    for (dc, dr) in [(0i32, -1i32), (0, 1), (-1, 0), (1, 0)] {
        let Some((nc, nr)) = neighbor(board, here_col, here_row, dc, dr) else {
            continue;
        };
        let next = nr * width + nc;
        if !passable(board.tiles[next]) || distance[next] == u32::MAX {
            continue;
        }
        let mut penalty = 0.0;
        for ghost in &state.ghosts {
            if ghost.status != GhostStatus::Alive || ghost.in_house || ghost.frightened {
                continue;
            }
            let (gc, gr) = board.tile_at_pixel(ghost.x, ghost.y);
            let gap = (nc as i64 - gc as i64).abs() + (nr as i64 - gr as i64).abs();
            if gap < 6 {
                penalty += (6 - gap) as f64;
            }
        }
        let value = distance[next] as f64 + ghost_weight * penalty;
        let Some(action) = edge_move(board, here, next as u16) else {
            continue;
        };
        if best.is_none_or(|(best_value, _)| value < best_value) {
            best = Some((value, action));
        }
    }
    best.map(|(_, action)| action)
}

fn dot_present(board: &Board, state: &State, col: usize, row: usize) -> bool {
    let index = row * board.width as usize + col;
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

/// Tile distance from Pac-Man to the nearest remaining dot through walkable tiles.
fn nearest_remaining_dot_distance(board: &Board, state: &State) -> Option<u32> {
    if state.dots_remaining == 0 {
        return Some(0);
    }
    let width = board.width as usize;
    let height = board.height as usize;
    if width == 0 || height == 0 || board.tiles.len() != width * height {
        return None;
    }
    let (col, row) = board.tile_at_pixel(state.pacman.x, state.pacman.y);
    if col < 0 || row < 0 || col as usize >= width || row as usize >= height {
        return None;
    }
    let start_col = col as usize;
    let start_row = row as usize;
    if dot_present(board, state, start_col, start_row) {
        return Some(0);
    }
    let mut seen = vec![false; width * height];
    let mut queue = VecDeque::new();
    seen[start_row * width + start_col] = true;
    queue.push_back((start_col, start_row, 0u32));
    const DIRS: [(i32, i32); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];
    while let Some((at_col, at_row, distance)) = queue.pop_front() {
        for (dc, dr) in DIRS {
            let Some((nc, nr)) = neighbor(board, at_col, at_row, dc, dr) else {
                continue;
            };
            let index = nr * width + nc;
            if seen[index] {
                continue;
            }
            seen[index] = true;
            if !passable(board.tiles[index]) {
                continue;
            }
            if dot_present(board, state, nc, nr) {
                return Some(distance + 1);
            }
            queue.push_back((nc, nr, distance + 1));
        }
    }
    None
}

fn ghost_danger(board: &Board, state: &State, radius: f64) -> f64 {
    let (pac_col, pac_row) = board.tile_at_pixel(state.pacman.x, state.pacman.y);
    if pac_col < 0 || pac_row < 0 || pac_col as u16 >= board.width || pac_row as u16 >= board.height
    {
        return 0.0;
    }
    let mut near = radius;
    for ghost in &state.ghosts {
        if ghost.status != GhostStatus::Alive || ghost.in_house || ghost.frightened {
            continue;
        }
        let (gcol, grow) = board.tile_at_pixel(ghost.x, ghost.y);
        let gap = (pac_col as i64 - gcol as i64).abs() as f64
            + (pac_row as i64 - grow as i64).abs() as f64;
        if gap < near {
            near = gap;
        }
    }
    (radius - near).max(0.0)
}

fn empty_outcome() -> RolloutOutcome {
    RolloutOutcome {
        value: 0.0,
        died: false,
        cleared: false,
        steps: 0,
        dots: 0,
        score_gain: 0,
        end_distance: None,
        death_step: None,
    }
}

fn rollout_from_sim(
    board: &Board,
    sim: &mut Sim,
    base: &State,
    config: &RolloutConfig,
    mask: &[bool],
    path: Option<&[u16]>,
    actions: Option<&[u8]>,
) -> RolloutOutcome {
    let frames = config.action_frames.max(1);
    if sim.reset_state(base).is_err() {
        return empty_outcome();
    }
    let start_score = sim.state().score as i64;
    let mut index = 0usize;
    let mut held = config.last_action.min(4);
    let mut previous = held;
    let mut value = 0.0f64;
    let mut dots_total = 0u32;
    let mut steps_taken = 0usize;
    let mut end_reason: Option<RolloutOutcome> = None;

    for step in 0..config.steps {
        let here = tile_of_pixel(board, sim.state().pacman.x, sim.state().pacman.y);
        if let Some(path) = path {
            let (next_index, movement) =
                follow_path_on(board, path, here, index, config.path_lookahead);
            index = next_index;
            let early =
                here.and_then(|tile| early_path_action(board, sim.state(), path, index, tile));
            if let Some(action) = early {
                held = action;
            } else if let Some(action) = movement {
                held = action;
            } else if config.recover_greedy {
                if let Some(here_tile) = here {
                    if let Some(action) = greedy_recovery_move(
                        board,
                        sim.state(),
                        here_tile,
                        config.recover_ghost_weight,
                    ) {
                        held = action;
                    }
                }
            } else if config.recover_path {
                if let Some(here_tile) = here {
                    let ghost_weight = config.recover_ghost_weight;
                    if let Some(action) =
                        recover_path_move(board, sim.state(), path, here_tile, index, ghost_weight)
                    {
                        held = action;
                    }
                }
            }
        } else if let Some(actions) = actions {
            if step < actions.len() {
                held = actions[step].min(4);
            } else if config.stop_at_end {
                break;
            }
        }
        let sticky = mask.get(step).copied().unwrap_or(false);
        let last = if sticky { previous } else { held };
        previous = last;
        let action = Action::from_u8(last).unwrap_or(Action::Noop);
        let before_lives = sim.state().lives;
        let before_level = sim.state().level;
        let before_remaining = sim.state().dots_remaining;
        let result = sim.step(action, frames);
        steps_taken = step + 1;

        let mut dots = 0u32;
        let mut died = false;
        let mut cleared = false;
        for event in &result.events {
            match event {
                Event::DotEaten => dots += 1,
                Event::EnergizerEaten => dots += 1,
                Event::PacmanDied => died = true,
                Event::LevelCleared => cleared = true,
                Event::GhostEaten { .. } => {}
            }
        }
        let after = sim.state();
        if died || after.lives < before_lives {
            let outcome = RolloutOutcome {
                value: value - config.death_penalty + step as f64 * config.death_step_bonus,
                died: true,
                cleared: false,
                steps: steps_taken,
                dots: dots_total,
                score_gain: after.score as i64 - start_score,
                end_distance: None,
                death_step: Some(step),
            };
            end_reason = Some(outcome);
            break;
        }
        if cleared
            || after.level > before_level
            || (before_remaining > 0 && after.dots_remaining == 0)
        {
            let outcome = RolloutOutcome {
                value: value + config.clear_bonus,
                died: false,
                cleared: true,
                steps: steps_taken,
                dots: dots_total + dots,
                score_gain: after.score as i64 - start_score,
                end_distance: Some(0),
                death_step: None,
            };
            end_reason = Some(outcome);
            break;
        }
        dots_total += dots;
        value += dots as f64 * config.dot_weight * (1.0 - step as f64 / config.dot_decay_steps);
        if config.step_danger_weight > 0.0 {
            value -=
                config.step_danger_weight * ghost_danger(board, sim.state(), config.danger_radius);
        }
        if config.stop_at_end {
            let finished_path = path.is_some_and(|p| index >= p.len().saturating_sub(1));
            let finished_actions = actions.is_some_and(|a| steps_taken >= a.len());
            if finished_path || finished_actions {
                break;
            }
        }
    }

    if let Some(outcome) = end_reason {
        return outcome;
    }

    let end_distance = nearest_remaining_dot_distance(board, sim.state());
    if let Some(distance) = end_distance {
        value -= config.progress_weight * (distance as f64).min(config.progress_cap);
    }
    if config.danger_weight > 0.0 {
        value -= config.danger_weight * ghost_danger(board, sim.state(), config.danger_radius);
    }
    let after = sim.state();
    RolloutOutcome {
        value,
        died: false,
        cleared: false,
        steps: steps_taken,
        dots: dots_total,
        score_gain: after.score as i64 - start_score,
        end_distance,
        death_step: None,
    }
}

fn evaluate_with<F>(
    board: &Board,
    base: &State,
    candidate_count: usize,
    config: &RolloutConfig,
    rollout: F,
) -> Vec<CandidateScore>
where
    F: Fn(&mut Sim, usize, &[bool]) -> RolloutOutcome + Sync,
{
    let config = config.normalized();
    let masks = masks_for(&config, candidate_count);
    let empty_scores = || -> Vec<CandidateScore> {
        (0..candidate_count)
            .map(|_| {
                let count = config.trials
                    + if config.sticky_prob > 0.0 {
                        config.adversarial_stickies.min(config.steps)
                            + if config.steps > 1 {
                                config.adversarial_double_stickies.min(config.steps - 1)
                            } else {
                                0
                            }
                            + if config.steps > 2 {
                                config.adversarial_triple_stickies.min(config.steps - 2)
                            } else {
                                0
                            }
                    } else {
                        0
                    };
                let outcomes = (0..count).map(|_| empty_outcome()).collect();
                summarize(outcomes)
            })
            .collect()
    };
    let first_workspace = match Sim::from_state(board.clone(), base.clone()) {
        Ok(sim) => sim,
        Err(_) => return empty_scores(),
    };
    let threads = config.threads.max(1).min(candidate_count.max(1));
    if threads <= 1 {
        let mut workspace = first_workspace;
        let mut scores = Vec::with_capacity(candidate_count);
        for candidate in 0..candidate_count {
            let mut outcomes = Vec::with_capacity(masks[candidate].len());
            for mask in &masks[candidate] {
                outcomes.push(rollout(&mut workspace, candidate, mask));
            }
            scores.push(summarize(outcomes));
        }
        return scores;
    }
    let chunk = candidate_count.div_ceil(threads);
    let mut indexed: Vec<Option<CandidateScore>> = (0..candidate_count).map(|_| None).collect();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for worker in 0..threads {
            let start = worker * chunk;
            if start >= candidate_count {
                break;
            }
            let end = (start + chunk).min(candidate_count);
            let masks = &masks;
            let rollout = &rollout;
            handles.push(scope.spawn(move || {
                let mut workspace = match Sim::from_state(board.clone(), base.clone()) {
                    Ok(sim) => sim,
                    Err(_) => return Vec::new(),
                };
                let mut rows = Vec::with_capacity(end - start);
                for candidate in start..end {
                    let mut outcomes = Vec::with_capacity(masks[candidate].len());
                    for mask in &masks[candidate] {
                        outcomes.push(rollout(&mut workspace, candidate, mask));
                    }
                    rows.push((candidate, summarize(outcomes)));
                }
                rows
            }));
        }
        for handle in handles {
            if let Ok(rows) = handle.join() {
                for (index, score) in rows {
                    indexed[index] = Some(score);
                }
            }
        }
    });
    indexed
        .into_iter()
        .map(|score| score.unwrap_or_else(|| summarize(Vec::new())))
        .collect()
}

/// Evaluate a batch of tile-path candidates from one state.
pub fn evaluate_tile_candidates(
    board: &Board,
    state: &State,
    candidates: &[Vec<u16>],
    config: &RolloutConfig,
) -> Vec<CandidateScore> {
    let config = config.normalized();
    evaluate_with(
        board,
        state,
        candidates.len(),
        &config,
        |sim, candidate, mask| {
            rollout_from_sim(
                board,
                sim,
                state,
                &config,
                mask,
                Some(&candidates[candidate]),
                None,
            )
        },
    )
}

/// Evaluate a batch of held-action-sequence candidates from one state.
pub fn evaluate_action_candidates(
    board: &Board,
    state: &State,
    candidates: &[Vec<u8>],
    config: &RolloutConfig,
) -> Vec<CandidateScore> {
    let config = config.normalized();
    evaluate_with(
        board,
        state,
        candidates.len(),
        &config,
        |sim, candidate, mask| {
            rollout_from_sim(
                board,
                sim,
                state,
                &config,
                mask,
                None,
                Some(&candidates[candidate]),
            )
        },
    )
}

/// Roll out one tile path once with an explicit sticky mask (or the config seed when None).
pub fn rollout_tile_path(
    board: &Board,
    state: &State,
    path: &[u16],
    config: &RolloutConfig,
    mask: Option<&[bool]>,
) -> RolloutOutcome {
    let config = config.normalized();
    let owned;
    let mask = match mask {
        Some(mask) => mask,
        None => {
            owned = make_mask(config.seed, config.steps, config.sticky_prob);
            &owned
        }
    };
    let mut sim = match Sim::from_state(board.clone(), state.clone()) {
        Ok(sim) => sim,
        Err(_) => return empty_outcome(),
    };
    rollout_from_sim(board, &mut sim, state, &config, mask, Some(path), None)
}

/// Roll out one held-action sequence once with an explicit sticky mask (or the config seed).
pub fn rollout_action_sequence(
    board: &Board,
    state: &State,
    actions: &[u8],
    config: &RolloutConfig,
    mask: Option<&[bool]>,
) -> RolloutOutcome {
    let config = config.normalized();
    let owned;
    let mask = match mask {
        Some(mask) => mask,
        None => {
            owned = make_mask(config.seed, config.steps, config.sticky_prob);
            &owned
        }
    };
    let mut sim = match Sim::from_state(board.clone(), state.clone()) {
        Ok(sim) => sim,
        Err(_) => return empty_outcome(),
    };
    rollout_from_sim(board, &mut sim, state, &config, mask, None, Some(actions))
}

/// Index of the highest aggregate-scoring candidate (ties keep the first).
pub fn best_candidate(scores: &[CandidateScore], risk_weight: f64) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (index, score) in scores.iter().enumerate() {
        let value = score.aggregate(risk_weight);
        if best.is_none_or(|(_, best_value)| value > best_value) {
            best = Some((index, value));
        }
    }
    best.map(|(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use killscreen_sim_core::{Direction, GhostHouse, GhostState, PacmanState, Tunnel};

    fn synthetic_board() -> Board {
        // 7x5 synthetic board: '#' wall, '.' dot, ' ' floor, 'E' energizer, 'T' tunnel row.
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

    fn synthetic_state(board: &Board) -> State {
        let dots = board
            .tiles
            .iter()
            .filter(|t| matches!(t, Tile::Dot | Tile::Energizer))
            .count() as u16;
        State {
            level: 0,
            lives: 3,
            dots_remaining: dots,
            level_substate: 3,
            game_state: 3,
            pacman: PacmanState {
                x: board.pacman_start[0],
                y: board.pacman_start[1],
                dir: Some(Direction::Left),
                desired: None,
                normal_pattern: u32::MAX,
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
    fn edge_move_maps_actions_and_tunnel_wrap() {
        let board = synthetic_board();
        // Pac-Man start at (8,16) -> tile (1,2); moving left is tile (2,2), right is (0,2).
        assert_eq!(
            edge_move(&board, 2 * 7 + 1, 2 * 7 + 2),
            Some(Action::Left.as_u8())
        );
        assert_eq!(
            edge_move(&board, 2 * 7 + 1, 2 * 7 + 0),
            Some(Action::Right.as_u8())
        );
        // Tunnel wraps tile 0 to tile 6 on row 2.
        assert_eq!(
            edge_move(&board, 2 * 7 + 0, 2 * 7 + 6),
            Some(Action::Right.as_u8())
        );
        assert_eq!(
            edge_move(&board, 2 * 7 + 6, 2 * 7 + 0),
            Some(Action::Left.as_u8())
        );
        // Vertical moves.
        assert_eq!(
            edge_move(&board, 2 * 7 + 1, 1 * 7 + 1),
            Some(Action::Up.as_u8())
        );
        assert_eq!(
            edge_move(&board, 1 * 7 + 1, 2 * 7 + 1),
            Some(Action::Down.as_u8())
        );
        assert_eq!(edge_move(&board, 0, 2), None);
    }

    #[test]
    fn follow_path_matches_current_tile_within_window() {
        let board = synthetic_board();
        let path = vec![2 * 7 + 1, 2 * 7 + 2, 2 * 7 + 3];
        // Starting on path[0] yields the edge to path[1].
        let (index, movement) = follow_path_on(&board, &path, Some(2 * 7 + 1), 0, 4);
        assert_eq!(index, 0);
        assert_eq!(movement, Some(Action::Left.as_u8()));
        // Starting two tiles ahead within the lookahead window finds that tile.
        let (index, movement) = follow_path_on(&board, &path, Some(2 * 7 + 3), 0, 4);
        assert_eq!(index, 2);
        assert_eq!(movement, None);
        // Off-path falls back to the next path tile when adjacent.
        let (index, movement) = follow_path_on(&board, &path, Some(2 * 7 + 1), 1, 4);
        assert_eq!(index, 1);
        assert_eq!(movement, Some(Action::Left.as_u8()));
    }

    #[test]
    fn rollout_eats_dots_and_stops_at_path_end() {
        let board = synthetic_board();
        let state = synthetic_state(&board);
        // From tile (1,2), move left to (2,2) then left to (3,2); both are floor, no dots.
        // Move right to (0,2) then right to tunnel-wrapped (6,2).
        let path = vec![2 * 7 + 1, 2 * 7 + 0, 2 * 7 + 6];
        let config = RolloutConfig {
            steps: 4,
            sticky_prob: 0.0,
            trials: 1,
            ..Default::default()
        };
        let outcome = rollout_tile_path(&board, &state, &path, &config, None);
        assert!(!outcome.died);
        assert!(!outcome.cleared);
        assert!(outcome.steps >= 2 && outcome.steps <= 4);
        assert_eq!(outcome.dots, 0);
        // The nearest remaining dot is one tile away from the wrapped tile (6,2) via (5,2) etc.
        assert!(outcome.end_distance.is_some());
    }

    #[test]
    fn sticky_mask_repeats_previous_action() {
        let board = synthetic_board();
        let mut state = synthetic_state(&board);
        for ghost in &mut state.ghosts {
            ghost.in_house = true;
        }
        // Up from the start tile reaches the dot at (1,1).
        let path = vec![2 * 7 + 1, 1 * 7 + 1];
        let config = RolloutConfigHelper::zero_sticky(8);
        let free = rollout_tile_path(&board, &state, &path, &config, None);
        let stuck_config = RolloutConfig {
            sticky_prob: 1.0,
            last_action: Action::Noop.as_u8(),
            ..config.clone()
        };
        let stuck = rollout_tile_path(&board, &state, &path, &stuck_config, None);
        assert!(free.dots >= 1);
        assert_eq!(stuck.dots, 0);
        // With every step sticky, the noop action never turns Pac-Man up to the dot.
        assert!(stuck.value < free.value);
    }

    struct RolloutConfigHelper;

    impl RolloutConfigHelper {
        fn zero_sticky(steps: usize) -> RolloutConfig {
            RolloutConfig {
                steps,
                sticky_prob: 0.0,
                trials: 1,
                ..Default::default()
            }
        }
    }

    #[test]
    fn death_penalty_and_clear_bonus_are_classified() {
        let board = synthetic_board();
        let mut state = synthetic_state(&board);
        // Put a ghost on Pac-Man's tile so the first frame is a collision.
        state.ghosts[0].x = state.pacman.x;
        state.ghosts[0].y = state.pacman.y;
        let path = vec![2 * 7 + 1, 2 * 7 + 2, 2 * 7 + 3];
        let config = RolloutConfig {
            steps: 4,
            sticky_prob: 0.0,
            death_penalty: 100.0,
            ..Default::default()
        };
        let outcome = rollout_tile_path(&board, &state, &path, &config, None);
        assert!(outcome.died);
        assert!(outcome.death_step.is_some());
        assert!(outcome.value < -90.0);

        // Clear the board by leaving one dot and moving onto it.
        let mut clear_state = synthetic_state(&board);
        clear_state.dots_remaining = 1;
        clear_state.dots_eaten = 4;
        // Clear all dots except tile (1,1); Pac-Man starts at tile (1,2).
        let width = board.width as usize;
        let total = board.tiles.len();
        let mut mask = vec![0u8; total.div_ceil(8)];
        for (index, tile) in board.tiles.iter().enumerate() {
            if matches!(tile, Tile::Dot | Tile::Energizer) && index != 1 * width + 1 {
                mask[index / 8] |= 1 << (index % 8);
            }
        }
        clear_state.eaten_mask = mask;
        clear_state.ghosts[0].x = 60;
        clear_state.ghosts[0].y = 40;
        let path = vec![2 * 7 + 1, 1 * 7 + 1];
        let clear_config = RolloutConfig {
            steps: 16,
            sticky_prob: 0.0,
            clear_bonus: 50.0,
            ..Default::default()
        };
        let outcome = rollout_tile_path(&board, &clear_state, &path, &clear_config, None);
        assert!(outcome.cleared);
        assert!(outcome.value >= 50.0);
        assert_eq!(outcome.end_distance, Some(0));
    }

    #[test]
    fn common_random_makes_trials_deterministic_and_shared() {
        let board = synthetic_board();
        let state = synthetic_state(&board);
        let candidates = vec![
            vec![2 * 7 + 1, 2 * 7 + 2, 2 * 7 + 3],
            vec![2 * 7 + 1, 2 * 7 + 0, 2 * 7 + 6],
        ];
        let config = RolloutConfig {
            steps: 6,
            sticky_prob: 0.25,
            trials: 4,
            seed: 42,
            common_random: true,
            ..Default::default()
        };
        let first = evaluate_tile_candidates(&board, &state, &candidates, &config);
        let second = evaluate_tile_candidates(&board, &state, &candidates, &config);
        for (a, b) in first.iter().zip(second.iter()) {
            assert_eq!(a.mean, b.mean);
            assert_eq!(a.min, b.min);
            assert_eq!(a.death_rate, b.death_rate);
        }
        // Same seed but not common random changes the per-candidate masks.
        let unshared = RolloutConfig {
            common_random: false,
            ..config.clone()
        };
        let third = evaluate_tile_candidates(&board, &state, &candidates, &unshared);
        assert_eq!(third.len(), 2);
        assert!(best_candidate(&first, 0.0).is_some());
    }

    #[test]
    fn action_sequence_candidates_evaluate_and_pick_best() {
        let board = synthetic_board();
        let state = synthetic_state(&board);
        let candidates = vec![
            vec![Action::Left.as_u8(); 3],
            vec![Action::Right.as_u8(); 3],
            vec![Action::Noop.as_u8(); 3],
        ];
        let config = RolloutConfig {
            steps: 3,
            sticky_prob: 0.0,
            trials: 2,
            seed: 7,
            common_random: true,
            ..Default::default()
        };
        let scores = evaluate_action_candidates(&board, &state, &candidates, &config);
        assert_eq!(scores.len(), 3);
        assert!(scores.iter().all(|s| s.outcomes.len() == 2));
        let best = best_candidate(&scores, 0.0).unwrap();
        assert!(best < 3);
    }

    #[test]
    fn adversarial_stickies_add_one_mask_per_step() {
        let board = synthetic_board();
        let state = synthetic_state(&board);
        let candidates = vec![vec![2 * 7 + 1, 2 * 7 + 2, 2 * 7 + 3]];
        let config = RolloutConfig {
            steps: 5,
            sticky_prob: 0.25,
            trials: 2,
            adversarial_stickies: 3,
            ..Default::default()
        };
        let scores = evaluate_tile_candidates(&board, &state, &candidates, &config);
        assert_eq!(scores[0].outcomes.len(), 5);
        let no_sticky = RolloutConfig {
            sticky_prob: 0.0,
            ..config
        };
        let scores = evaluate_tile_candidates(&board, &state, &candidates, &no_sticky);
        assert_eq!(scores[0].outcomes.len(), 2);
    }

    #[test]
    fn reset_state_matches_a_fresh_sim() {
        let board = synthetic_board();
        let state = synthetic_state(&board);
        let mut reused = Sim::from_state(board.clone(), state.clone()).unwrap();
        reused.step(Action::Up, 4);
        reused.reset_state(&state).unwrap();
        let mut fresh = Sim::from_state(board.clone(), state).unwrap();
        let first = reused.step(Action::Left, 8);
        let second = fresh.step(Action::Left, 8);
        assert_eq!(
            reused.to_state_json().unwrap(),
            fresh.to_state_json().unwrap()
        );
        assert_eq!(first.done, second.done);
        assert_eq!(first.events.len(), second.events.len());
    }

    #[test]
    fn early_path_action_skips_when_current_direction_is_blocked() {
        let board = synthetic_board();
        let mut state = synthetic_state(&board);
        // Tile (2,2), path straight to (3,2) then down to (3,3).
        state.pacman.x = 2 * 8 + 4;
        state.pacman.y = 2 * 8 + 4;
        state.pacman.dir = Some(killscreen_sim_core::Direction::Left);
        let path = vec![2 * 7 + 2, 2 * 7 + 3, 3 * 7 + 3];
        let here = 2 * 7 + 2;
        // Moving left is legal, and down is blocked at the current tile, so buffering is safe.
        assert_eq!(
            early_path_action(&board, &state, &path, 0, here),
            Some(Action::Down.as_u8())
        );
        // If the current direction is blocked at the wall, buffering must not freeze Pac-Man.
        state.pacman.dir = Some(killscreen_sim_core::Direction::Down);
        assert_eq!(early_path_action(&board, &state, &path, 0, here), None);
    }

    #[test]
    fn recovery_move_heads_for_the_target_tile() {
        let board = synthetic_board();
        // From tile (1,2) to dot at (1,1): the first step is up.
        let from = 2 * 7 + 1;
        let to = 1 * 7 + 1;
        assert_eq!(
            first_move_toward(&board, from, to),
            Some(Action::Up.as_u8())
        );
        // Off-path recovery toward a later path tile uses the same shortest route.
        let state = synthetic_state(&board);
        let path = vec![from, to];
        assert_eq!(
            recover_path_move(&board, &state, &path, from, 0, 0.0),
            Some(Action::Up.as_u8())
        );
    }

    #[test]
    fn rollout_is_deterministic_with_seed() {
        let board = synthetic_board();
        let state = synthetic_state(&board);
        let path = vec![2 * 7 + 1, 2 * 7 + 2, 2 * 7 + 3, 1 * 7 + 3];
        let config = RolloutConfig {
            steps: 10,
            sticky_prob: 0.25,
            seed: 123,
            ..Default::default()
        };
        let a = rollout_tile_path(&board, &state, &path, &config, None);
        let b = rollout_tile_path(&board, &state, &path, &config, None);
        assert_eq!(a.value, b.value);
        assert_eq!(a.steps, b.steps);
        assert_eq!(a.died, b.died);
    }
}
