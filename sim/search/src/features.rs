//! Rust-side features for the L21+ spatial prior/value model.
//!
//! The vector is four row-major planes (walls, dots/energizers, Pac-Man, ghosts) followed by
//! 130 normalized scalars covering state, action state, sub-tile positions, ghost headings and
//! status, timers and ghost-house counters.

use killscreen_sim_core::{Board, Direction, GhostStatus, State, Tile};

pub const GRID_CHANNELS: usize = 4;
pub const SCALAR_DIM: usize = 130;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActionContext {
    pub requested: u8,
    pub played: u8,
    pub sticky_override: bool,
}

fn clamp01(value: f32) -> f32 {
    value.clamp(0.0, 1.0)
}

fn direction_code(direction: Option<Direction>) -> usize {
    match direction {
        None => 0,
        Some(Direction::Up) => 1,
        Some(Direction::Down) => 2,
        Some(Direction::Left) => 3,
        Some(Direction::Right) => 4,
    }
}

fn push_direction(out: &mut Vec<f32>, direction: Option<Direction>) {
    let code = direction_code(direction);
    for index in 0..5 {
        out.push(f32::from(index == code));
    }
}

fn push_action(out: &mut Vec<f32>, action: u8) {
    for index in 0..5 {
        out.push(f32::from(action < 5 && index == action as usize));
    }
}

fn ghost_status_code(status: GhostStatus) -> f32 {
    match status {
        GhostStatus::Alive => 0.0,
        GhostStatus::Eyes => 1.0,
        GhostStatus::EnteringHouse => 2.0,
        GhostStatus::LeavingHouse => 3.0,
        GhostStatus::ReturningHome => 4.0,
    }
}

pub fn feature_dim(board: &Board) -> usize {
    GRID_CHANNELS * board.height as usize * board.width as usize + SCALAR_DIM
}

fn floor_tiles(board: &Board) -> Vec<(u16, u16)> {
    let mut tiles = Vec::new();
    for row in 0..board.height {
        for col in 0..board.width {
            let tile = board.tiles[row as usize * board.width as usize + col as usize];
            if matches!(tile, Tile::Floor | Tile::Dot | Tile::Energizer) {
                tiles.push((col, row));
            }
        }
    }
    tiles.sort_unstable();
    tiles
}

fn nearest_floor(board: &Board, floors: &[(u16, u16)], x: u16, y: u16) -> Option<(u16, u16)> {
    let (col, row) = board.tile_at_pixel(x, y);
    if col >= 0 && row >= 0 && (col as u16) < board.width && (row as u16) < board.height {
        let at = (col as u16, row as u16);
        if floors.binary_search(&at).is_ok() {
            return Some(at);
        }
    }
    floors
        .iter()
        .copied()
        .min_by_key(|(c, r)| (*c as i32 - col as i32).abs() + (*r as i32 - row as i32).abs())
}

fn eaten(board: &Board, state: &State, col: u16, row: u16) -> bool {
    let index = row as usize * board.width as usize + col as usize;
    let byte = index / 8;
    byte < state.eaten_mask.len() && (state.eaten_mask[byte] >> (index % 8)) & 1 != 0
}

/// Normalized scalar features, without the four spatial planes.
pub fn scalar_features(state: &State, context: ActionContext) -> Vec<f32> {
    let mut out = Vec::with_capacity(SCALAR_DIM);
    // Eight state scalars.
    out.push(clamp01(state.level as f32 / 20.0));
    out.push(clamp01(state.level_substate as f32 / 3.0));
    out.push(f32::from(state.death_flag != 0));
    out.push(clamp01(state.dots_eaten as f32 / 244.0));
    out.push(clamp01(state.dots_remaining as f32 / 244.0));
    out.push(clamp01(state.ghosts_eaten as f32 / 4.0));
    out.push(clamp01(state.lives as f32 / 4.0));
    out.push(clamp01(state.score as f32 / 10_000.0));
    // 22 current action-state values: desired, requested, played, override, pause, corner.
    push_direction(&mut out, state.pacman.desired);
    push_action(&mut out, context.requested);
    push_action(&mut out, context.played);
    out.push(f32::from(context.sticky_override));
    out.push(clamp01(state.pacman.pause_frames as f32 / 7.0));
    push_direction(&mut out, state.pacman.corner_from);
    // Ten Pac-Man extras: sub-tile position, heading, speed phase and pause flags.
    out.push(clamp01((state.pacman.x & 7) as f32 / 8.0));
    out.push(clamp01((state.pacman.y & 7) as f32 / 8.0));
    push_direction(&mut out, state.pacman.dir);
    out.push(clamp01(state.pacman.speed_phase as f32 / 16.0));
    out.push(f32::from(state.pacman.phase_hold));
    out.push(f32::from(state.pacman.pause_advances));
    // Eighteen values per ghost, four ghosts.
    for ghost in &state.ghosts {
        out.push(clamp01((ghost.x & 7) as f32 / 8.0));
        out.push(clamp01((ghost.y & 7) as f32 / 8.0));
        push_direction(&mut out, Some(ghost.dir));
        push_direction(&mut out, ghost.planned_dir);
        out.push(ghost_status_code(ghost.status) / 4.0);
        out.push(f32::from(ghost.frightened));
        out.push(f32::from(ghost.in_house));
        out.push(f32::from(ghost.released));
        out.push(clamp01(ghost.house_phase as f32 / 16.0));
        out.push(f32::from(ghost.in_tunnel));
    }
    // Eighteen global timer and ghost-house values.
    out.push(clamp01(state.mode_timer as f32 / 1024.0));
    out.push(clamp01(state.energizer_timer as f32 / 420.0));
    out.push((state.frame % 8) as f32 / 8.0);
    out.push(clamp01(state.ghost_sprite_clock as f32 / 8.0));
    out.push(clamp01(state.house_move_phase as f32 / 8.0));
    out.push(f32::from(state.elroy1));
    out.push(f32::from(state.elroy2));
    out.push(f32::from(state.elroy_suspended));
    out.push(clamp01(state.freeze_ticks as f32 / 64.0));
    out.push(f32::from(state.fruit_active));
    out.push(clamp01(state.fruit_timer as f32 / 600.0));
    out.push(clamp01(state.fruit_spawned as f32 / 2.0));
    out.push(clamp01(state.release.global_dot_counter as f32 / 244.0));
    out.push(clamp01(state.release.pinky_counter as f32 / 32.0));
    out.push(clamp01(state.release.inky_counter as f32 / 32.0));
    out.push(clamp01(state.release.clyde_counter as f32 / 32.0));
    out.push(f32::from(state.release.died_in_level));
    out.push(clamp01(state.release.home_timer as f32 / 256.0));
    debug_assert_eq!(out.len(), SCALAR_DIM);
    out
}

/// Four planes plus scalar features, in the order the spatial prior expects.
pub fn features(board: &Board, state: &State, context: ActionContext) -> Vec<f32> {
    let height = board.height as usize;
    let width = board.width as usize;
    let mut out = vec![0.0f32; GRID_CHANNELS * height * width];
    let walls = 0;
    let dots = height * width;
    let pacman = 2 * height * width;
    let ghosts = 3 * height * width;
    for row in 0..height {
        for col in 0..width {
            let at = row * width + col;
            let tile = board.tiles[at];
            let floor = matches!(tile, Tile::Floor | Tile::Dot | Tile::Energizer);
            out[walls + at] = if floor { 0.0 } else { 1.0 };
            if !eaten(board, state, col as u16, row as u16) {
                match tile {
                    Tile::Dot => out[dots + at] = 1.0,
                    Tile::Energizer => out[dots + at] = 2.0,
                    _ => {}
                }
            }
        }
    }
    if state.level_substate == 3 && state.death_flag == 0 {
        let floors = floor_tiles(board);
        if let Some((col, row)) = nearest_floor(board, &floors, state.pacman.x, state.pacman.y) {
            out[pacman + row as usize * width + col as usize] = 1.0;
        }
        for ghost in &state.ghosts {
            if let Some((col, row)) = nearest_floor(board, &floors, ghost.x, ghost.y) {
                let value = if ghost.frightened {
                    3.0
                } else if ghost.status == GhostStatus::Alive {
                    2.0
                } else {
                    4.0
                };
                let slot = ghosts + row as usize * width + col as usize;
                out[slot] = out[slot].max(value);
            }
        }
    }
    out.extend(scalar_features(state, context));
    out
}

fn to_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// Little-endian float32 bytes of `features`, for a PyTorch `frombuffer` in Python.
pub fn feature_bytes(board: &Board, state: &State, context: ActionContext) -> Vec<u8> {
    to_bytes(&features(board, state, context))
}

/// Little-endian float32 bytes of the scalar block only.
pub fn scalar_bytes(state: &State, context: ActionContext) -> Vec<u8> {
    to_bytes(&scalar_features(state, context))
}
