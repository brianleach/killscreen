use crate::board::{Board, Tile};

use crate::level::LevelParams;
use crate::state::{
    Action, Direction, Event, GhostState, GhostStatus, ModePhase, PacmanState, State, StepResult,
};

/// The engine. A state is plain data, so cloning a `Sim` is a save state.
#[derive(Clone, Debug)]
pub struct Sim {
    pub board: Board,
    pub params: LevelParams,
    pub state: State,
}

fn delta(dir: Direction) -> (i32, i32) {
    // Pixel/tile coordinates match the arcade RAM layout: x grows to the left
    // and y grows downward, with board columns increasing to the left.
    match dir {
        Direction::Up => (0, -1),
        Direction::Down => (0, 1),
        Direction::Left => (1, 0),
        Direction::Right => (-1, 0),
    }
}

fn opposite(dir: Direction) -> Direction {
    match dir {
        Direction::Up => Direction::Down,
        Direction::Down => Direction::Up,
        Direction::Left => Direction::Right,
        Direction::Right => Direction::Left,
    }
}

fn all_dirs() -> [Direction; 4] {
    [
        Direction::Up,
        Direction::Left,
        Direction::Down,
        Direction::Right,
    ]
}

fn default_speed_phase(units: u8) -> u8 {
    // Phase offsets checked against black-box play for the common speed rows.
    match units {
        8 => 8,  // 40%: half a pixel per frame, moving on even frames
        10 => 4, // 50%: 10/16, tunnel
        18 => 14,
        19 => 6,
        20 => 0,
        21 => 0,
        _ => 0,
    }
}

impl Sim {
    /// `display_level` is 1..=256. The state keeps the raw 0-based game level.
    pub fn new(board: Board, display_level: u8) -> Result<Self, String> {
        if board.tiles.len() != board.width as usize * board.height as usize {
            return Err("board tiles length does not match width * height".into());
        }
        if display_level == 0 {
            return Err("display level must be 1..=256".into());
        }
        let dots = board
            .tiles
            .iter()
            .filter(|tile| matches!(tile, Tile::Dot | Tile::Energizer))
            .count() as u16;
        let params = LevelParams::for_pacman(display_level);
        let ghost_house = board.ghost_house.clone();
        let mut ghosts: [GhostState; 4] = std::array::from_fn(|index| {
            let x = board.ghost_starts[index][0];
            let y = board.ghost_starts[index][1];
            let (col, row) = board.tile_at_pixel(x, y);
            let in_house = col >= ghost_house.min[0] as i16
                && col <= ghost_house.max[0] as i16
                && row >= ghost_house.min[1] as i16
                && row <= ghost_house.max[1] as i16;
            GhostState {
                x,
                y,
                dir: Direction::Left,
                status: if in_house {
                    GhostStatus::Alive
                } else {
                    GhostStatus::Alive
                },
                frightened: false,
                speed_phase: if in_house {
                    8
                } else {
                    default_speed_phase(params.ghost_speed / 5)
                },
                speed_units: if in_house { 8 } else { params.ghost_speed / 5 },
                in_house,
                planned_dir: None,
                normal_phase: default_speed_phase(params.ghost_speed / 5),
                normal_units: params.ghost_speed / 5,
                normal_s: if params.ghost_speed / 5 == 19 { 2 } else { 0 },
                in_tunnel: false,
                tunnel_edge: false,
                slow_remaining: 0,
                tunnel_shifted: false,
                slow_cooldown: false,
            }
        });
        // Set each ghost's initial facing: Blinky moves left out of his start;
        // ghosts in the house face along the path toward the exit.
        let exit_x = (ghost_house.exit[0] as i16 - board.tile_x_offset) * 8;
        for index in 0..4 {
            let g = &mut ghosts[index];
            if g.in_house {
                if g.x as i32 != exit_x as i32 {
                    g.dir = if (g.x as i32) < exit_x as i32 {
                        Direction::Left
                    } else {
                        Direction::Right
                    };
                } else {
                    g.dir = Direction::Up;
                }
            } else {
                g.dir = Direction::Left;
            }
        }
        let pac_units = params.pacman_speed / 5;
        let state = State {
            level: display_level.saturating_sub(1),
            lives: 3,
            dots_remaining: dots,
            dots_eaten: 0,
            pacman: PacmanState {
                x: board.pacman_start[0],
                y: board.pacman_start[1],
                dir: Some(Direction::Left),
                desired: None,
                speed_phase: default_speed_phase(pac_units),
                pause_frames: 0,
                corner_from: None,
                phase_hold: false,
                pause_advances: false,
            },
            ghosts,
            rng: 0x1a2b3c4d,
            ..State::default()
        };
        let mut sim = Self {
            params,
            board,
            state,
        };
        sim.release_initial_ghosts();
        Ok(sim)
    }

    fn release_initial_ghosts(&mut self) {
        // Level 1: Pinky 0, Inky 30, Clyde 60. Level 2: Pinky 0, Inky 0,
        // Clyde 50. Level 3+: all zero. Pinky always leaves immediately.
        let limits = [
            0u16,
            self.params.pinky_dot_limit,
            self.params.inky_dot_limit,
            self.params.clyde_dot_limit,
        ];
        for index in 1..4 {
            if self.state.ghosts[index].in_house
                && self.state.ghosts[index].status == GhostStatus::Alive
                && limits[index] == 0
            {
                self.begin_leaving_house(index);
            }
        }
    }

    fn begin_leaving_house(&mut self, index: usize) {
        let ghost_house = self.board.ghost_house.clone();
        let exit_x = (ghost_house.exit[0] as i16 - self.board.tile_x_offset) * 8;
        let g = &mut self.state.ghosts[index];
        g.in_house = true;
        g.status = GhostStatus::LeavingHouse;
        g.speed_units = 8; // 40% inside the house
        g.speed_phase = 8;
        g.planned_dir = None;
        if g.x as i32 != exit_x as i32 {
            g.dir = if (g.x as i32) < exit_x as i32 {
                Direction::Left
            } else {
                Direction::Right
            };
        } else {
            g.dir = Direction::Up;
        }
    }

    pub fn from_state(board: Board, state: State) -> Result<Self, String> {
        if board.tiles.len() != board.width as usize * board.height as usize {
            return Err("board tiles length does not match width * height".into());
        }
        let display_level = state.level.saturating_add(1);
        Ok(Self {
            params: LevelParams::for_pacman(display_level),
            board,
            state,
        })
    }

    pub fn board(&self) -> &Board {
        &self.board
    }

    pub fn state(&self) -> &State {
        &self.state
    }

    pub fn state_mut(&mut self) -> &mut State {
        &mut self.state
    }

    fn wrap_width(&self) -> i32 {
        self.board.width as i32 * 8
            + self
                .board
                .tunnel
                .as_ref()
                .map(|t| t.offscreen_pixels as i32)
                .unwrap_or(0)
    }

    fn tile_at(&self, x: u16, y: u16) -> (i16, i16) {
        let (col, row) = self.board.tile_at_pixel(x, y);
        (col, row)
    }

    fn tile_kind(&self, col: i16, row: i16) -> Tile {
        if col >= 0
            && row >= 0
            && (col as u16) < self.board.width
            && (row as u16) < self.board.height
        {
            self.board.tiles[row as usize * self.board.width as usize + col as usize]
        } else if let Some(tunnel) = &self.board.tunnel {
            if row as i32 == tunnel.row as i32 {
                Tile::Floor
            } else {
                Tile::Wall
            }
        } else {
            Tile::Wall
        }
    }

    fn pacman_walkable(&self, col: i16, row: i16) -> bool {
        matches!(
            self.tile_kind(col, row),
            Tile::Floor | Tile::Dot | Tile::Energizer
        )
    }

    fn ghost_walkable(&self, col: i16, row: i16, allow_house: bool) -> bool {
        let kind = self.tile_kind(col, row);
        match kind {
            Tile::Floor | Tile::Dot | Tile::Energizer => true,
            Tile::Door | Tile::House => allow_house,
            Tile::Wall => false,
        }
    }

    fn pixel_in_tunnel_row(&self, y: u16) -> bool {
        if let Some(tunnel) = &self.board.tunnel {
            let (_, row) = self.board.tile_at_pixel(0, y);
            row as i32 == tunnel.row as i32
        } else {
            false
        }
    }

    fn move_pixel(&self, x: u16, y: u16, dir: Direction, tunnel_wrap: bool) -> (u16, u16) {
        let (dx, dy) = delta(dir);
        let mut nx = x as i32 + dx;
        let mut ny = y as i32 + dy;
        let wrap = self.wrap_width();
        if tunnel_wrap && self.pixel_in_tunnel_row(y) {
            if nx < 0 {
                nx += wrap;
            } else if nx >= wrap {
                nx -= wrap;
            }
        }
        if nx < 0 {
            nx = 0;
        }
        if nx >= wrap {
            nx = wrap - 1;
        }
        if ny < 0 {
            ny = 0;
        }
        if ny > 255 {
            ny = 255;
        }
        (nx as u16, ny as u16)
    }

    fn is_tile_center(x: u16, y: u16) -> bool {
        (x & 7) == 4 && (y & 7) == 4
    }

    fn is_center_on_axis(x: u16, y: u16, dir: Direction) -> bool {
        match dir {
            Direction::Left | Direction::Right => (x & 7) == 4,
            Direction::Up | Direction::Down => (y & 7) == 4,
        }
    }

    fn can_pacman_move(&self, x: u16, y: u16, dir: Direction) -> bool {
        let (col, row) = self.tile_at(x, y);
        let (dc, dr) = delta(dir);
        let mut nc = col as i32 + dc;
        let nr = row as i32 + dr;
        // Tunnel wrap on the tunnel row.
        if let Some(tunnel) = &self.board.tunnel {
            if nr == tunnel.row as i32 && (nc < 0 || nc >= self.board.width as i32) {
                let w = self.board.width as i32;
                nc = ((nc % w) + w) % w;
            }
        }
        self.pacman_walkable(nc as i16, nr as i16)
    }

    fn dot_present(&self, col: i16, row: i16) -> bool {
        if col < 0
            || row < 0
            || (col as u16) >= self.board.width
            || (row as u16) >= self.board.height
        {
            return false;
        }
        let kind = self.board.tiles[row as usize * self.board.width as usize + col as usize];
        if !matches!(kind, Tile::Dot | Tile::Energizer) {
            return false;
        }
        let index = row as usize * self.board.width as usize + col as usize;
        let byte = index / 8;
        if byte < self.state.eaten_mask.len() {
            (self.state.eaten_mask[byte] >> (index % 8)) & 1 == 0
        } else {
            true
        }
    }

    fn mark_dot_eaten(&mut self, col: i16, row: i16) {
        let index = row as usize * self.board.width as usize + col as usize;
        let byte = index / 8;
        let need = (self.board.width as usize * self.board.height as usize + 7) / 8;
        if self.state.eaten_mask.len() < need {
            self.state.eaten_mask.resize(need, 0);
        }
        if byte < self.state.eaten_mask.len() {
            self.state.eaten_mask[byte] |= 1 << (index % 8);
        }
    }

    fn increment_elroy_for_dot(&mut self, col: i16, row: i16) {
        let kind = self.tile_kind(col, row);
        let _ = kind;
        if self.state.release.died_in_level {
            self.state.release.global_dot_counter =
                self.state.release.global_dot_counter.saturating_add(1);
            let g = self.state.release.global_dot_counter;
            if self.state.ghosts[1].in_house
                && self.state.ghosts[1].status == GhostStatus::Alive
                && g >= self.params.global_pinky_dots
            {
                self.begin_leaving_house(1);
            }
            if self.state.ghosts[2].in_house
                && self.state.ghosts[2].status == GhostStatus::Alive
                && g >= self.params.global_inky_dots
            {
                self.begin_leaving_house(2);
            }
            if self.state.ghosts[3].in_house
                && self.state.ghosts[3].status == GhostStatus::Alive
                && g >= self.params.global_clyde_dots
            {
                self.begin_leaving_house(3);
                self.state.release.died_in_level = false;
            }
        } else {
            // Only one personal counter is active at a time, in Pinky, Inky,
            // Clyde order.
            let waiting = (1..4).find(|&i| {
                self.state.ghosts[i].in_house && self.state.ghosts[i].status == GhostStatus::Alive
            });
            if let Some(index) = waiting {
                let counter = match index {
                    1 => &mut self.state.release.pinky_counter,
                    2 => &mut self.state.release.inky_counter,
                    _ => &mut self.state.release.clyde_counter,
                };
                *counter = counter.saturating_add(1);
                let value = *counter;
                let limit = match index {
                    1 => self.params.pinky_dot_limit,
                    2 => self.params.inky_dot_limit,
                    _ => self.params.clyde_dot_limit,
                };
                if value >= limit {
                    self.begin_leaving_house(index);
                }
            }
        }
    }

    fn update_elroy_flags(&mut self) {
        if self.state.elroy_suspended
            && !self.state.ghosts[3].in_house
            && self.state.ghosts[3].status == GhostStatus::Alive
        {
            self.state.elroy_suspended = false;
        }
        let remaining = self.state.dots_remaining;
        self.state.elroy1 = !self.state.elroy_suspended && remaining <= self.params.elroy1_dots;
        self.state.elroy2 = !self.state.elroy_suspended && remaining <= self.params.elroy2_dots;
    }

    fn pacman_try_turn(&mut self, desired: Direction) {
        let pac = &self.state.pacman;
        let Some(current) = pac.dir else {
            if self.can_pacman_move(pac.x, pac.y, desired) {
                self.state.pacman.dir = Some(desired);
            }
            return;
        };
        if desired == current || desired == opposite(current) {
            if desired == opposite(current) {
                self.state.pacman.dir = Some(desired);
                self.state.pacman.corner_from = None;
            }
            return;
        }
        if !self.can_pacman_move(pac.x, pac.y, desired) {
            return;
        }
        // Perpendicular turn: allowed near the tile centre, both before and
        // a little after it; cornering moves diagonally to the new centre line.
        let offset = match current {
            Direction::Left | Direction::Right => (pac.x & 7) as i32 - 4,
            Direction::Up | Direction::Down => (pac.y & 7) as i32 - 4,
        };
        let progress = match current {
            Direction::Left | Direction::Down => offset,
            Direction::Right | Direction::Up => -offset,
        };
        let distance = progress.abs();
        if distance <= 4 {
            self.state.pacman.corner_from = Some(current);
            self.state.pacman.dir = Some(desired);
        }
    }

    fn pacman_move_pixel(&mut self, events: &mut Vec<Event>) -> (bool, bool, bool) {
        // Returns (moved, energizer_eaten, dot_eaten).
        let mut energizer = false;
        let mut dot_eaten = false;
        let Some(dir) = self.state.pacman.dir else {
            return (false, false, false);
        };
        let x = self.state.pacman.x;
        let y = self.state.pacman.y;
        let tunnel_wrap = self.board.tunnel.is_some();
        if let Some(old) = self.state.pacman.corner_from {
            if Sim::is_center_on_axis(x, y, old) {
                self.state.pacman.corner_from = None;
            }
        }
        if let Some(old) = self.state.pacman.corner_from {
            // Diagonal cornering: one pixel in the new direction and one in
            // the old axis toward its centre line.
            let (ndx, ndy) = delta(dir);
            let (col, row) = self.tile_at(x, y);
            let (mut nc, nr) = (col as i32 + ndx, row as i32 + ndy);
            if let Some(tunnel) = &self.board.tunnel {
                if nr == tunnel.row as i32 && (nc < 0 || nc >= self.board.width as i32) {
                    let w = self.board.width as i32;
                    nc = ((nc % w) + w) % w;
                }
            }
            if !self.pacman_walkable(nc as i16, nr as i16) {
                self.state.pacman.corner_from = None;
                return (false, false, false);
            }
            let offset = match old {
                Direction::Left | Direction::Right => (x & 7) as i32 - 4,
                Direction::Up | Direction::Down => (y & 7) as i32 - 4,
            };
            let progress = match old {
                Direction::Left | Direction::Down => offset,
                Direction::Right | Direction::Up => -offset,
            };
            let old_step = if progress < 0 {
                Some(old)
            } else if progress > 0 {
                Some(opposite(old))
            } else {
                None
            };
            let (mut nx, mut ny) = self.move_pixel(x, y, dir, tunnel_wrap);
            if let Some(step) = old_step {
                let (ox, oy) = self.move_pixel(nx, ny, step, tunnel_wrap);
                nx = ox;
                ny = oy;
            }
            self.state.pacman.x = nx;
            self.state.pacman.y = ny;
            if Sim::is_center_on_axis(nx, ny, old) {
                self.state.pacman.corner_from = None;
            }
        } else {
            let can_move = if Self::is_tile_center(x, y) {
                self.can_pacman_move(x, y, dir)
            } else {
                true
            };
            if !can_move {
                return (false, false, false);
            }
            let (nx, ny) = self.move_pixel(x, y, dir, tunnel_wrap);
            self.state.pacman.x = nx;
            self.state.pacman.y = ny;
        }
        // Check for food in the new tile.
        let (col, row) = self.tile_at(self.state.pacman.x, self.state.pacman.y);
        if self.dot_present(col, row) {
            let kind = self.tile_kind(col, row);
            dot_eaten = true;
            self.mark_dot_eaten(col, row);
            self.state.dots_eaten = self.state.dots_eaten.saturating_add(1);
            self.state.dots_remaining = self.state.dots_remaining.saturating_sub(1);
            self.state.release.home_timer = 0;
            self.increment_elroy_for_dot(col, row);
            let old_score = self.state.score;
            match kind {
                Tile::Energizer => {
                    self.state.score = self.state.score.saturating_add(50);
                    events.push(Event::EnergizerEaten);
                    let fright = self.params.fright_frames;
                    self.state.energizer_timer = fright.saturating_mul(2);
                    self.state.ghosts_eaten = 0;
                    for index in 0..4 {
                        let is_alive = self.state.ghosts[index].status == GhostStatus::Alive;
                        if is_alive {
                            if fright > 0 {
                                self.state.ghosts[index].frightened = true;
                            }
                            self.state.ghost_reverse[index] = true;
                        }
                    }
                    self.state.ghost_freeze = 1;
                    energizer = true;
                }
                Tile::Dot => {
                    self.state.score = self.state.score.saturating_add(10);
                    events.push(Event::DotEaten);
                }
                _ => {}
            }
            if old_score < 10_000 && self.state.score >= 10_000 && !self.state.extra_life_awarded {
                self.state.lives = self.state.lives.saturating_add(1);
                self.state.extra_life_awarded = true;
            }
            if self.state.dots_remaining == 0 {
                events.push(Event::LevelCleared);
                self.state.done = true;
            }
        }
        (true, energizer, dot_eaten)
    }

    fn step_pacman(&mut self, action: Action, events: &mut Vec<Event>) -> bool {
        if self.state.done {
            return false;
        }
        // Movement uses the direction latched from the previous frame; the
        // input for this frame is latched after moving.
        if let Some(desired) = self.state.pacman.desired {
            if self.state.pacman.dir.is_none() {
                if self.can_pacman_move(self.state.pacman.x, self.state.pacman.y, desired) {
                    self.state.pacman.dir = Some(desired);
                }
            } else if self.state.pacman.dir == Some(opposite(desired)) {
                self.state.pacman.dir = Some(desired);
                self.state.pacman.corner_from = None;
            } else if self.state.pacman.dir != Some(desired) {
                self.pacman_try_turn(desired);
            }
        }
        if self.state.pacman.pause_frames > 0 {
            self.state.pacman.pause_frames -= 1;
            let units = self.params.pacman_speed / 5;
            if self.state.pacman.pause_advances {
                self.state.pacman.speed_phase =
                    ((self.state.pacman.speed_phase as u16 + units as u16) % 16) as u8;
            }
            if self.state.pacman.pause_frames == 0 {
                self.state.pacman.pause_advances = false;
            }
            if !self.state.pacman.pause_advances {
                self.state.pacman.desired = action.direction();
            }
            return false;
        }
        let speed = if self.state.energizer_timer > 0 && self.params.pacman_fright_speed > 0 {
            self.params.pacman_fright_speed
        } else {
            self.params.pacman_speed
        };
        let units = speed / 5;
        let raw = self.state.pacman.speed_phase as u16 + units as u16;
        let m = raw / 16;
        let rn = (raw % 16) as u8;
        let mut energizer = false;
        let mut mid_event = false;
        let mut last_event = false;
        let held = self.state.pacman.phase_hold;
        for pixel in 0..m {
            // Try a buffered turn before each pixel.
            if let Some(desired) = self.state.pacman.desired {
                if let Some(current) = self.state.pacman.dir {
                    if desired != current && self.state.pacman.corner_from.is_none() {
                        if desired == opposite(current) {
                            self.state.pacman.dir = Some(desired);
                        } else {
                            self.pacman_try_turn(desired);
                        }
                    }
                }
            }
            let (_did, en, ate) = self.pacman_move_pixel(events);
            if en {
                energizer = true;
            }
            if ate {
                if pixel + 1 < m {
                    mid_event = true;
                    break;
                }
                last_event = true;
            }
            if self.state.done {
                break;
            }
        }
        if mid_event {
            // A dot eaten before the frame's last pixel stops the remaining
            // motion and holds the speed phase for the next frame.
            self.state.pacman.speed_phase = rn;
            self.state.pacman.phase_hold = true;
        } else {
            if last_event {
                self.state.pacman.pause_frames = if energizer {
                    if rn <= 6 {
                        4
                    } else {
                        3
                    }
                } else {
                    1
                };
                self.state.pacman.pause_advances = energizer;
            }
            if !held {
                self.state.pacman.speed_phase = rn;
            }
            self.state.pacman.phase_hold = false;
        }
        if energizer {
            self.state.energizer_count = self.state.energizer_count.saturating_add(1);
            if self.state.energizer_count % 2 == 1 {
                let units = self.params.pacman_speed / 5;
                self.state.pacman.speed_phase =
                    ((self.state.pacman.speed_phase as u16 + units as u16) % 16) as u8;
            }
        }
        self.state.pacman.desired = action.direction();
        energizer
    }

    #[cfg(test)]
    fn ghost_target(&self, index: usize) -> (i16, i16) {
        let (gcol, grow) = {
            let ghost = &self.state.ghosts[index];
            self.tile_at(ghost.x, ghost.y)
        };
        self.ghost_target_at(index, gcol, grow)
    }

    fn ghost_target_at(&self, index: usize, gcol: i16, grow: i16) -> (i16, i16) {
        let pac = &self.state.pacman;
        let (pcol, prow) = self.tile_at(pac.x, pac.y);
        let dir = pac.dir.unwrap_or(Direction::Left);
        let (ddx, ddy) = delta(dir);
        let up_bug = if dir == Direction::Up { 1 } else { 0 };
        let scatter = self.board.scatter_targets[index];
        let ghost = &self.state.ghosts[index];
        if ghost.status == GhostStatus::Eyes
            || ghost.status == GhostStatus::EnteringHouse
            || ghost.status == GhostStatus::LeavingHouse
        {
            let exit = self.board.ghost_house.exit;
            return (exit[0] as i16, exit[1] as i16);
        }
        if ghost.frightened {
            return (pcol, prow);
        }
        if self.state.phase == ModePhase::Scatter {
            if index == 0 && (self.state.elroy1 || self.state.elroy2) {
                return (pcol, prow);
            }
            return (scatter[0], scatter[1]);
        }
        match index {
            0 => (pcol, prow),
            1 => (
                (pcol as i32 + 4 * (ddx + up_bug)) as i16,
                (prow as i32 + 4 * ddy) as i16,
            ),
            2 => {
                let (bcol, brow) = self.tile_at(self.state.ghosts[0].x, self.state.ghosts[0].y);
                let ax = pcol as i32 + 2 * (ddx + up_bug);
                let ay = prow as i32 + 2 * ddy;
                ((2 * ax - bcol as i32) as i16, (2 * ay - brow as i32) as i16)
            }
            _ => {
                let dx = gcol as i32 - pcol as i32;
                let dy = grow as i32 - prow as i32;
                if dx * dx + dy * dy > 64 {
                    (pcol, prow)
                } else {
                    (scatter[0], scatter[1])
                }
            }
        }
    }

    fn ghost_no_up(&self, col: i16, row: i16) -> bool {
        self.board
            .no_up_tiles
            .iter()
            .any(|&[c, r]| c as i16 == col && r as i16 == row)
    }

    fn ghost_legal_dirs(
        &self,
        index: usize,
        col: i16,
        row: i16,
        allow_house: bool,
        frightened: bool,
    ) -> Vec<Direction> {
        let mut dirs = Vec::with_capacity(4);
        let ghost = &self.state.ghosts[index];
        for dir in all_dirs() {
            if dir == opposite(ghost.dir) {
                continue;
            }
            if dir == Direction::Up
                && !frightened
                && ghost.status == GhostStatus::Alive
                && self.ghost_no_up(col, row)
            {
                continue;
            }
            let (dc, dr) = delta(dir);
            let mut nc = col as i32 + dc;
            let nr = row as i32 + dr;
            if let Some(tunnel) = &self.board.tunnel {
                if nr == tunnel.row as i32 && (nc < 0 || nc >= self.board.width as i32) {
                    let w = self.board.width as i32;
                    nc = ((nc % w) + w) % w;
                }
            }
            if self.ghost_walkable(nc as i16, nr as i16, allow_house) {
                dirs.push(dir);
            }
        }
        if dirs.is_empty() {
            // Dead end or forced reversal: the only way is back.
            dirs.push(opposite(ghost.dir));
        }
        dirs
    }

    fn ghost_choose_dir(&mut self, index: usize, col: i16, row: i16) -> Direction {
        let ghost = &self.state.ghosts[index];
        let allow_house =
            ghost.status == GhostStatus::Eyes || ghost.status == GhostStatus::EnteringHouse;
        let frightened = ghost.frightened;
        let dirs = self.ghost_legal_dirs(index, col, row, allow_house, frightened);
        if ghost.status == GhostStatus::Alive && frightened && dirs.len() > 1 {
            // Pseudo-random turn for frightened ghosts.
            let mut r = self
                .state
                .rng
                .wrapping_mul(1664525)
                .wrapping_add(1013904223);
            if r == 0 {
                r = 1;
            }
            self.state.rng = r;
            let pick = (r as usize) % dirs.len();
            return dirs[pick];
        }
        let target = self.ghost_target_at(index, col, row);
        let mut best = dirs[0];
        let mut best_dist = i32::MAX;
        for dir in dirs {
            let (dc, dr) = delta(dir);
            let mut nc = col as i32 + dc;
            let nr = row as i32 + dr;
            if let Some(tunnel) = &self.board.tunnel {
                if nr == tunnel.row as i32 && (nc < 0 || nc >= self.board.width as i32) {
                    let w = self.board.width as i32;
                    nc = ((nc % w) + w) % w;
                }
            }
            let dx = nc - target.0 as i32;
            let dy = nr - target.1 as i32;
            let dist = dx * dx + dy * dy;
            if dist < best_dist {
                best_dist = dist;
                best = dir;
            }
        }
        best
    }

    fn ghost_tunnel_slow(&self, x: u16, y: u16) -> bool {
        let Some(tunnel) = &self.board.tunnel else {
            return false;
        };
        let (col, row) = self.tile_at(x, y);
        if row as i32 != tunnel.row as i32 {
            return false;
        }
        if col < 0 || col >= self.board.width as i16 {
            return false;
        }
        let left = tunnel.left_col as i16;
        let right = tunnel.right_col as i16;
        (col >= left && col <= left + 4) || (col >= right - 4 && col <= right)
    }

    fn ghost_speed_percent(&self, index: usize, tunnel_slow: bool) -> u8 {
        let ghost = &self.state.ghosts[index];
        if ghost.status == GhostStatus::Eyes
            || ghost.status == GhostStatus::EnteringHouse
            || ghost.status == GhostStatus::LeavingHouse
            || ghost.in_house
        {
            if ghost.in_house || ghost.status == GhostStatus::LeavingHouse {
                return 40;
            }
            return 100;
        }
        if tunnel_slow {
            return self.params.tunnel_speed;
        }
        if ghost.frightened {
            return if self.params.ghost_fright_speed > 0 {
                self.params.ghost_fright_speed
            } else {
                self.params.ghost_speed
            };
        }
        if index == 0 && !self.state.elroy_suspended {
            if self.state.elroy2 {
                return self.params.elroy2_speed;
            }
            if self.state.elroy1 {
                return self.params.elroy1_speed;
            }
        }
        self.params.ghost_speed
    }

    fn ghost_house_step(&mut self, index: usize, pixels: u16) {
        let ghost_house = self.board.ghost_house.clone();
        let exit_x = (ghost_house.exit[0] as i16 - self.board.tile_x_offset) * 8 as i16;
        let exit_y = self
            .board
            .pixel_at_tile(ghost_house.exit[0], ghost_house.exit[1])
            .1;
        let mid_row = ((ghost_house.min[1] as u16 + ghost_house.max[1] as u16) / 2) as u16;
        let center_y = self.board.pixel_at_tile(ghost_house.min[0], mid_row).1;
        let mut remaining = pixels;
        while remaining > 0 {
            if !self.state.ghosts[index].in_house {
                break;
            }
            let (gx, gy) = (self.state.ghosts[index].x, self.state.ghosts[index].y);
            if gx as i32 != exit_x as i32 {
                let dir = if (gx as i32) < exit_x as i32 {
                    Direction::Left
                } else {
                    Direction::Right
                };
                let (nx, ny) = self.move_pixel(gx, gy, dir, false);
                let g = &mut self.state.ghosts[index];
                g.dir = dir;
                g.x = nx;
                g.y = ny;
            } else if gy as i32 > exit_y as i32 {
                let (nx, ny) = self.move_pixel(gx, gy, Direction::Up, false);
                let g = &mut self.state.ghosts[index];
                g.dir = Direction::Up;
                g.x = nx;
                g.y = ny;
                if ny <= exit_y {
                    g.in_house = false;
                    g.status = GhostStatus::Alive;
                    g.dir = Direction::Left;
                    g.x = exit_x as u16;
                    g.y = exit_y;
                    g.speed_units = 0;
                    g.speed_phase = 0;
                    break;
                }
            } else {
                // Reached the exit tile above the door.
                let g = &mut self.state.ghosts[index];
                g.in_house = false;
                g.status = GhostStatus::Alive;
                g.dir = Direction::Left;
                g.x = exit_x as u16;
                g.y = exit_y;
                g.speed_units = 0;
                g.speed_phase = 0;
                break;
            }
            let _ = center_y;
            remaining -= 1;
        }
    }

    fn ghost_maze_step(&mut self, index: usize, pixels: u16, allow_house: bool, clamp_slow: bool) {
        let mut remaining = pixels;
        while remaining > 0 {
            let (x, y) = {
                let g = &self.state.ghosts[index];
                (g.x, g.y)
            };
            if Self::is_tile_center(x, y) {
                let (col, row) = self.tile_at(x, y);
                let mut dir = self.state.ghosts[index].dir;
                if self.state.ghost_reverse[index] {
                    let rev = opposite(dir);
                    let (dc, dr) = delta(rev);
                    let mut nc = col as i32 + dc;
                    let nr = row as i32 + dr;
                    if let Some(tunnel) = &self.board.tunnel {
                        if nr == tunnel.row as i32 && (nc < 0 || nc >= self.board.width as i32) {
                            let w = self.board.width as i32;
                            nc = ((nc % w) + w) % w;
                        }
                    }
                    if self.ghost_walkable(nc as i16, nr as i16, allow_house) {
                        dir = rev;
                        self.state.ghost_reverse[index] = false;
                        self.state.ghosts[index].planned_dir = None;
                    } else {
                        self.state.ghost_reverse[index] = false;
                        dir = self.ghost_choose_dir(index, col, row);
                    }
                } else if let Some(planned) = self.state.ghosts[index].planned_dir.take() {
                    let (dc, dr) = delta(planned);
                    let mut nc = col as i32 + dc;
                    let nr = row as i32 + dr;
                    if let Some(tunnel) = &self.board.tunnel {
                        if nr == tunnel.row as i32 && (nc < 0 || nc >= self.board.width as i32) {
                            let w = self.board.width as i32;
                            nc = ((nc % w) + w) % w;
                        }
                    }
                    if planned != opposite(self.state.ghosts[index].dir)
                        && self.ghost_walkable(nc as i16, nr as i16, allow_house)
                    {
                        dir = planned;
                    } else {
                        dir = self.ghost_choose_dir(index, col, row);
                    }
                } else {
                    dir = self.ghost_choose_dir(index, col, row);
                }
                self.state.ghosts[index].dir = dir;
                let (dc, dr) = delta(dir);
                let mut nc = col as i32 + dc;
                let nr = row as i32 + dr;
                if let Some(tunnel) = &self.board.tunnel {
                    if nr == tunnel.row as i32 && (nc < 0 || nc >= self.board.width as i32) {
                        let w = self.board.width as i32;
                        nc = ((nc % w) + w) % w;
                    }
                }
                if self.ghost_walkable(nc as i16, nr as i16, allow_house) {
                    let saved_dir = self.state.ghosts[index].dir;
                    self.state.ghosts[index].dir = dir;
                    let planned = self.ghost_choose_dir(index, nc as i16, nr as i16);
                    self.state.ghosts[index].planned_dir = Some(planned);
                    self.state.ghosts[index].dir = saved_dir;
                }
            }
            let ghost = &self.state.ghosts[index];
            let dir = ghost.dir;
            let tunnel_wrap = self.board.tunnel.is_some();
            let (nx, ny) = self.move_pixel(ghost.x, ghost.y, dir, tunnel_wrap);
            self.state.ghosts[index].x = nx;
            self.state.ghosts[index].y = ny;
            if clamp_slow && self.ghost_tunnel_slow(nx, ny) {
                break;
            }
            remaining -= 1;
        }
    }

    fn step_ghosts(&mut self, _events: &mut Vec<Event>, elroy_changed: bool) {
        let freeze_frame = self.state.ghost_freeze > 0;
        if freeze_frame {
            self.state.ghost_freeze -= 1;
        }
        for index in 0..4 {
            let skip_freeze =
                freeze_frame && (elroy_changed || self.state.ghosts[index].normal_s == 3);
            let blinky_elroy_freeze = freeze_frame && elroy_changed && index == 0;
            let apply_freeze = freeze_frame && !skip_freeze && !blinky_elroy_freeze;
            let mut freeze_phase = [0u8; 4];
            if apply_freeze || blinky_elroy_freeze {
                freeze_phase[index] = self.state.ghosts[index].normal_phase;
                if !blinky_elroy_freeze {
                    self.ghost_shift_s(index, 2);
                }
            }
            let in_house = self.state.ghosts[index].in_house;
            let status = self.state.ghosts[index].status;
            let normal_units = self.ghost_normal_units(index);
            let mut slow_active = self.state.ghosts[index].slow_remaining > 0;
            let in_slow_zone =
                self.ghost_tunnel_slow(self.state.ghosts[index].x, self.state.ghosts[index].y);
            if !in_slow_zone {
                self.state.ghosts[index].slow_cooldown = false;
            }
            if !apply_freeze
                && !blinky_elroy_freeze
                && !in_house
                && status == GhostStatus::Alive
                && !slow_active
                && !self.state.ghosts[index].slow_cooldown
                && in_slow_zone
            {
                let np_before = self.state.ghosts[index].normal_phase;
                let entry_phase = (np_before as i32 - normal_units as i32).rem_euclid(16);
                let p0 = if entry_phase <= 1 { 0 } else { 4 };
                if !self.state.ghosts[index].tunnel_shifted {
                    self.ghost_shift_s(index, 3);
                    self.state.ghosts[index].tunnel_shifted = true;
                }
                let ghost = &mut self.state.ghosts[index];
                ghost.slow_remaining = 63;
                ghost.speed_phase = p0;
                ghost.speed_units = 10;
                slow_active = true;
            }
            let units = if apply_freeze {
                self.state.ghosts[index].speed_units
            } else {
                self.ghost_speed_percent(index, slow_active) / 5
            };
            let use_normal = !in_house
                && status == GhostStatus::Alive
                && !slow_active
                && !self.state.ghosts[index].frightened;
            let (phase, phase_units) = if blinky_elroy_freeze {
                (freeze_phase[index], normal_units)
            } else if apply_freeze {
                if use_normal {
                    (freeze_phase[index], normal_units)
                } else {
                    (self.state.ghosts[index].speed_phase, units)
                }
            } else if use_normal {
                (self.state.ghosts[index].normal_phase, normal_units)
            } else if slow_active {
                (self.state.ghosts[index].speed_phase, 10)
            } else {
                {
                    let ghost = &mut self.state.ghosts[index];
                    if ghost.speed_units != units {
                        ghost.speed_units = units;
                        ghost.speed_phase = default_speed_phase(units);
                    }
                }
                (self.state.ghosts[index].speed_phase, units)
            };
            let raw = phase as u16 + phase_units as u16;
            let m = if apply_freeze || blinky_elroy_freeze {
                (raw / 16).saturating_sub(1) as u16
            } else {
                (raw / 16) as u16
            };
            let rn = (raw % 16) as u8;
            if in_house || status == GhostStatus::LeavingHouse {
                self.ghost_house_step(index, m);
            } else {
                let allow_house =
                    status == GhostStatus::Eyes || status == GhostStatus::EnteringHouse;
                if status == GhostStatus::EnteringHouse {
                    let ghost_house = self.board.ghost_house.clone();
                    let exit_x = (ghost_house.exit[0] as i16 - self.board.tile_x_offset) * 8;
                    let mid_row =
                        ((ghost_house.min[1] as u16 + ghost_house.max[1] as u16) / 2) as u16;
                    let center_y = self.board.pixel_at_tile(ghost_house.min[0], mid_row).1;
                    let mut remaining = m;
                    while remaining > 0 {
                        let gy = self.state.ghosts[index].y;
                        self.state.ghosts[index].x = exit_x as u16;
                        if gy < center_y {
                            let (nx, ny) =
                                self.move_pixel(exit_x as u16, gy, Direction::Down, false);
                            let g = &mut self.state.ghosts[index];
                            g.dir = Direction::Down;
                            g.x = nx;
                            g.y = ny;
                        } else {
                            let g = &mut self.state.ghosts[index];
                            g.status = GhostStatus::LeavingHouse;
                            g.in_house = true;
                            g.frightened = false;
                            g.speed_units = 8;
                            g.speed_phase = 8;
                            break;
                        }
                        remaining -= 1;
                    }
                } else {
                    let clamp_slow = !apply_freeze
                        && !blinky_elroy_freeze
                        && !slow_active
                        && status == GhostStatus::Alive
                        && !self.state.ghosts[index].frightened;
                    self.ghost_maze_step(index, m, allow_house, clamp_slow);
                    let status = self.state.ghosts[index].status;
                    if status == GhostStatus::Eyes {
                        let exit = self.board.ghost_house.exit;
                        let (col, row) =
                            self.tile_at(self.state.ghosts[index].x, self.state.ghosts[index].y);
                        if col == exit[0] as i16 && row == exit[1] as i16 {
                            self.state.ghosts[index].status = GhostStatus::EnteringHouse;
                        }
                    }
                }
            }
            if apply_freeze {
                let ghost = &mut self.state.ghosts[index];
                let np = ghost.normal_phase as u16 + normal_units as u16;
                ghost.normal_phase = (np % 16) as u8;
                let sp = ghost.speed_phase as u16 + ghost.speed_units as u16;
                ghost.speed_phase = (sp % 16) as u8;
                ghost.normal_units = normal_units;
            } else if blinky_elroy_freeze {
                let ghost = &mut self.state.ghosts[index];
                let p = freeze_phase[index].wrapping_sub(1);
                ghost.normal_phase = p;
                ghost.speed_phase = p;
                ghost.speed_units = normal_units;
                ghost.normal_units = normal_units;
            } else if use_normal {
                if skip_freeze {
                    self.state.ghosts[index].normal_phase = rn;
                    self.ghost_shift_s(index, 2);
                    let g = &mut self.state.ghosts[index];
                    let p = g.normal_phase;
                    g.speed_units = normal_units;
                    g.speed_phase = p;
                    g.normal_units = normal_units;
                } else {
                    self.state.ghosts[index].normal_phase = rn;
                    self.state.ghosts[index].speed_units = normal_units;
                    self.state.ghosts[index].speed_phase = rn;
                    self.state.ghosts[index].normal_units = normal_units;
                }
            } else if slow_active {
                self.state.ghosts[index].speed_phase = rn;
                let stored_units = (self.params.ghost_speed / 5) as u8;
                let np = self.state.ghosts[index].normal_phase as u16 + stored_units as u16;
                self.state.ghosts[index].normal_phase = (np % 16) as u8;
                let ghost = &mut self.state.ghosts[index];
                ghost.slow_remaining = ghost.slow_remaining.saturating_sub(1);
                if ghost.slow_remaining == 0 {
                    ghost.speed_units = normal_units;
                    ghost.slow_cooldown = true;
                }
            } else {
                self.state.ghosts[index].speed_phase = rn;
                let np = self.state.ghosts[index].normal_phase as u16 + normal_units as u16;
                self.state.ghosts[index].normal_phase = (np % 16) as u8;
                self.state.ghosts[index].normal_units = normal_units;
            }
        }
    }

    fn ghost_normal_units(&self, index: usize) -> u8 {
        let ghost = &self.state.ghosts[index];
        if index == 0 && !self.state.elroy_suspended && !ghost.in_house {
            if self.state.elroy2 {
                return self.params.elroy2_speed / 5;
            }
            if self.state.elroy1 {
                return self.params.elroy1_speed / 5;
            }
        }
        self.params.ghost_speed / 5
    }

    fn ghost_shift_s(&mut self, index: usize, delta: i32) {
        let g = &mut self.state.ghosts[index];
        let old = g.normal_s as i32;
        let new = ((old + delta).rem_euclid(5)) as u8;
        let ds = new as i32 - old;
        g.normal_s = new;
        let step = ((self.params.ghost_speed / 5) % 16) as i32;
        g.normal_phase = ((g.normal_phase as i32 + step * ds).rem_euclid(16)) as u8;
    }

    fn reset_after_death(&mut self) {
        let ghost_house = self.board.ghost_house.clone();
        let exit_x = (ghost_house.exit[0] as i16 - self.board.tile_x_offset) * 8;
        let pac_units = self.params.pacman_speed / 5;
        self.state.pacman = PacmanState {
            x: self.board.pacman_start[0],
            y: self.board.pacman_start[1],
            dir: Some(Direction::Left),
            desired: None,
            speed_phase: default_speed_phase(pac_units),
            pause_frames: 0,
            corner_from: None,
            phase_hold: false,
            pause_advances: false,
        };
        for index in 0..4 {
            let x = self.board.ghost_starts[index][0];
            let y = self.board.ghost_starts[index][1];
            let (col, row) = self.board.tile_at_pixel(x, y);
            let in_house = col >= ghost_house.min[0] as i16
                && col <= ghost_house.max[0] as i16
                && row >= ghost_house.min[1] as i16
                && row <= ghost_house.max[1] as i16;
            let g = &mut self.state.ghosts[index];
            g.x = x;
            g.y = y;
            g.in_house = in_house;
            g.status = GhostStatus::Alive;
            g.frightened = false;
            g.planned_dir = None;
            g.normal_units = self.params.ghost_speed / 5;
            g.normal_phase = default_speed_phase(g.normal_units);
            g.normal_s = if g.normal_units == 19 { 2 } else { 0 };
            g.in_tunnel = false;
            g.tunnel_edge = false;
            g.slow_remaining = 0;
            g.tunnel_shifted = false;
            g.slow_cooldown = false;
            if in_house {
                g.speed_units = 8;
                g.speed_phase = 8;
                if x as i32 != exit_x as i32 {
                    g.dir = if (x as i32) < exit_x as i32 {
                        Direction::Left
                    } else {
                        Direction::Right
                    };
                } else {
                    g.dir = Direction::Up;
                }
            } else {
                g.speed_units = self.params.ghost_speed / 5;
                g.speed_phase = default_speed_phase(g.speed_units);
                g.dir = Direction::Left;
            }
        }
        self.state.mode_timer = 0;
        self.state.energizer_timer = 0;
        self.state.ghosts_eaten = 0;
        self.state.phase = ModePhase::Scatter;
        self.state.release.died_in_level = true;
        self.state.release.global_dot_counter = 0;
        self.state.release.home_timer = 0;
        self.state.elroy_suspended = true;
        self.state.elroy1 = false;
        self.state.elroy2 = false;
        self.state.ghost_reverse = [false; 4];
        self.state.ghost_freeze = 0;
    }

    fn check_collisions(&mut self, events: &mut Vec<Event>) {
        if self.state.done {
            return;
        }
        let (pcol, prow) = self.tile_at(self.state.pacman.x, self.state.pacman.y);
        for index in 0..4 {
            let ghost = &self.state.ghosts[index];
            if ghost.status != GhostStatus::Alive || ghost.in_house {
                continue;
            }
            let (gcol, grow) = self.tile_at(ghost.x, ghost.y);
            if gcol != pcol || grow != prow {
                continue;
            }
            if ghost.frightened {
                let points = 200u32 << self.state.ghosts_eaten.min(3);
                self.state.score = self.state.score.saturating_add(points);
                self.state.ghosts_eaten = self.state.ghosts_eaten.saturating_add(1);
                let old_score = self.state.score - points;
                if old_score < 10_000
                    && self.state.score >= 10_000
                    && !self.state.extra_life_awarded
                {
                    self.state.lives = self.state.lives.saturating_add(1);
                    self.state.extra_life_awarded = true;
                }
                events.push(Event::GhostEaten { index });
                let g = &mut self.state.ghosts[index];
                g.status = GhostStatus::Eyes;
                g.planned_dir = None;
                g.in_house = false;
            } else {
                events.push(Event::PacmanDied);
                self.state.lives = self.state.lives.saturating_sub(1);
                if self.state.lives == 0 {
                    self.state.done = true;
                } else {
                    self.reset_after_death();
                }
                return;
            }
        }
    }

    /// Advance one frame.
    pub fn step_frame(&mut self, action: Action) -> StepResult {
        if self.state.done {
            return StepResult::empty(true);
        }
        let mut events = Vec::new();
        self.state.frame += 1;

        // Fright timer counts down by two per frame, matching the game RAM.
        if self.state.energizer_timer > 0 {
            self.state.energizer_timer = self.state.energizer_timer.saturating_sub(2);
            if self.state.energizer_timer == 0 {
                for ghost in &mut self.state.ghosts {
                    ghost.frightened = false;
                }
                self.state.ghosts_eaten = 0;
            }
        }
        if self.state.energizer_timer == 0 {
            let old_phase = self.state.phase;
            self.state.mode_timer = self.state.mode_timer.saturating_add(1);
            let (phase, _) = self.params.phase_at(self.state.mode_timer);
            if phase != old_phase {
                self.state.phase = phase;
                for index in 0..4 {
                    let ghost = &self.state.ghosts[index];
                    if ghost.status == GhostStatus::Alive && !ghost.in_house {
                        self.state.ghost_reverse[index] = true;
                    }
                }
            }
        }

        // No-dot release timer runs every frame unless a dot resets it.
        let home_limit = self.params.home_timer_frames;
        if home_limit > 0 {
            self.state.release.home_timer = self.state.release.home_timer.saturating_add(1);
            if self.state.release.home_timer >= home_limit {
                self.state.release.home_timer = 0;
                let waiting = (1..4).find(|&i| {
                    self.state.ghosts[i].in_house
                        && self.state.ghosts[i].status == GhostStatus::Alive
                });
                if let Some(index) = waiting {
                    self.begin_leaving_house(index);
                }
            }
        }

        let old_elroy1 = self.state.elroy1;
        let old_elroy2 = self.state.elroy2;
        let _energizer = self.step_pacman(action, &mut events);
        self.update_elroy_flags();
        let elroy_changed = self.state.elroy1 != old_elroy1 || self.state.elroy2 != old_elroy2;
        self.step_ghosts(&mut events, elroy_changed);
        self.check_collisions(&mut events);
        StepResult {
            events,
            done: self.state.done,
        }
    }

    /// Hold one action for `frames` frames, matching the env's frame_skip step.
    pub fn step(&mut self, action: Action, frames: u8) -> StepResult {
        let mut events = Vec::new();
        let mut done = self.state.done;
        for _ in 0..frames {
            let result = self.step_frame(action);
            events.extend(result.events);
            done = result.done;
            if done {
                break;
            }
        }
        StepResult { events, done }
    }

    pub fn to_state_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.state).map_err(|e| e.to_string())
    }

    pub fn from_json(board_json: &str, state_json: &str) -> Result<Self, String> {
        let board = Board::from_json(board_json)?;
        let state: State = serde_json::from_str(state_json).map_err(|e| e.to_string())?;
        Self::from_state(board, state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Board, GhostHouse, Tile, Tunnel};

    fn test_board() -> Board {
        // Cross-shaped board with the centre at tile (5, 5).
        let mut tiles = vec![Tile::Wall; 12 * 10];
        for c in 0..12 {
            tiles[5 * 12 + c] = Tile::Floor;
        }
        for r in 0..10 {
            tiles[r * 12 + 5] = Tile::Floor;
        }
        Board {
            width: 12,
            height: 10,
            tiles,
            tile_x_offset: 0,
            tile_y_offset: 0,
            pacman_start: [44, 44],
            ghost_starts: [[44, 4], [4, 4], [84, 4], [84, 76]],
            ghost_house: GhostHouse {
                door: [11, 9],
                exit: [11, 8],
                min: [10, 8],
                max: [11, 9],
            },
            tunnel: None,
            no_up_tiles: Vec::new(),
            scatter_targets: [[0, 0], [11, 0], [0, 9], [11, 9]],
        }
    }

    fn place_pacman(sim: &mut Sim, col: i16, row: i16, dir: Direction) {
        sim.state.pacman.x = (col * 8 + 4) as u16;
        sim.state.pacman.y = (row * 8 + 4) as u16;
        sim.state.pacman.dir = Some(dir);
    }

    fn place_ghost(sim: &mut Sim, index: usize, col: i16, row: i16) {
        sim.state.ghosts[index].x = (col * 8 + 4) as u16;
        sim.state.ghosts[index].y = (row * 8 + 4) as u16;
        sim.state.ghosts[index].in_house = false;
        sim.state.ghosts[index].status = GhostStatus::Alive;
    }

    #[test]
    fn pinky_and_inky_have_the_upward_target_bug() {
        let mut sim = Sim::new(test_board(), 1).unwrap();
        sim.state.phase = ModePhase::Chase;
        place_pacman(&mut sim, 5, 5, Direction::Up);
        // Board columns increase to the left, so Up+Left is (+4 columns, -4 rows).
        assert_eq!(sim.ghost_target(1), (9, 1));
        // Inky doubles the vector from Blinky (tile 5, 2) to two ahead (7, 3).
        place_ghost(&mut sim, 0, 5, 2);
        let two_ahead = (7, 3);
        let blinky = (5, 2);
        assert_eq!(
            sim.ghost_target(2),
            (2 * two_ahead.0 - blinky.0, 2 * two_ahead.1 - blinky.1)
        );
    }

    #[test]
    fn scatter_targets_and_clyde_distance_rule() {
        let mut sim = Sim::new(test_board(), 1).unwrap();
        sim.state.phase = ModePhase::Scatter;
        place_pacman(&mut sim, 5, 5, Direction::Left);
        place_ghost(&mut sim, 0, 1, 1);
        place_ghost(&mut sim, 1, 1, 1);
        place_ghost(&mut sim, 2, 1, 1);
        place_ghost(&mut sim, 3, 1, 1);
        assert_eq!(sim.ghost_target(0), (0, 0));
        assert_eq!(sim.ghost_target(1), (11, 0));
        assert_eq!(sim.ghost_target(2), (0, 9));
        assert_eq!(sim.ghost_target(3), (11, 9));
        // Clyde far from Pac-Man chases him, close returns to his corner.
        sim.state.phase = ModePhase::Chase;
        place_pacman(&mut sim, 11, 0, Direction::Down);
        place_ghost(&mut sim, 3, 0, 0);
        assert_eq!(sim.ghost_target(3), (11, 0));
        place_pacman(&mut sim, 5, 5, Direction::Down);
        place_ghost(&mut sim, 3, 5, 5);
        assert_eq!(sim.ghost_target(3), (11, 9));
    }

    #[test]
    fn elroy_blinky_chases_during_scatter() {
        let mut sim = Sim::new(test_board(), 21).unwrap();
        sim.state.phase = ModePhase::Scatter;
        sim.state.elroy1 = true;
        place_pacman(&mut sim, 5, 5, Direction::Down);
        assert_eq!(sim.ghost_target(0), (5, 5));
    }

    #[test]
    fn ghost_turns_choose_the_closest_target_with_up_left_down_ties() {
        let mut sim = Sim::new(test_board(), 1).unwrap();
        place_ghost(&mut sim, 0, 5, 5);
        sim.state.ghosts[0].dir = Direction::Right;
        place_pacman(&mut sim, 5, 0, Direction::Up);
        sim.state.phase = ModePhase::Chase;
        let dir = sim.ghost_choose_dir(0, 5, 5);
        assert_eq!(dir, Direction::Up);
        sim.board.no_up_tiles.push([5, 5]);
        let dir = sim.ghost_choose_dir(0, 5, 5);
        assert_ne!(dir, Direction::Up);
    }
    #[test]
    fn tunnel_slow_entry_clamps_and_runs_63_frames() {
        let mut board = test_board();
        board.tunnel = Some(Tunnel {
            row: 5,
            left_col: 0,
            right_col: 11,
            offscreen_pixels: 0,
        });
        // Keep Pac-Man pinned in a dead-end tile away from the ghost.
        board.pacman_start = [44, 76];
        let mut sim = Sim::new(board, 21).unwrap();
        sim.state.elroy_suspended = true;
        {
            let g = &mut sim.state.ghosts[0];
            g.x = 40;
            g.y = 44;
            g.dir = Direction::Right;
            g.in_house = false;
            g.status = GhostStatus::Alive;
            g.frightened = false;
            g.planned_dir = None;
            g.normal_phase = 14;
            g.normal_units = 19;
            g.normal_s = 2;
            g.speed_phase = 14;
            g.speed_units = 19;
            g.slow_remaining = 0;
            g.slow_cooldown = false;
            g.tunnel_shifted = false;
        }
        sim.step_frame(Action::Noop);
        let g = &sim.state.ghosts[0];
        // Normal move of two pixels stops at the first slow pixel.
        assert_eq!((g.x, g.y), (39, 44));
        assert_eq!(g.normal_phase, 1);
        assert_eq!(g.slow_remaining, 0);
        assert!(!g.tunnel_shifted);

        sim.step_frame(Action::Noop);
        let g = &sim.state.ghosts[0];
        // Slow phase resets to 4; the one-time tunnel shift moves s 2 -> 0.
        assert_eq!((g.x, g.y), (39, 44));
        assert_eq!(g.speed_phase, 14);
        assert_eq!(g.normal_phase, 14);
        assert_eq!(g.normal_s, 0);
        assert_eq!(g.speed_units, 10);
        assert_eq!(g.slow_remaining, 62);
        assert!(g.tunnel_shifted);

        for _ in 0..62 {
            sim.step_frame(Action::Noop);
        }
        let g = &sim.state.ghosts[0];
        assert_eq!(g.slow_remaining, 0);
        assert!(g.slow_cooldown);
        assert_ne!(g.speed_units, 10);
        // 63 slow frames at p0=4 move 39 pixels.
        assert_eq!(g.x, 0);
        assert_eq!(g.y, 44);
    }

    #[test]
    fn tunnel_shift_uses_base_ghost_speed_step() {
        let mut sim = Sim::new(test_board(), 21).unwrap();
        {
            let g = &mut sim.state.ghosts[0];
            g.normal_units = 20;
            g.normal_s = 4;
            g.normal_phase = 14;
        }
        sim.ghost_shift_s(0, 2);
        let g = &sim.state.ghosts[0];
        assert_eq!(g.normal_s, 1);
        assert_eq!(g.normal_phase, 5);
    }

    #[test]
    fn clyde_distance_uses_the_tile_being_decided_for() {
        let mut sim = Sim::new(test_board(), 21).unwrap();
        sim.state.phase = ModePhase::Chase;
        sim.state.ghosts[3].status = GhostStatus::Alive;
        sim.state.ghosts[3].in_house = false;
        place_pacman(&mut sim, 0, 0, Direction::Down);
        // Far from Pac-Man: chase target.
        assert_eq!(sim.ghost_target_at(3, 11, 9), (0, 0));
        // Within eight tiles: scatter corner.
        assert_eq!(sim.ghost_target_at(3, 0, 0), (11, 9));
    }

    #[test]
    fn energizer_freeze_skips_for_speed_state_three() {
        for (s, expected_moved) in [(2u8, 1u16), (3u8, 2u16)] {
            let mut sim = Sim::new(test_board(), 21).unwrap();
            {
                let g = &mut sim.state.ghosts[0];
                g.x = 44;
                g.y = 44;
                g.dir = Direction::Right;
                g.in_house = false;
                g.status = GhostStatus::Alive;
                g.frightened = false;
                g.planned_dir = None;
                g.normal_phase = 13;
                g.normal_units = 19;
                g.normal_s = s;
                g.speed_phase = 13;
                g.speed_units = 19;
            }
            sim.state.ghost_freeze = 1;
            sim.step_ghosts(&mut Vec::new(), false);
            let g = &sim.state.ghosts[0];
            let moved = (g.x as i32 - 44).unsigned_abs() + (g.y as i32 - 44).unsigned_abs();
            assert_eq!(moved as u16, expected_moved);
        }
    }

    #[test]
    fn elroy_change_keeps_blinky_phase_minus_one() {
        let mut sim = Sim::new(test_board(), 21).unwrap();
        {
            let g = &mut sim.state.ghosts[0];
            g.x = 44;
            g.y = 44;
            g.dir = Direction::Right;
            g.in_house = false;
            g.status = GhostStatus::Alive;
            g.frightened = false;
            g.planned_dir = None;
            g.normal_phase = 14;
            g.normal_units = 19;
            g.normal_s = 4;
            g.speed_phase = 14;
            g.speed_units = 19;
        }
        sim.state.elroy1 = true;
        sim.state.ghost_freeze = 1;
        sim.step_ghosts(&mut Vec::new(), true);
        let g = &sim.state.ghosts[0];
        assert_eq!(g.normal_phase, 13);
        assert_eq!(g.speed_units, 20);
    }
}
