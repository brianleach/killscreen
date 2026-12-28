use crate::board::{Board, Tile};
use crate::level::LevelParams;
use crate::state::{
    Action, Direction, Event, GhostReleaseState, GhostState, GhostStatus, ModePhase, PacmanState,
    StartState, State, StepResult,
};

/// Clean-room rules engine. A state is plain data, so cloning a `Sim` is a save state.
#[derive(Clone, Debug)]
pub struct Sim {
    pub board: Board,
    pub params: LevelParams,
    pub state: State,
    // Transient per-frame context used by the slot-ordered ghost phase.
    cur_slot: usize,
    cur_ghost_et: u16,
    cur_elroy1: bool,
    cur_elroy2: bool,
    cur_phase: ModePhase,
    force_fright_slot: bool,
    dot_released_clyde_early: bool,
    pending_dot_release: [bool; 4],
    zero_fright_new_reverse: [bool; 4],
    // A centered ghost on the second tick in chase can reverse after the energizer frame;
    // that delayed reversal still consumes one RNG draw but plans from the normal target.
    zero_fright_pending_rng: [bool; 4],
    zero_fright_event: bool,
    zero_fright_event_slot: usize,
    ghost_et_arr: [u16; 2],
    house_revived: [bool; 4],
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

fn wrapped_axis_delta(old: u16, new: u16, wrap: i32) -> i32 {
    let raw = new as i32 - old as i32;
    if wrap > 0 && raw > wrap / 2 {
        raw - wrap
    } else if wrap > 0 && raw < -wrap / 2 {
        raw + wrap
    } else {
        raw
    }
}

fn legal_dir_order() -> [Direction; 4] {
    [
        Direction::Up,
        Direction::Left,
        Direction::Down,
        Direction::Right,
    ]
}

fn frightened_dir_order() -> [Direction; 4] {
    [
        Direction::Up,
        Direction::Down,
        Direction::Left,
        Direction::Right,
    ]
}

fn code_to_dir(code: u8) -> Direction {
    match code & 3 {
        0 => Direction::Right,
        1 => Direction::Down,
        2 => Direction::Left,
        _ => Direction::Up,
    }
}

fn ghost_dir_index(dir: Direction) -> u8 {
    match dir {
        Direction::Right => 0,
        Direction::Down => 1,
        Direction::Left => 2,
        Direction::Up => 3,
    }
}

fn ghost_sprite_value(dir: Direction, parity: bool) -> u8 {
    128 + ghost_dir_index(dir) * 8 + if parity { 4 } else { 0 }
}

fn pacman_sprite_for(dir: Direction, x: u16, y: u16) -> u8 {
    match dir {
        Direction::Right => match x & 7 {
            0 | 1 => 184,
            2 | 3 => 176,
            4 | 5 => 184,
            _ => 192,
        },
        Direction::Left => match x & 7 {
            0 | 1 => 194,
            2 | 3 => 186,
            4 | 5 => 178,
            _ => 186,
        },
        Direction::Down => match y & 7 {
            0 | 1 => 192,
            2 | 3 => 188,
            4 | 5 => 180,
            _ => 188,
        },
        Direction::Up => match y & 7 {
            0 | 1 => 189,
            2 | 3 => 181,
            4 | 5 => 189,
            _ => 192,
        },
    }
}

fn pacman_sprite_value(mouth: u8, dir: Direction) -> u8 {
    match mouth {
        0 => match dir {
            Direction::Right => 176,
            Direction::Left => 178,
            Direction::Down => 180,
            Direction::Up => 181,
        },
        1 => match dir {
            Direction::Right => 184,
            Direction::Left => 186,
            Direction::Down => 188,
            Direction::Up => 189,
        },
        _ => {
            if dir == Direction::Left {
                194
            } else {
                192
            }
        }
    }
}

fn sprite_turn_offset(dir: Direction) -> u8 {
    match dir {
        Direction::Right | Direction::Up => 0,
        Direction::Left | Direction::Down => 1,
    }
}

fn death_sprite_for_age(age: u32, late_slot: bool) -> Option<u8> {
    const STEPS: [(u32, u8); 12] = [
        (61, 208),
        (91, 212),
        (99, 216),
        (106, 220),
        (114, 224),
        (121, 228),
        (129, 232),
        (136, 236),
        (144, 240),
        (151, 244),
        (159, 248),
        (174, 252),
    ];
    const STEPS_LATE: [(u32, u8); 12] = [
        (62, 208),
        (92, 212),
        (99, 216),
        (107, 220),
        (114, 224),
        (122, 228),
        (129, 232),
        (137, 236),
        (144, 240),
        (152, 244),
        (159, 248),
        (174, 252),
    ];
    let steps = if late_slot { &STEPS_LATE } else { &STEPS };
    let first = steps[0].0;
    if !(first..=226).contains(&age) {
        return None;
    }
    let mut value = 208;
    for &(threshold, sprite) in steps {
        if age >= threshold {
            value = sprite;
        }
    }
    Some(value)
}

#[derive(Clone)]
struct SpritePrev {
    pacman: PacmanState,
    ghost_planned: [Option<Direction>; 4],
    ghost_pos: [(u16, u16); 4],
    ghost_status: [GhostStatus; 4],
    ghost_frightened: [bool; 4],
    ghost_pending_eyes: [bool; 4],
    dots_eaten: u16,
    mode_timer: u32,
    energizer_timer: u16,
    freeze_active: bool,
    pending_special_value: Option<u8>,
    pending_special_ready: bool,
}

impl SpritePrev {
    fn capture(state: &State) -> Self {
        Self {
            pacman: state.pacman.clone(),
            ghost_planned: [
                state.ghosts[0].planned_dir,
                state.ghosts[1].planned_dir,
                state.ghosts[2].planned_dir,
                state.ghosts[3].planned_dir,
            ],
            ghost_pos: [
                (state.ghosts[0].x, state.ghosts[0].y),
                (state.ghosts[1].x, state.ghosts[1].y),
                (state.ghosts[2].x, state.ghosts[2].y),
                (state.ghosts[3].x, state.ghosts[3].y),
            ],
            ghost_status: [
                state.ghosts[0].status,
                state.ghosts[1].status,
                state.ghosts[2].status,
                state.ghosts[3].status,
            ],
            ghost_frightened: [
                state.ghosts[0].frightened,
                state.ghosts[1].frightened,
                state.ghosts[2].frightened,
                state.ghosts[3].frightened,
            ],
            ghost_pending_eyes: [
                state.ghosts[0].pending_eyes,
                state.ghosts[1].pending_eyes,
                state.ghosts[2].pending_eyes,
                state.ghosts[3].pending_eyes,
            ],
            dots_eaten: state.dots_eaten,
            mode_timer: state.mode_timer,
            energizer_timer: state.energizer_timer,
            freeze_active: state.freeze_ticks > 0,
            pending_special_value: state.pending_special_value,
            pending_special_ready: state.pending_special_ready,
        }
    }
}

/// A balanced 32-bit movement word with `units` one bits spread over 32 tick slots.
/// `phase` is the small functional starting accumulator offset for the role/level.
fn pattern_word(units: u8, phase: u8) -> u32 {
    let mut acc = phase as u32;
    let mut word = 0u32;
    for index in 0..32u32 {
        acc += units as u32;
        let bit = acc >= 32;
        if bit {
            acc -= 32;
            word |= 1 << (31 - index);
        }
    }
    word
}

fn pacman_normal_phase(units: u8) -> u8 {
    match units {
        16 => 16,
        18 => 30,
        20 => 28,
        _ => 0,
    }
}

fn pacman_fright_phase(units: u8) -> u8 {
    match units {
        18 => 12,
        19 => 22,
        20 => 8,
        _ => 0,
    }
}

fn ghost_normal_phase(units: u8, blinky: bool) -> u8 {
    match (units, blinky) {
        (15, false) => 16,
        (15, true) => 12,
        (17, false) => 30,
        (17, true) => 0,
        (19, false) => 22,
        (19, true) => 28,
        _ => 0,
    }
}

fn ghost_fright_phase(units: u8) -> u8 {
    match units {
        9 => 29,
        10 => 10,
        11 => 16,
        12 => 0,
        _ => 0,
    }
}

fn tunnel_phase(units: u8) -> u8 {
    match units {
        8 => 8,
        9 => 29,
        10 => 10,
        _ => 0,
    }
}

fn elroy_phase(units: u8) -> u8 {
    match units {
        16 => 0,
        17 => 30,
        18 => 12,
        19 => 22,
        20 => 8,
        21 => 26,
        _ => 0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Collision {
    GhostEat(usize),
    PacmanDeath(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PatternKind {
    Normal,
    Fright,
    Tunnel,
    Elroy1,
    Elroy2,
}

#[derive(Clone, Debug)]
struct PacSnapshot {
    pacman: PacmanState,
    score: u32,
    dots_eaten: u16,
    dots_remaining: u16,
    eaten_mask: Vec<u8>,
    release: GhostReleaseState,
    elroy1: bool,
    elroy2: bool,
    elroy_suspended: bool,
    ghosts_eaten: u8,
    energizer_timer: u16,
    done: bool,
    extra_life_awarded: bool,
    fruit_active: bool,
    fruit_timer: u16,
    fruit_value: u16,
    fruit_spawned: u8,
    events_len: usize,
}

impl Sim {
    /// `display_level` is 1..=256. The state keeps the raw 0-based game level.
    pub fn new(board: Board, display_level: u8) -> Result<Self, String> {
        let mut ghost_positions = board.ghost_starts;
        if display_level == 1 {
            let exit_x = (board.ghost_house.exit[0] as i16 - board.tile_x_offset) * 8;
            ghost_positions[0][0] = exit_x as u16;
        }
        let start = StartState {
            pacman_x: board.pacman_start[0],
            pacman_y: board.pacman_start[1],
            ghost_positions,
            mode_timer: 1,
            home_timer: 1,
            house_phase: 8,
            ghost_sprite_clock: None,
            pacman_sprite_phase: None,
            suppress_initial_sprite_frame: false,
        };
        Self::new_with_start(board, display_level, start)
    }

    /// Build a fresh game from an explicit frame-0 snapshot (used when a recorded route
    /// begins one boot frame after the normal starts).
    pub fn new_with_start(
        board: Board,
        display_level: u8,
        start: StartState,
    ) -> Result<Self, String> {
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
        let exit_x = (ghost_house.exit[0] as i16 - board.tile_x_offset) * 8;

        let p_units = params.pacman_speed_units();
        let pn = pattern_word(p_units, pacman_normal_phase(p_units));
        let pf_units = if params.pacman_fright_speed > 0 {
            params.pacman_fright_speed / 5
        } else {
            p_units
        };
        let pf = pattern_word(pf_units, pacman_fright_phase(pf_units));

        let g_units = params.ghost_speed / 5;
        let gf_units = if params.ghost_fright_speed > 0 {
            params.ghost_fright_speed / 5
        } else {
            9
        };
        let gf = pattern_word(gf_units, ghost_fright_phase(gf_units));
        let t_units = params.tunnel_speed / 5;
        let tunnel_word = pattern_word(t_units, tunnel_phase(t_units));
        let e1_units = params.elroy1_speed / 5;
        let e2_units = params.elroy2_speed / 5;
        let e1_word = pattern_word(e1_units, elroy_phase(e1_units));
        let e2_word = pattern_word(e2_units, elroy_phase(e2_units));

        let limits = [
            0u16,
            params.pinky_dot_limit,
            params.inky_dot_limit,
            params.clyde_dot_limit,
        ];
        let shift_fresh_l1 = display_level == 1 && start.mode_timer == 1;
        let ghosts: [GhostState; 4] = std::array::from_fn(|index| {
            let shift_word = |word: u32| {
                if shift_fresh_l1 && index == 0 {
                    word.rotate_right(2)
                } else {
                    word
                }
            };
            let x = start.ghost_positions[index][0];
            let y = start.ghost_positions[index][1];
            let (col, row) = board.tile_at_pixel(x, y);
            let in_house = col >= ghost_house.min[0] as i16
                && col <= ghost_house.max[0] as i16
                && row >= ghost_house.min[1] as i16
                && row <= ghost_house.max[1] as i16;
            let released = if in_house { limits[index] == 0 } else { true };
            let mut dir = if in_house {
                Direction::Up
            } else {
                Direction::Left
            };
            if in_house && released {
                if x as i32 != exit_x as i32 {
                    dir = if (x as i32) < exit_x as i32 {
                        Direction::Left
                    } else {
                        Direction::Right
                    };
                } else {
                    dir = Direction::Up;
                }
            }
            let initial_sprite_dir = match index {
                0 => Direction::Left,
                1 => Direction::Down,
                _ => Direction::Up,
            };
            GhostState {
                x,
                y,
                dir,
                status: GhostStatus::Alive,
                frightened: false,
                speed_phase: 0,
                speed_units: 0,
                in_house,
                planned_dir: None,
                normal_phase: 0,
                normal_units: 0,
                normal_s: 0,
                in_tunnel: false,
                tunnel_edge: false,
                slow_remaining: 0,
                tunnel_shifted: false,
                slow_cooldown: false,
                tile: [col, row],
                normal_pattern: shift_word(pattern_word(
                    g_units,
                    ghost_normal_phase(g_units, index == 0),
                )),
                fright_pattern: gf,
                tunnel_pattern: tunnel_word,
                elroy1_pattern: e1_word,
                elroy2_pattern: e2_word,
                released,
                revived_waiting: false,
                house_phase: start.house_phase,
                fright_candidate: None,
                pending_eyes: false,
                pending_eyes_default_sprite: false,
                revive_grace: 0,
                just_exited: false,
                sprite: ghost_sprite_value(initial_sprite_dir, false),
                sprite_dir: initial_sprite_dir,
                last_move_dir: dir,
                sprite_prev_dir: dir,
                sprite_prev2_dir: dir,
                sprite_prev_in_house: in_house,
                sprite_prev2_planned: None,
            }
        });

        let state = State {
            frame: 0,
            score: 0,
            level: display_level.saturating_sub(1),
            lives: 3,
            dots_remaining: dots,
            dots_eaten: 0,
            pacman: PacmanState {
                x: start.pacman_x,
                y: start.pacman_y,
                dir: Some(Direction::Left),
                desired: None,
                speed_phase: 0,
                pause_frames: 0,
                corner_from: None,
                phase_hold: false,
                pause_advances: false,
                normal_pattern: pn,
                fright_pattern: pf,
                sprite_phase: start.pacman_sprite_phase.unwrap_or(4),
                sprite_dir: Direction::Left,
                sprite_prev_pause: false,
                sprite: 194,
                display_sprite: 194,
            },
            ghosts,
            mode_timer: start.mode_timer,
            energizer_timer: 0,
            ghosts_eaten: 0,
            phase: ModePhase::Scatter,
            release: GhostReleaseState {
                home_timer: start.home_timer,
                ..GhostReleaseState::default()
            },
            done: false,
            eaten_mask: Vec::new(),
            ghost_reverse: [false; 4],
            ghost_freeze: 0,
            elroy1: false,
            elroy2: false,
            elroy_suspended: false,
            extra_life_awarded: false,
            rng: 0,
            energizer_count: 0,
            freeze_ticks: 0,
            death_flag: 0,
            level_substate: 3,
            game_state: 3,
            death_age: 0,
            level_clear_age: 0,
            death_late_slot: false,
            death_resume_threshold: 0,
            credits: 0,
            ghost_sprite_parity: false,
            ghost_sprite_clock: start.ghost_sprite_clock.unwrap_or(0),
            house_move_phase: start.house_phase,
            fruit_active: false,
            fruit_timer: 0,
            fruit_value: 0,
            fruit_spawned: 0,
            level_start_pending: false,
            level_clear_intermission: 0,
            pending_eyes_parity: None,
            pending_special_value: None,
            pending_special_ready: false,
            displaced_pinky_sprite: None,
            elroy_resume_pending: false,
            suppress_initial_sprite_frame: start.suppress_initial_sprite_frame,
        };
        let mut sim = Self {
            params,
            board,
            state,
            cur_slot: 1,
            cur_ghost_et: 0,
            cur_elroy1: false,
            cur_elroy2: false,
            cur_phase: ModePhase::Scatter,
            force_fright_slot: false,
            dot_released_clyde_early: false,
            pending_dot_release: [false; 4],
            zero_fright_new_reverse: [false; 4],
            zero_fright_pending_rng: [false; 4],
            zero_fright_event: false,
            zero_fright_event_slot: 0,
            ghost_et_arr: [0, 0],
            house_revived: [false; 4],
        };
        sim.sync_elroy();
        Ok(sim)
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
            cur_slot: 1,
            cur_ghost_et: 0,
            cur_elroy1: false,
            cur_elroy2: false,
            cur_phase: ModePhase::Scatter,
            force_fright_slot: false,
            dot_released_clyde_early: false,
            pending_dot_release: [false; 4],
            zero_fright_new_reverse: [false; 4],
            zero_fright_pending_rng: [false; 4],
            zero_fright_event: false,
            zero_fright_event_slot: 0,
            ghost_et_arr: [0, 0],
            house_revived: [false; 4],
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
        self.board.tile_at_pixel(x, y)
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
        match self.tile_kind(col, row) {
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

    fn wrapped_tile(&self, col: i16, row: i16) -> (i16, i16) {
        let mut nc = col as i32;
        let nr = row as i32;
        if let Some(tunnel) = &self.board.tunnel {
            if nr == tunnel.row as i32 && (nc < 0 || nc >= self.board.width as i32) {
                let w = self.board.width as i32;
                nc = ((nc % w) + w) % w;
            }
        }
        (nc as i16, nr as i16)
    }

    fn can_pacman_move(&self, x: u16, y: u16, dir: Direction) -> bool {
        let (col, row) = self.tile_at(x, y);
        let (dc, dr) = delta(dir);
        let (nc, nr) = self.wrapped_tile(col + dc as i16, row + dr as i16);
        self.pacman_walkable(nc, nr)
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

    fn sync_elroy(&mut self) {
        if self.state.elroy_suspended {
            return;
        }
        let clyde_at_home = {
            let g = &self.state.ghosts[3];
            g.status == GhostStatus::Alive && g.in_house && !g.released
        };
        if clyde_at_home {
            return;
        }
        let remaining = self.state.dots_remaining;
        self.state.elroy1 = remaining <= self.params.elroy1_dots;
        self.state.elroy2 = remaining <= self.params.elroy2_dots;
    }

    fn ghost_exit_x(&self) -> i32 {
        (self.board.ghost_house.exit[0] as i16 - self.board.tile_x_offset) as i32 * 8
    }

    fn ghost_exit_y(&self) -> i32 {
        self.board
            .pixel_at_tile(
                self.board.ghost_house.exit[0],
                self.board.ghost_house.exit[1],
            )
            .1 as i32
    }

    fn house_center_y(&self) -> i32 {
        let house = &self.board.ghost_house;
        let mid_row = ((house.min[1] + house.max[1]) / 2) as u16;
        self.board.pixel_at_tile(house.min[0], mid_row).1 as i32
    }

    fn begin_leaving_house(&mut self, index: usize) {
        let exit_x = self.ghost_exit_x();
        let g = &mut self.state.ghosts[index];
        g.released = true;
        g.revived_waiting = false;
        g.in_house = true;
        g.planned_dir = None;
        g.status = GhostStatus::Alive;
        if g.x as i32 != exit_x {
            g.dir = if (g.x as i32) < exit_x {
                Direction::Left
            } else {
                Direction::Right
            };
        } else {
            g.dir = Direction::Up;
        }
    }

    fn release_dot_event(&mut self) {
        if self.state.release.died_in_level {
            self.state.release.global_dot_counter =
                self.state.release.global_dot_counter.saturating_add(1);
            let count = self.state.release.global_dot_counter;
            let thresholds = [
                (1usize, self.params.global_pinky_dots),
                (2usize, self.params.global_inky_dots),
                (3usize, self.params.global_clyde_dots),
            ];
            let mut released_clyde = false;
            for (index, threshold) in thresholds {
                let g = &self.state.ghosts[index];
                if g.in_house && g.status == GhostStatus::Alive && !g.released && count >= threshold
                {
                    if index == 3 {
                        released_clyde = true;
                    }
                    if index == 3 && self.cur_slot == 1 {
                        self.pending_dot_release[index] = true;
                    } else {
                        self.begin_leaving_house(index);
                        if index == 3 {
                            self.dot_released_clyde_early = true;
                        }
                    }
                }
            }
            if released_clyde {
                self.state.release.died_in_level = false;
                self.state.release.global_dot_counter = 0;
            }
        } else {
            let waiting = (1..4).find(|&i| {
                let g = &self.state.ghosts[i];
                g.in_house && g.status == GhostStatus::Alive && !g.released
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

    fn pacman_try_turn_inner(&mut self, desired: Direction) {
        let pac = self.state.pacman.clone();
        let Some(current) = pac.dir else {
            if self.can_pacman_move(pac.x, pac.y, desired) {
                self.state.pacman.dir = Some(desired);
            }
            return;
        };
        if desired == current || desired == opposite(current) {
            if desired == opposite(current) && self.can_pacman_move(pac.x, pac.y, desired) {
                // Reversing while cornering keeps the old axis adjustment.
                self.state.pacman.dir = Some(desired);
            }
            return;
        }
        if !self.can_pacman_move(pac.x, pac.y, desired) {
            return;
        }
        let offset = match current {
            Direction::Left | Direction::Right => (pac.x & 7) as i32 - 4,
            Direction::Up | Direction::Down => (pac.y & 7) as i32 - 4,
        };
        let progress = match current {
            Direction::Left | Direction::Down => offset,
            Direction::Right | Direction::Up => -offset,
        };
        if progress.abs() <= 4 {
            self.state.pacman.corner_from = Some(current);
            self.state.pacman.dir = Some(desired);
        }
    }

    fn pacman_move_pixel(&mut self, events: &mut Vec<Event>) -> (bool, bool, bool) {
        // Returns (moved, energizer_eaten, dot_eaten).
        let Some(dir) = self.state.pacman.dir else {
            return (false, false, false);
        };
        let x = self.state.pacman.x;
        let y = self.state.pacman.y;
        let tunnel_wrap = self.board.tunnel.is_some();
        if let Some(old) = self.state.pacman.corner_from {
            if Self::is_center_on_axis(x, y, old) {
                self.state.pacman.corner_from = None;
            }
        }
        if let Some(old) = self.state.pacman.corner_from {
            let (ndx, ndy) = delta(dir);
            let (col, row) = self.tile_at(x, y);
            let (nc, nr) = self.wrapped_tile(col + ndx as i16, row + ndy as i16);
            if !self.pacman_walkable(nc, nr) {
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
        let (col, row) = self.tile_at(self.state.pacman.x, self.state.pacman.y);
        if self.dot_present(col, row) {
            let kind = self.tile_kind(col, row);
            self.mark_dot_eaten(col, row);
            self.state.dots_eaten = self.state.dots_eaten.saturating_add(1);
            self.state.dots_remaining = self.state.dots_remaining.saturating_sub(1);
            self.state.release.home_timer = 0;
            self.sync_elroy();
            self.release_dot_event();
            self.spawn_fruit_if_due();
            let old_score = self.state.score;
            match kind {
                Tile::Energizer => {
                    self.state.score = self.state.score.saturating_add(50);
                    events.push(Event::EnergizerEaten);
                    let fright = self.params.fright_frames;
                    self.state.energizer_timer = fright.saturating_mul(2);
                    self.state.ghosts_eaten = 0;
                    if fright == 0 {
                        self.zero_fright_event = true;
                        self.zero_fright_event_slot = self.cur_slot;
                    }
                    self.award_extra_life(old_score);
                    if self.state.dots_remaining == 0 {
                        events.push(Event::LevelCleared);
                        self.state.done = true;
                        self.state.level_clear_age = 0;
                    }
                    return (true, true, true);
                }
                Tile::Dot => {
                    self.state.score = self.state.score.saturating_add(10);
                    events.push(Event::DotEaten);
                    self.award_extra_life(old_score);
                    if self.state.dots_remaining == 0 {
                        events.push(Event::LevelCleared);
                        self.state.done = true;
                        self.state.level_clear_age = 0;
                    }
                    return (true, false, true);
                }
                _ => {}
            }
        }
        (true, false, false)
    }

    const FRUIT_LIFETIME_FRAMES: u16 = 600;

    fn clear_fruit(&mut self) {
        self.state.fruit_active = false;
        self.state.fruit_timer = 0;
        self.state.fruit_value = 0;
    }

    fn spawn_fruit_if_due(&mut self) {
        let threshold = match self.state.fruit_spawned {
            0 => 70,
            1 => 170,
            _ => return,
        };
        if self.state.dots_eaten < threshold {
            return;
        }
        self.state.fruit_spawned += 1;
        self.state.fruit_active = true;
        self.state.fruit_timer = Self::FRUIT_LIFETIME_FRAMES;
        self.state.fruit_value = self.params.fruit_value;
    }

    fn fruit_center(&self) -> (u16, u16) {
        let house = &self.board.ghost_house;
        let (min_x, _) = self.board.pixel_at_tile(house.min[0], house.min[1]);
        let (max_x, _) = self.board.pixel_at_tile(house.max[0], house.max[1]);
        let (_, y) = self.board.pixel_at_tile(house.door[0], house.max[1] + 2);
        (((min_x as u32 + max_x as u32) / 2) as u16, y)
    }

    fn eat_fruit_if_overlap(&mut self) {
        if !self.state.fruit_active {
            return;
        }
        let (fx, fy) = self.fruit_center();
        if self.state.pacman.x != fx || self.state.pacman.y != fy {
            return;
        }
        let old_score = self.state.score;
        self.state.score = self
            .state
            .score
            .saturating_add(self.state.fruit_value as u32);
        self.state.fruit_active = false;
        self.state.fruit_timer = 0;
        self.award_extra_life(old_score);
    }

    fn award_extra_life(&mut self, old_score: u32) {
        if old_score < 10_000 && self.state.score >= 10_000 && !self.state.extra_life_awarded {
            self.state.lives = self.state.lives.saturating_add(1);
            self.state.extra_life_awarded = true;
        }
    }

    fn snapshot_p(&self, events_len: usize) -> PacSnapshot {
        PacSnapshot {
            pacman: self.state.pacman.clone(),
            score: self.state.score,
            dots_eaten: self.state.dots_eaten,
            dots_remaining: self.state.dots_remaining,
            eaten_mask: self.state.eaten_mask.clone(),
            release: self.state.release.clone(),
            elroy1: self.state.elroy1,
            elroy2: self.state.elroy2,
            elroy_suspended: self.state.elroy_suspended,
            ghosts_eaten: self.state.ghosts_eaten,
            energizer_timer: self.state.energizer_timer,
            done: self.state.done,
            extra_life_awarded: self.state.extra_life_awarded,
            fruit_active: self.state.fruit_active,
            fruit_timer: self.state.fruit_timer,
            fruit_value: self.state.fruit_value,
            fruit_spawned: self.state.fruit_spawned,
            events_len,
        }
    }

    fn restore_p(&mut self, snap: &PacSnapshot, events: &mut Vec<Event>) {
        self.state.pacman = snap.pacman.clone();
        self.state.score = snap.score;
        self.state.dots_eaten = snap.dots_eaten;
        self.state.dots_remaining = snap.dots_remaining;
        self.state.eaten_mask = snap.eaten_mask.clone();
        self.state.release = snap.release.clone();
        self.state.elroy1 = snap.elroy1;
        self.state.elroy2 = snap.elroy2;
        self.state.elroy_suspended = snap.elroy_suspended;
        self.state.ghosts_eaten = snap.ghosts_eaten;
        self.state.energizer_timer = snap.energizer_timer;
        self.state.done = snap.done;
        self.state.extra_life_awarded = snap.extra_life_awarded;
        self.state.fruit_active = snap.fruit_active;
        self.state.fruit_timer = snap.fruit_timer;
        self.state.fruit_value = snap.fruit_value;
        self.state.fruit_spawned = snap.fruit_spawned;
        events.truncate(snap.events_len);
    }

    fn random_candidate(&self, old_rng: u32) -> u8 {
        if let Some(table) = &self.board.random_directions {
            if !table.is_empty() {
                return table[(old_rng as usize) % table.len()] & 3;
            }
        }
        // Deterministic fallback for boards with no runtime table.
        ((old_rng.wrapping_mul(5).wrapping_add(2)) & 3) as u8
    }

    fn ghost_slow_tile(&self, x: u16, y: u16) -> bool {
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

    fn blinky_tile_for_inky(&mut self) -> (i16, i16) {
        let (bx0, by0, bdir) = if self.cur_slot == 0
            && self.state.ghosts[0].status == GhostStatus::Alive
            && !self.state.ghosts[0].in_house
            && !(self.state.ghosts[2].frightened && self.cur_ghost_et > 0)
        {
            let saved_ghost = self.state.ghosts[0].clone();
            let saved_rng = self.state.rng;
            let saved_reverse = self.state.ghost_reverse[0];
            let saved_et = self.cur_ghost_et;
            let saved_e1 = self.cur_elroy1;
            let saved_e2 = self.cur_elroy2;
            let saved_ff = self.force_fright_slot;
            self.cur_ghost_et = self.ghost_et_arr[1];
            self.force_fright_slot = false;
            self.ghost_tick(0, 1);
            let bx0 = self.state.ghosts[0].x;
            let by0 = self.state.ghosts[0].y;
            let bdir = self.state.ghosts[0].dir;
            self.state.ghosts[0] = saved_ghost;
            self.state.rng = saved_rng;
            self.state.ghost_reverse[0] = saved_reverse;
            self.cur_ghost_et = saved_et;
            self.cur_elroy1 = saved_e1;
            self.cur_elroy2 = saved_e2;
            self.force_fright_slot = saved_ff;
            (bx0, by0, bdir)
        } else {
            let g = &self.state.ghosts[0];
            (g.x, g.y, g.dir)
        };
        if bx0 < 16 {
            let mut tile = self.state.ghosts[0].tile;
            match bdir {
                Direction::Right => tile[0] -= 1,
                Direction::Left => tile[0] += 1,
                _ => {}
            }
            (tile[0], tile[1])
        } else if bx0 >= 252 && bdir == Direction::Right {
            (
                self.state.ghosts[0].tile[0] - 1,
                self.state.ghosts[0].tile[1],
            )
        } else if (bx0 & 7) == 4 && (by0 & 7) == 4 {
            self.tile_at(bx0, by0)
        } else {
            let (mut nx, mut ny) = (bx0 as i32, by0 as i32);
            match bdir {
                Direction::Right => {
                    let mut dd = (nx - 4).rem_euclid(8);
                    if dd == 0 {
                        dd = 8;
                    }
                    nx -= dd;
                }
                Direction::Left => {
                    let mut dd = (4 - nx).rem_euclid(8);
                    if dd == 0 {
                        dd = 8;
                    }
                    nx += dd;
                }
                Direction::Up => {
                    let mut dd = (ny - 4).rem_euclid(8);
                    if dd == 0 {
                        dd = 8;
                    }
                    ny -= dd;
                }
                Direction::Down => {
                    let mut dd = (4 - ny).rem_euclid(8);
                    if dd == 0 {
                        dd = 8;
                    }
                    ny += dd;
                }
            }
            self.tile_at(nx.clamp(0, 255) as u16, ny.clamp(0, 255) as u16)
        }
    }

    fn ghost_target_at(&mut self, index: usize, gcol: i16, grow: i16) -> (i16, i16) {
        let (pcol, prow) = self.tile_at(self.state.pacman.x, self.state.pacman.y);
        let pd = self.state.pacman.dir.unwrap_or(Direction::Left);
        let (ddx, ddy) = delta(pd);
        let up_bug = if pd == Direction::Up { 1 } else { 0 };
        let scatter = self.board.scatter_targets[index];
        let status = self.state.ghosts[index].status;
        if matches!(
            status,
            GhostStatus::Eyes | GhostStatus::EnteringHouse | GhostStatus::ReturningHome
        ) {
            let exit = self.board.ghost_house.exit;
            return (exit[0] as i16, exit[1] as i16);
        }
        let frightened_active = self.state.ghosts[index].frightened && self.cur_ghost_et > 0;
        if frightened_active {
            return (pcol, prow);
        }
        if self.cur_phase == ModePhase::Scatter {
            if index == 0 && (self.cur_elroy1 || self.cur_elroy2) {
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
                let (bcol, brow) = self.blinky_tile_for_inky();
                let ax = pcol as i32 + 2 * (ddx + up_bug);
                let ay = prow as i32 + 2 * ddy;
                ((2 * ax - bcol as i32) as i16, (2 * ay - brow as i32) as i16)
            }
            _ => {
                let dx = gcol as i32 - pcol as i32;
                let dy = grow as i32 - prow as i32;
                if dx * dx + dy * dy >= 64 {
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
        for dir in legal_dir_order() {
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
            let (nc, nr) = self.wrapped_tile(col + dc as i16, row + dr as i16);
            if self.ghost_walkable(nc, nr, allow_house) {
                dirs.push(dir);
            }
        }
        if dirs.is_empty() {
            dirs.push(opposite(ghost.dir));
        }
        dirs
    }

    fn ghost_choose_target(
        &mut self,
        index: usize,
        col: i16,
        row: i16,
        allow_house: bool,
        frightened: bool,
    ) -> Direction {
        let dirs = self.ghost_legal_dirs(index, col, row, allow_house, frightened);
        let target = self.ghost_target_at(index, col, row);
        let mut best = dirs[0];
        let mut best_dist = i32::MAX;
        for dir in dirs {
            let (dc, dr) = delta(dir);
            let (nc, nr) = self.wrapped_tile(col + dc as i16, row + dr as i16);
            let dx = nc as i32 - target.0 as i32;
            let dy = nr as i32 - target.1 as i32;
            let dist = dx * dx + dy * dy;
            if dist < best_dist {
                best_dist = dist;
                best = dir;
            }
        }
        best
    }

    fn ghost_fright_choose(
        &self,
        index: usize,
        col: i16,
        row: i16,
        candidate: Option<u8>,
    ) -> Direction {
        let cur = self.state.ghosts[index].dir;
        let mut opts = Vec::new();
        for dir in frightened_dir_order() {
            if dir == opposite(cur) {
                continue;
            }
            let (dc, dr) = delta(dir);
            let (nc, nr) = self.wrapped_tile(col + dc as i16, row + dr as i16);
            if self.ghost_walkable(nc, nr, false) {
                opts.push(dir);
            }
        }
        if opts.is_empty() {
            return opposite(cur);
        }
        if let Some(a) = candidate {
            for k in 0..4 {
                let d = code_to_dir((a + k) & 3);
                if opts.contains(&d) {
                    return d;
                }
            }
        }
        opts[0]
    }

    fn ghost_fright_planned(
        &self,
        col: i16,
        row: i16,
        cur_dir: Direction,
        candidate: u8,
    ) -> Direction {
        let mut opts = Vec::new();
        for dir in frightened_dir_order() {
            if dir == opposite(cur_dir) {
                continue;
            }
            let (dc, dr) = delta(dir);
            let (nc, nr) = self.wrapped_tile(col + dc as i16, row + dr as i16);
            if self.ghost_walkable(nc, nr, false) {
                opts.push(dir);
            }
        }
        if opts.is_empty() {
            return opposite(cur_dir);
        }
        for k in 0..4 {
            let d = code_to_dir((candidate + k) & 3);
            if opts.contains(&d) {
                return d;
            }
        }
        opts[0]
    }

    fn ghost_center_choice(&mut self, index: usize) {
        let (x, y) = (self.state.ghosts[index].x, self.state.ghosts[index].y);
        let (col, row) = self.tile_at(x, y);
        let status = self.state.ghosts[index].status;
        let allow_house = matches!(
            status,
            GhostStatus::EnteringHouse | GhostStatus::ReturningHome
        );
        let zero_fright_now = self.zero_fright_event
            && self.zero_fright_new_reverse[index]
            && self.cur_slot == self.zero_fright_event_slot;
        let frightened =
            (self.state.ghosts[index].frightened && self.cur_ghost_et > 0) || zero_fright_now;
        let mut pending_rng = false;
        if self.state.ghost_reverse[index] {
            let rev = opposite(self.state.ghosts[index].dir);
            let (dc, dr) = delta(rev);
            let (nc, nr) = self.wrapped_tile(col + dc as i16, row + dr as i16);
            let mut dir_to_use = None;
            if self.ghost_walkable(nc, nr, allow_house) {
                dir_to_use = Some(rev);
            }
            pending_rng = self.zero_fright_pending_rng[index];
            self.zero_fright_pending_rng[index] = false;
            self.state.ghost_reverse[index] = false;
            let dir = if let Some(d) = dir_to_use {
                d
            } else if frightened {
                let cand = self.state.ghosts[index].fright_candidate;
                self.ghost_fright_choose(index, col, row, cand)
            } else {
                self.ghost_choose_target(index, col, row, allow_house, frightened)
            };
            self.state.ghosts[index].dir = dir;
            self.state.ghosts[index].planned_dir = None;
        } else if status == GhostStatus::Alive && frightened {
            let cand = self.state.ghosts[index].fright_candidate;
            let dir_to_use = self.ghost_fright_choose(index, col, row, cand);
            self.state.ghosts[index].dir = dir_to_use;
            self.state.ghosts[index].planned_dir = None;
            let tunnel_row = self
                .board
                .tunnel
                .as_ref()
                .map(|t| t.row as i16)
                .unwrap_or(14);
            let suppress = row == tunnel_row && (col <= 0 || col >= self.board.width as i16 - 1);
            if !suppress {
                let old = self.state.rng;
                let new = (old.wrapping_mul(5).wrapping_add(1)) & 0x1fff;
                self.state.rng = new;
                let cand_next = self.random_candidate(old);
                self.state.ghosts[index].fright_candidate = Some(cand_next);
                let (dc, dr) = delta(dir_to_use);
                let (nc, nr) = self.wrapped_tile(col + dc as i16, row + dr as i16);
                if self.ghost_walkable(nc, nr, false) {
                    let planned = self.ghost_fright_planned(nc, nr, dir_to_use, cand_next);
                    self.state.ghosts[index].planned_dir = Some(planned);
                }
            }
            return;
        } else {
            let planned = self.state.ghosts[index].planned_dir.take();
            let mut use_dir = None;
            if let Some(p) = planned {
                let (dc, dr) = delta(p);
                let (nc, nr) = self.wrapped_tile(col + dc as i16, row + dr as i16);
                if p != opposite(self.state.ghosts[index].dir)
                    && self.ghost_walkable(nc, nr, allow_house)
                {
                    use_dir = Some(p);
                }
            }
            let dir = if let Some(d) = use_dir {
                d
            } else {
                self.ghost_choose_target(index, col, row, allow_house, frightened)
            };
            self.state.ghosts[index].dir = dir;
            self.state.ghosts[index].planned_dir = None;
        }

        let plan_frightened = frightened;
        if status == GhostStatus::Alive && frightened && !self.state.ghosts[index].in_house {
            let tunnel_row = self
                .board
                .tunnel
                .as_ref()
                .map(|t| t.row as i16)
                .unwrap_or(14);
            let suppress = row == tunnel_row && (col <= 0 || col >= self.board.width as i16 - 1);
            if !suppress {
                let old = self.state.rng;
                let new = (old.wrapping_mul(5).wrapping_add(1)) & 0x1fff;
                self.state.rng = new;
                let cand_next = self.random_candidate(old);
                self.state.ghosts[index].fright_candidate = Some(cand_next);
                let dir = self.state.ghosts[index].dir;
                let (dc, dr) = delta(dir);
                let (nc, nr) = self.wrapped_tile(col + dc as i16, row + dr as i16);
                if self.ghost_walkable(nc, nr, false) {
                    let planned = if plan_frightened {
                        self.ghost_fright_planned(nc, nr, dir, cand_next)
                    } else {
                        self.ghost_choose_target(index, nc, nr, false, frightened)
                    };
                    self.state.ghosts[index].planned_dir = Some(planned);
                }
            }
        }
        if pending_rng
            && !self.zero_fright_event
            && status == GhostStatus::Alive
            && !self.state.ghosts[index].in_house
        {
            let old = self.state.rng;
            let new = (old.wrapping_mul(5).wrapping_add(1)) & 0x1fff;
            self.state.rng = new;
            let cand_next = self.random_candidate(old);
            self.state.ghosts[index].fright_candidate = Some(cand_next);
        }
        if !(status == GhostStatus::Alive && frightened) {
            let dir = self.state.ghosts[index].dir;
            let (dc, dr) = delta(dir);
            let (nc, nr) = self.wrapped_tile(col + dc as i16, row + dr as i16);
            if self.ghost_walkable(nc, nr, allow_house) {
                let planned = self.ghost_choose_target(index, nc, nr, allow_house, frightened);
                self.state.ghosts[index].planned_dir = Some(planned);
            }
        }
    }

    fn ghost_move_one_pixel(&mut self, index: usize) {
        let (x, y) = (self.state.ghosts[index].x, self.state.ghosts[index].y);
        if Self::is_tile_center(x, y) {
            self.ghost_center_choice(index);
        }
        let dir = self.state.ghosts[index].dir;
        let tunnel_wrap = self.board.tunnel.is_some();
        let (nx, ny) = self.move_pixel(x, y, dir, tunnel_wrap);
        self.state.ghosts[index].x = nx;
        self.state.ghosts[index].y = ny;
        if Self::is_tile_center(nx, ny) {
            let tile = self.tile_at(nx, ny);
            self.state.ghosts[index].tile = [tile.0, tile.1];
        }
        let exit_x = self.ghost_exit_x() as u16;
        let exit_y = self.ghost_exit_y() as u16;
        if self.state.ghosts[index].status == GhostStatus::Eyes && nx == exit_x && ny == exit_y {
            self.state.ghosts[index].status = GhostStatus::EnteringHouse;
            self.state.ghosts[index].planned_dir = None;
        }
    }

    fn revived_release_ready(&self, _index: usize) -> bool {
        self.state.freeze_ticks == 0
    }

    fn home_x(&self, index: usize) -> u16 {
        if index == 0 {
            self.ghost_exit_x() as u16
        } else {
            self.board.ghost_starts[index][0]
        }
    }

    fn house_step_waiting(&mut self, index: usize) {
        let center_y = self.house_center_y();
        let wrap = self.wrap_width_for_house();
        let top = center_y - 4;
        let bottom = center_y + 4;
        let (mut dir, gx, gy) = {
            let g = &self.state.ghosts[index];
            (g.dir, g.x, g.y)
        };
        if dir == Direction::Down {
            if gy as i32 >= bottom {
                dir = Direction::Up;
            }
        } else if gy as i32 <= top {
            dir = Direction::Down;
        }
        let (dx, dy) = delta(dir);
        let nx = (gx as i32 + dx).clamp(0, wrap - 1) as u16;
        let ny = (gy as i32 + dy).clamp(0, 255) as u16;
        let tile = if Self::is_tile_center(nx, ny) {
            let t = self.tile_at(nx, ny);
            Some([t.0, t.1])
        } else {
            None
        };
        let g = &mut self.state.ghosts[index];
        g.dir = dir;
        g.x = nx;
        g.y = ny;
        if let Some(t) = tile {
            g.tile = t;
        }
    }

    fn house_step_released(&mut self, index: usize) {
        let exit_x = self.ghost_exit_x();
        let exit_y = self.ghost_exit_y();
        let wrap = self.wrap_width_for_house();
        let gx = self.state.ghosts[index].x;
        let gy = self.state.ghosts[index].y;
        if gx as i32 != exit_x {
            let dir = if (gx as i32) < exit_x {
                Direction::Left
            } else {
                Direction::Right
            };
            let (dx, _) = delta(dir);
            let nx = (gx as i32 + dx).clamp(0, wrap - 1) as u16;
            let tile = if Self::is_tile_center(nx, gy) {
                let t = self.tile_at(nx, gy);
                Some([t.0, t.1])
            } else {
                None
            };
            let g = &mut self.state.ghosts[index];
            g.dir = dir;
            g.last_move_dir = dir;
            g.x = nx;
            if let Some(t) = tile {
                g.tile = t;
            }
        } else if gy as i32 > exit_y {
            let ny = (gy as i32 - 1).max(0) as u16;
            let tile = if Self::is_tile_center(gx, ny) {
                let t = self.tile_at(gx, ny);
                Some([t.0, t.1])
            } else {
                None
            };
            let g = &mut self.state.ghosts[index];
            g.dir = Direction::Up;
            g.last_move_dir = Direction::Up;
            g.y = ny;
            if let Some(t) = tile {
                g.tile = t;
            }
        } else {
            let t = self.tile_at(exit_x as u16, exit_y as u16);
            let g = &mut self.state.ghosts[index];
            g.tile = [t.0, t.1];
            g.x = exit_x as u16;
            g.y = exit_y as u16;
            g.in_house = false;
            g.status = GhostStatus::Alive;
            g.dir = Direction::Left;
            g.last_move_dir = Direction::Left;
            g.planned_dir = None;
            g.just_exited = true;
        }
    }

    fn eyes_tick(&mut self, index: usize) {
        let status = self.state.ghosts[index].status;
        match status {
            GhostStatus::Eyes => self.ghost_move_one_pixel(index),
            GhostStatus::EnteringHouse => {
                let exit_x = self.ghost_exit_x() as u16;
                let y = self.state.ghosts[index].y;
                let ny = y.saturating_add(1);
                if index == 0 && ny >= 128 {
                    let tile = self.tile_at(exit_x, 128);
                    let g = &mut self.state.ghosts[index];
                    g.x = exit_x;
                    g.y = 128;
                    g.tile = [tile.0, tile.1];
                    g.status = GhostStatus::Alive;
                    g.in_house = true;
                    g.released = true;
                    g.house_phase = 8;
                    g.dir = Direction::Down;
                    g.last_move_dir = Direction::Down;
                    g.planned_dir = None;
                    g.frightened = false;
                    g.revive_grace = 2;
                    self.house_revived[index] = true;
                    self.state.elroy_suspended = true;
                } else {
                    self.state.ghosts[index].x = exit_x;
                    self.state.ghosts[index].y = ny;
                    self.state.ghosts[index].dir = Direction::Down;
                    if index != 0 && ny >= 128 {
                        self.state.ghosts[index].y = 128;
                        if Self::is_tile_center(exit_x, 128) {
                            let tile = self.tile_at(exit_x, 128);
                            self.state.ghosts[index].tile = [tile.0, tile.1];
                        }
                        let home_x = self.home_x(index);
                        if home_x == exit_x {
                            let release_ready = self.revived_release_ready(index);
                            let g = &mut self.state.ghosts[index];
                            g.status = GhostStatus::Alive;
                            g.in_house = true;
                            g.released = release_ready;
                            g.revived_waiting = !release_ready;
                            g.house_phase = 8;
                            g.dir = Direction::Down;
                            g.planned_dir = None;
                            g.frightened = false;
                            g.revive_grace = 2;
                            self.house_revived[index] = true;
                        } else {
                            self.state.ghosts[index].status = GhostStatus::ReturningHome;
                            self.state.ghosts[index].planned_dir = None;
                        }
                    }
                }
            }
            GhostStatus::ReturningHome => {
                let home_x = self.home_x(index);
                let x = self.state.ghosts[index].x;
                let y = self.state.ghosts[index].y;
                let dir = if x < home_x {
                    Direction::Left
                } else if x > home_x {
                    Direction::Right
                } else {
                    Direction::Up
                };
                self.state.ghosts[index].dir = dir;
                let (dx, dy) = delta(dir);
                let nx = (x as i32 + dx).clamp(0, self.wrap_width() - 1) as u16;
                let ny = (y as i32 + dy).clamp(0, 255) as u16;
                self.state.ghosts[index].x = nx;
                self.state.ghosts[index].y = ny;
                if Self::is_tile_center(nx, ny) {
                    let tile = self.tile_at(nx, ny);
                    self.state.ghosts[index].tile = [tile.0, tile.1];
                }
                if nx == home_x {
                    let release_ready = self.revived_release_ready(index);
                    let (limit, counter) = match index {
                        1 => (
                            self.params.pinky_dot_limit,
                            self.state.release.pinky_counter,
                        ),
                        2 => (self.params.inky_dot_limit, self.state.release.inky_counter),
                        _ => (
                            self.params.clyde_dot_limit,
                            self.state.release.clyde_counter,
                        ),
                    };
                    let can_release =
                        self.state.release.died_in_level || limit == 0 || counter >= limit;
                    let released = release_ready && can_release;
                    let g = &mut self.state.ghosts[index];
                    g.status = GhostStatus::Alive;
                    g.in_house = true;
                    g.released = released;
                    g.revived_waiting = !released;
                    g.house_phase = 8;
                    g.dir = Direction::Down;
                    g.planned_dir = None;
                    g.frightened = false;
                    g.revive_grace = 2;
                    self.house_revived[index] = true;
                }
            }
            _ => {}
        }
    }

    fn active_pattern(&self, index: usize) -> PatternKind {
        let g = &self.state.ghosts[index];
        if self.ghost_slow_tile(g.x, g.y) {
            return PatternKind::Tunnel;
        }
        if self.force_fright_slot {
            return PatternKind::Fright;
        }
        if self.cur_ghost_et > 0 && g.frightened {
            return PatternKind::Fright;
        }
        if index == 0 && !self.state.elroy_suspended {
            if self.cur_elroy2 {
                return PatternKind::Elroy2;
            }
            if self.cur_elroy1 {
                return PatternKind::Elroy1;
            }
        }
        PatternKind::Normal
    }

    fn ghost_tick(&mut self, index: usize, _slot: usize) {
        if self.state.ghosts[index].pending_eyes {
            return;
        }
        if self.state.ghosts[index].status != GhostStatus::Alive {
            self.eyes_tick(index);
            return;
        }
        if self.state.ghosts[index].in_house {
            return;
        }
        if self.state.ghosts[index].just_exited {
            return;
        }
        let pat = self.active_pattern(index);
        let word = match pat {
            PatternKind::Normal => self.state.ghosts[index].normal_pattern,
            PatternKind::Fright => self.state.ghosts[index].fright_pattern,
            PatternKind::Tunnel => self.state.ghosts[index].tunnel_pattern,
            PatternKind::Elroy1 => self.state.ghosts[index].elroy1_pattern,
            PatternKind::Elroy2 => self.state.ghosts[index].elroy2_pattern,
        };
        let bit = (word >> 15) & 1;
        let rotated = word.rotate_left(1);
        match pat {
            PatternKind::Normal => self.state.ghosts[index].normal_pattern = rotated,
            PatternKind::Fright => self.state.ghosts[index].fright_pattern = rotated,
            PatternKind::Tunnel => self.state.ghosts[index].tunnel_pattern = rotated,
            PatternKind::Elroy1 => self.state.ghosts[index].elroy1_pattern = rotated,
            PatternKind::Elroy2 => self.state.ghosts[index].elroy2_pattern = rotated,
        }
        if bit == 1 {
            self.ghost_move_one_pixel(index);
        }
    }

    fn house_move(&mut self, defer_clyde_clear: bool) {
        let exit_x = self.ghost_exit_x();
        let exit_y = self.ghost_exit_y();
        let center_y = self.house_center_y();
        let wrap = self.wrap_width_for_house();
        if !self.state.release.died_in_level {
            for index in 1..4 {
                let limit = match index {
                    1 => self.params.pinky_dot_limit,
                    2 => self.params.inky_dot_limit,
                    _ => self.params.clyde_dot_limit,
                };
                let counter = match index {
                    1 => self.state.release.pinky_counter,
                    2 => self.state.release.inky_counter,
                    _ => self.state.release.clyde_counter,
                };
                let g = &self.state.ghosts[index];
                if g.in_house
                    && g.status == GhostStatus::Alive
                    && g.revived_waiting
                    && !g.released
                    && (limit == 0 || counter >= limit)
                {
                    self.begin_leaving_house(index);
                }
            }
        }
        for index in 0..4 {
            let g = &self.state.ghosts[index];
            if !g.in_house || g.status != GhostStatus::Alive {
                continue;
            }
            if index == 3 && g.released && self.state.elroy_suspended && !defer_clyde_clear {
                self.state.elroy_suspended = false;
            }
            let raw = self.state.ghosts[index].house_phase as i32 + 8;
            let m = raw / 16;
            self.state.ghosts[index].house_phase = (raw % 16) as u8;
            if m <= 0 {
                continue;
            }
            let released = self.state.ghosts[index].released;
            if index == 0 && released && self.state.ghosts[index].dir == Direction::Up {
                self.state.ghosts[index].last_move_dir = Direction::Up;
            }
            if !released {
                let _ = (center_y, wrap);
                self.house_step_waiting(index);
            } else {
                let gx = self.state.ghosts[index].x;
                let gy = self.state.ghosts[index].y;
                if gx as i32 != exit_x {
                    let dir = if (gx as i32) < exit_x {
                        Direction::Left
                    } else {
                        Direction::Right
                    };
                    let (dx, _) = delta(dir);
                    let nx = (gx as i32 + dx).clamp(0, wrap - 1) as u16;
                    let tile = if Self::is_tile_center(nx, gy) {
                        let t = self.tile_at(nx, gy);
                        Some([t.0, t.1])
                    } else {
                        None
                    };
                    let g = &mut self.state.ghosts[index];
                    g.dir = dir;
                    g.x = nx;
                    if let Some(t) = tile {
                        g.tile = t;
                    }
                } else if gy as i32 > exit_y {
                    let ny = (gy as i32 - 1).max(0) as u16;
                    let tile = if Self::is_tile_center(gx, ny) {
                        let t = self.tile_at(gx, ny);
                        Some([t.0, t.1])
                    } else {
                        None
                    };
                    let mut exited = false;
                    {
                        let g = &mut self.state.ghosts[index];
                        g.dir = Direction::Up;
                        g.y = ny;
                        if let Some(t) = tile {
                            g.tile = t;
                        }
                        if g.y as i32 <= exit_y {
                            g.x = exit_x as u16;
                            g.y = exit_y as u16;
                            exited = true;
                        }
                    }
                    if exited {
                        let t = self.tile_at(exit_x as u16, exit_y as u16);
                        let g = &mut self.state.ghosts[index];
                        g.tile = [t.0, t.1];
                        g.in_house = false;
                        g.status = GhostStatus::Alive;
                        g.dir = Direction::Left;
                        g.planned_dir = None;
                        g.just_exited = true;
                        if index == 0 {
                            self.state.elroy_resume_pending = true;
                        }
                    }
                } else {
                    let g = &mut self.state.ghosts[index];
                    g.x = exit_x as u16;
                    g.y = exit_y as u16;
                    g.in_house = false;
                    g.status = GhostStatus::Alive;
                    g.dir = Direction::Left;
                    g.planned_dir = None;
                    g.just_exited = true;
                }
            }
        }
    }

    fn wrap_width_for_house(&self) -> i32 {
        self.wrap_width()
    }

    fn eat_ghost(&mut self, index: usize, slot: usize, events: &mut Vec<Event>) {
        let points = 200u32 << self.state.ghosts_eaten.min(3);
        self.state.score = self.state.score.saturating_add(points);
        self.state.ghosts_eaten = self.state.ghosts_eaten.saturating_add(1);
        events.push(Event::GhostEaten { index });
        let g = &mut self.state.ghosts[index];
        g.pending_eyes = true;
        g.fright_candidate = None;
        if index == 0 {
            self.state.elroy_suspended = true;
        }
        let eaten = self.state.ghosts_eaten.clamp(1, 4) as u8;
        self.state.pending_special_value = Some(160 + 4 * (eaten - 1));
        self.state.pending_special_ready = slot == 0;
        let frame_mod = (self.state.frame % 6) as u32;
        let insert_offset = if slot == 0 { 0 } else { 1 };
        let insert_mod = (frame_mod + insert_offset) % 6;
        let mut gap = (5 + 6 - insert_mod) % 6;
        if gap == 0 {
            gap = 6;
        }
        let wait = 54 + insert_offset + gap;
        self.state.freeze_ticks = (2 * wait + if slot == 0 { 1 } else { 0 }) as u32;
    }

    fn find_collision(&self, px: u16, py: u16) -> Option<Collision> {
        let (pc, pr) = self.tile_at(px, py);
        for (index, g) in self.state.ghosts.iter().enumerate().rev() {
            if g.pending_eyes || g.status != GhostStatus::Alive || g.in_house {
                continue;
            }
            let (gc, gr) = self.tile_at(g.x, g.y);
            if gc == pc && gr == pr {
                if g.frightened && self.state.energizer_timer > 0 {
                    return Some(Collision::GhostEat(index));
                }
                return Some(Collision::PacmanDeath(index));
            }
        }
        // Blue ghosts also collide on sprite proximity (ghost minus Pac-Man in 0..=3
        // pixels on both axes), checked only after the tile-equality pass.
        if self.state.energizer_timer > 0 {
            for (index, g) in self.state.ghosts.iter().enumerate().rev() {
                if g.pending_eyes || g.status != GhostStatus::Alive || g.in_house {
                    continue;
                }
                if !g.frightened {
                    continue;
                }
                let dx = (g.x as u8).wrapping_sub(px as u8);
                let dy = (g.y as u8).wrapping_sub(py as u8);
                if dx < 4 && dy < 4 {
                    return Some(Collision::GhostEat(index));
                }
            }
        }
        None
    }

    fn death_increment_timers(&mut self) {
        let total: u32 = self.params.mode_phases.iter().sum();
        if self.state.mode_timer < total {
            self.state.mode_timer = self.state.mode_timer.saturating_add(1);
        }
        let home_limit = self.params.home_timer_frames;
        if home_limit > 0 && self.state.pacman.pause_frames == 0 {
            let next = self.state.release.home_timer.saturating_add(1);
            if next >= home_limit {
                self.state.release.home_timer = 0;
            } else {
                self.state.release.home_timer = next;
            }
        }
    }

    fn start_death(&mut self, ghost_index: usize, late_slot: bool) {
        self.state.death_flag = (ghost_index as u8).saturating_add(1);
        self.state.death_late_slot = late_slot;
        self.state.level_substate = 3;
        self.state.death_age = 0;
        self.state.energizer_timer = 0;
        self.state.ghosts_eaten = 0;
        for g in &mut self.state.ghosts {
            g.frightened = false;
        }
        self.death_increment_timers();
        // The resume delay follows the free-running frame counter, not mode_timer (which is
        // reset at level start and after deaths).
        let frame_mod = ((self.state.frame + 1) % 6) as u16;
        self.state.death_resume_threshold = 118 - ((frame_mod + 1) % 6);
    }

    fn zero_actor_positions(&mut self) {
        self.state.pacman.x = 0;
        self.state.pacman.y = 0;
        for g in &mut self.state.ghosts {
            g.x = 0;
            g.y = 0;
            g.tile = [0, 0];
            g.status = GhostStatus::Alive;
            g.frightened = false;
            g.pending_eyes = false;
            g.pending_eyes_default_sprite = false;
            g.revive_grace = 0;
        }
    }

    fn reset_positions_after_death(&mut self) {
        let board = self.board.clone();
        let params = self.params.clone();
        let ghost_house = board.ghost_house.clone();
        let exit_x = (ghost_house.exit[0] as i16 - board.tile_x_offset) * 8;
        let exit_y = board
            .pixel_at_tile(ghost_house.exit[0], ghost_house.exit[1])
            .1 as i16;
        let p_units = params.pacman_speed / 5;
        let pn = pattern_word(p_units, pacman_normal_phase(p_units));
        let pf_units = if params.pacman_fright_speed > 0 {
            params.pacman_fright_speed / 5
        } else {
            p_units
        };
        let pf = pattern_word(pf_units, pacman_fright_phase(pf_units));
        self.state.pacman = PacmanState {
            x: board.pacman_start[0],
            y: board.pacman_start[1],
            dir: Some(Direction::Left),
            desired: None,
            speed_phase: 0,
            pause_frames: 2,
            corner_from: None,
            phase_hold: false,
            pause_advances: false,
            normal_pattern: pn,
            fright_pattern: pf,
            sprite_phase: 4,
            sprite_dir: Direction::Left,
            sprite_prev_pause: false,
            sprite: 194,
            display_sprite: 194,
        };
        let g_units = params.ghost_speed / 5;
        let gf_units = if params.ghost_fright_speed > 0 {
            params.ghost_fright_speed / 5
        } else {
            9
        };
        let gf = pattern_word(gf_units, ghost_fright_phase(gf_units));
        let t_units = params.tunnel_speed / 5;
        let tunnel_word = pattern_word(t_units, tunnel_phase(t_units));
        let e1_units = params.elroy1_speed / 5;
        let e2_units = params.elroy2_speed / 5;
        let e1_word = pattern_word(e1_units, elroy_phase(e1_units));
        let e2_word = pattern_word(e2_units, elroy_phase(e2_units));
        for index in 0..4 {
            let (x, y) = if index == 0 {
                (exit_x as u16, exit_y as u16)
            } else {
                (board.ghost_starts[index][0], board.ghost_starts[index][1])
            };
            let (col, row) = board.tile_at_pixel(x, y);
            let in_house = index != 0
                && col >= ghost_house.min[0] as i16
                && col <= ghost_house.max[0] as i16
                && row >= ghost_house.min[1] as i16
                && row <= ghost_house.max[1] as i16;
            let g = &mut self.state.ghosts[index];
            g.x = x;
            g.y = y;
            g.tile = [col, row];
            g.in_house = in_house;
            g.released = !in_house;
            g.revived_waiting = false;
            g.status = GhostStatus::Alive;
            g.frightened = false;
            g.planned_dir = None;
            g.fright_candidate = None;
            g.pending_eyes = false;
            g.just_exited = false;
            g.house_phase = 0;
            g.normal_pattern = pattern_word(g_units, ghost_normal_phase(g_units, false));
            g.fright_pattern = gf;
            g.tunnel_pattern = tunnel_word;
            g.elroy1_pattern = e1_word;
            g.elroy2_pattern = e2_word;
            if index == 0 {
                g.dir = Direction::Left;
            } else if x as i32 == exit_x as i32 {
                g.dir = Direction::Down;
            } else {
                g.dir = Direction::Up;
            }
            g.last_move_dir = g.dir;
        }
        self.state.energizer_timer = 0;
        self.state.ghosts_eaten = 0;
        self.state.phase = ModePhase::Scatter;
        self.state.release.global_dot_counter = 0;
        self.state.release.home_timer = 0;
        self.state.elroy_suspended = true;
        self.state.elroy1 = false;
        self.state.elroy2 = false;
        self.state.ghost_reverse = [false; 4];
        if self.params.fright_frames > 0 {
            self.state.rng = 0;
        }
        self.zero_fright_pending_rng = [false; 4];
        self.state.ghost_freeze = 0;
        self.state.freeze_ticks = 0;
        self.state.house_move_phase = 0;
    }

    fn update_ghost_sprite_parity(&mut self, prev_mode_timer: u32) {
        if prev_mode_timer > 0 && matches!(self.state.level_substate, 3 | 4 | 6 | 12) {
            self.state.ghost_sprite_clock = (self.state.ghost_sprite_clock + 1) & 7;
            if self.state.ghost_sprite_clock == 0 {
                self.state.ghost_sprite_parity = !self.state.ghost_sprite_parity;
            }
        }
        if self.state.death_age == 227 {
            self.state.ghost_sprite_parity = false;
            self.state.ghost_sprite_clock = 0;
        }
    }

    fn refresh_ghost_sprites(&mut self) {
        let parity = self.state.ghost_sprite_parity;
        for ghost in &mut self.state.ghosts {
            ghost.sprite = ghost_sprite_value(ghost.sprite_dir, parity);
        }
    }

    fn shift_sprite_histories(&mut self, prev: &SpritePrev) {
        for index in 0..4 {
            let old_prev_dir = self.state.ghosts[index].sprite_prev_dir;
            let planned_prev = prev.ghost_planned[index];
            let ghost = &mut self.state.ghosts[index];
            ghost.sprite_prev2_dir = old_prev_dir;
            ghost.sprite_prev_dir = ghost.dir;
            ghost.sprite_prev_in_house = ghost.in_house;
            ghost.sprite_prev2_planned = planned_prev;
        }
    }

    fn ghost_display_dirs(&self) -> [Direction; 4] {
        let frame = self.state.frame;
        std::array::from_fn(|index| {
            let ghost = &self.state.ghosts[index];
            if frame == 1 && !self.state.suppress_initial_sprite_frame {
                match index {
                    0 => Direction::Left,
                    1 => Direction::Down,
                    _ => Direction::Up,
                }
            } else if ghost.sprite_prev_dir != ghost.sprite_prev2_dir && !ghost.sprite_prev_in_house
            {
                ghost.sprite_prev_dir
            } else if let Some(planned) = ghost.sprite_prev2_planned {
                planned
            } else if ghost.sprite_prev_in_house {
                if ghost.revive_grace > 0 {
                    ghost.sprite_prev_dir
                } else {
                    ghost.last_move_dir
                }
            } else if ghost.revive_grace > 0 || ghost.dir == ghost.sprite_prev_dir {
                ghost.sprite_prev_dir
            } else {
                ghost.last_move_dir
            }
        })
    }

    fn assign_live_sprites(&mut self, prev: &SpritePrev, pacman_sprite: u8, ghost_pics: [u8; 4]) {
        let fright_display = prev.energizer_timer > 0;
        let prev_pending = prev.ghost_pending_eyes.iter().any(|&pending| pending);
        let now_pending = self.state.ghosts.iter().any(|ghost| ghost.pending_eyes);
        if now_pending && !prev_pending {
            self.state.pending_eyes_parity = Some(self.state.ghost_sprite_parity);
        }
        let display_parity = if prev_pending {
            self.state
                .pending_eyes_parity
                .unwrap_or(self.state.ghost_sprite_parity)
        } else {
            self.state.ghost_sprite_parity
        };
        let blue_sprite = 112 + if display_parity { 4 } else { 0 };
        let mut pics = ghost_pics;
        for (index, pic) in pics.iter_mut().enumerate() {
            let blue = fright_display
                && prev.ghost_status[index] == GhostStatus::Alive
                && prev.ghost_frightened[index];
            if blue {
                *pic = blue_sprite;
            }
        }
        let show_special = if prev_pending && prev.pending_special_ready {
            prev.pending_special_value
        } else {
            None
        };
        let old_pinky_sprite = self.state.ghosts[1].sprite;
        let old_displaced = self.state.displaced_pinky_sprite;
        self.state.pacman.display_sprite = pacman_sprite;
        if !prev.freeze_active {
            if fright_display {
                self.state.ghosts[0].sprite = pacman_sprite;
                for index in 1..4 {
                    self.state.ghosts[index].sprite = pics[index];
                }
                self.state.pacman.sprite = pics[0];
            } else {
                for index in 0..4 {
                    self.state.ghosts[index].sprite = pics[index];
                }
                self.state.pacman.sprite = pacman_sprite;
            }
        }
        if let Some(value) = show_special {
            let displaced = match old_displaced {
                Some(sprite) => sprite,
                None => old_pinky_sprite,
            };
            self.state.displaced_pinky_sprite = Some(displaced);
            self.state.ghosts[1].sprite = value;
            let eaten_index = prev
                .ghost_pending_eyes
                .iter()
                .position(|&pending| pending)
                .or_else(|| self.state.ghosts.iter().position(|g| g.pending_eyes));
            match eaten_index {
                Some(0) if fright_display => self.state.pacman.sprite = displaced,
                Some(index) if index != 1 => self.state.ghosts[index].sprite = displaced,
                _ => {}
            }
        } else {
            self.state.displaced_pinky_sprite = None;
            if prev.freeze_active {
                if prev_pending {
                    self.state.ghosts[1].sprite = pics[1];
                } else if old_displaced.is_some() && fright_display {
                    self.state.pacman.sprite = pics[0];
                }
            }
        }
        if prev_pending && !prev.pending_special_ready && now_pending {
            self.state.pending_special_ready = true;
        }
        for index in 0..4 {
            if self.state.ghosts[index].pending_eyes_default_sprite {
                if prev.freeze_active {
                    self.state.ghosts[index].sprite = 128;
                }
                self.state.ghosts[index].pending_eyes_default_sprite = false;
            }
        }
        for index in 0..4 {
            if prev.ghost_pending_eyes[index]
                && !self.state.ghosts[index].pending_eyes
                && prev.freeze_active
            {
                self.state.ghosts[index].pending_eyes_default_sprite = true;
            }
        }
        if !now_pending && !prev_pending {
            self.state.pending_eyes_parity = None;
        }
    }

    fn finish_house_phase(&mut self) {
        if self.state.freeze_ticks == 0 {
            let move_now = self.state.house_move_phase == 8;
            let new_phase = if move_now { 0 } else { 8 };
            self.state.house_move_phase = new_phase;
            for index in 0..4 {
                if self.house_revived[index] {
                    self.state.ghosts[index].house_phase = new_phase;
                    if move_now {
                        if self.state.ghosts[index].released {
                            self.house_step_released(index);
                        } else {
                            self.house_step_waiting(index);
                            let g = &mut self.state.ghosts[index];
                            g.last_move_dir = g.dir;
                        }
                    }
                }
            }
        }
        self.house_revived = [false; 4];
    }

    fn finish_sprites_live(&mut self, prev: &SpritePrev) {
        self.update_ghost_sprite_parity(prev.mode_timer);
        let parity = self.state.ghost_sprite_parity;
        let display_dirs = self.ghost_display_dirs();
        let mut ghost_pics = [0u8; 4];
        for index in 0..4 {
            self.state.ghosts[index].sprite_dir = display_dirs[index];
            ghost_pics[index] = ghost_sprite_value(display_dirs[index], parity);
        }

        let old_p = &prev.pacman;
        let wrap = self.wrap_width();
        let dx = wrapped_axis_delta(old_p.x, self.state.pacman.x, wrap).unsigned_abs() as u8;
        let dy = (self.state.pacman.y as i32 - old_p.y as i32).unsigned_abs() as u8;
        let moves = dx.max(dy);
        let phase_moves = match self.state.pacman.dir {
            Some(Direction::Left | Direction::Right) => dx,
            Some(Direction::Up | Direction::Down) => dy,
            None => moves,
        };
        let dot = self.state.dots_eaten > prev.dots_eaten;
        let pause = moves == 0 && old_p.pause_frames > 0;
        let prev_pause = self.state.pacman.sprite_prev_pause;
        let phase = self.state.pacman.sprite_phase;
        let sprite_dir = self.state.pacman.sprite_dir;
        let pacman_sprite = if prev.freeze_active {
            prev.pacman.display_sprite
        } else {
            pacman_sprite_for(
                prev.pacman.dir.unwrap_or(Direction::Left),
                prev.pacman.x,
                prev.pacman.y,
            )
        };
        let _ = (dot, pause, prev_pause, phase, sprite_dir);

        let mut new_phase = phase;
        if self.state.pacman.dir != old_p.dir {
            if let Some(new_dir) = self.state.pacman.dir {
                let reversal = old_p
                    .dir
                    .map(|old_dir| opposite(old_dir) == new_dir)
                    .unwrap_or(false);
                if reversal {
                    new_phase = (7u8.wrapping_sub(new_phase)) & 7;
                } else if old_p.corner_from == Some(new_dir) {
                    new_phase = new_phase.wrapping_sub(1) & 7;
                } else if old_p.corner_from == Some(opposite(new_dir)) {
                    new_phase = (2u8.wrapping_sub(phase)) & 7;
                } else {
                    new_phase = (sprite_turn_offset(new_dir) + 7) & 7;
                }
            }
        }
        new_phase = new_phase.wrapping_add(phase_moves) & 7;
        self.state.pacman.sprite_phase = new_phase;
        if moves > 0 {
            if let Some(dir) = self.state.pacman.dir {
                self.state.pacman.sprite_dir = dir;
            }
        }
        self.state.pacman.sprite_prev_pause = pause;

        for index in 0..4 {
            if self.state.ghosts[index].revive_grace >= 2 {
                continue;
            }
            let (old_x, old_y) = prev.ghost_pos[index];
            let new_x = self.state.ghosts[index].x;
            let new_y = self.state.ghosts[index].y;
            let gdx = wrapped_axis_delta(old_x, new_x, wrap);
            let gdy = new_y as i32 - old_y as i32;
            if gdx != 0 || gdy != 0 {
                let move_dir = if gdx != 0 {
                    if gdx > 0 {
                        Direction::Left
                    } else {
                        Direction::Right
                    }
                } else if gdy > 0 {
                    Direction::Down
                } else {
                    Direction::Up
                };
                self.state.ghosts[index].last_move_dir = move_dir;
            }
        }
        self.assign_live_sprites(prev, pacman_sprite, ghost_pics);
        for ghost in &mut self.state.ghosts {
            ghost.revive_grace = ghost.revive_grace.saturating_sub(1);
        }
        self.shift_sprite_histories(prev);
    }

    fn finish_sprites_collision(&mut self, prev: &SpritePrev) {
        self.update_ghost_sprite_parity(prev.mode_timer);
        let display_dirs = self.ghost_display_dirs();
        for index in 0..4 {
            self.state.ghosts[index].sprite_dir = display_dirs[index];
        }
        self.refresh_ghost_sprites();
        self.state.pacman.sprite = pacman_sprite_for(
            prev.pacman.dir.unwrap_or(Direction::Left),
            prev.pacman.x,
            prev.pacman.y,
        );
        self.shift_sprite_histories(prev);
    }

    fn finish_sprites_death(&mut self, prev: &SpritePrev) {
        self.update_ghost_sprite_parity(prev.mode_timer);
        let display_dirs = self.ghost_display_dirs();
        for index in 0..4 {
            self.state.ghosts[index].sprite_dir = display_dirs[index];
        }
        let age = self.state.death_age;
        if matches!(age, 227 | 228 | 229) {
            for ghost in &mut self.state.ghosts {
                ghost.sprite_dir = Direction::Right;
            }
        } else if age >= 230 {
            for (index, ghost) in self.state.ghosts.iter_mut().enumerate() {
                ghost.sprite_dir = match index {
                    0 => Direction::Left,
                    1 => Direction::Down,
                    _ => Direction::Up,
                };
            }
        }
        self.refresh_ghost_sprites();
        match age {
            1..=60 => {}
            61..=226 => {
                if let Some(sprite) = death_sprite_for_age(age, self.state.death_late_slot) {
                    self.state.pacman.sprite = sprite;
                }
            }
            227 | 228 => self.state.pacman.sprite = 184,
            229 => self.state.pacman.sprite = 176,
            _ if age >= 230 => self.state.pacman.sprite = 194,
            _ => {}
        }
        if age == 228 {
            for index in 0..4 {
                self.state.ghosts[index].last_move_dir = self.state.ghosts[index].dir;
            }
        }
        self.shift_sprite_histories(prev);
    }

    fn reset_level_counters_and_dots(&mut self) {
        self.state.dots_eaten = 0;
        let total = self
            .board
            .tiles
            .iter()
            .filter(|t| matches!(t, Tile::Dot | Tile::Energizer))
            .count() as u16;
        self.state.dots_remaining = total;
        self.state.eaten_mask.clear();
        self.state.release.died_in_level = false;
        self.state.release.global_dot_counter = 0;
        self.state.release.pinky_counter = 0;
        self.state.release.inky_counter = 0;
        self.state.release.clyde_counter = 0;
        self.state.release.home_timer = 0;
        self.zero_fright_pending_rng = [false; 4];
        self.clear_fruit();
        self.state.fruit_spawned = 0;
    }

    /// Set up actors, patterns and sprites for the current raw level's live start.
    /// `frame_zero` is the first live frame (mode timers 0); otherwise the settled
    /// start state one frame later (mode timers 1).
    fn initialize_level_start(&mut self, frame_zero: bool) {
        let board = self.board.clone();
        let params = LevelParams::for_pacman(self.state.level.saturating_add(1));
        let ghost_house = board.ghost_house.clone();
        let exit_x = (ghost_house.exit[0] as i32 - board.tile_x_offset as i32) * 8;
        let p_units = params.pacman_speed / 5;
        let pn = pattern_word(p_units, pacman_normal_phase(p_units));
        let pf_units = if params.pacman_fright_speed > 0 {
            params.pacman_fright_speed / 5
        } else {
            p_units
        };
        let pf = pattern_word(pf_units, pacman_fright_phase(pf_units));
        let g_units = params.ghost_speed / 5;
        let gf_units = if params.ghost_fright_speed > 0 {
            params.ghost_fright_speed / 5
        } else {
            9
        };
        let gf = pattern_word(gf_units, ghost_fright_phase(gf_units));
        let t_units = params.tunnel_speed / 5;
        let tunnel_word = pattern_word(t_units, tunnel_phase(t_units));
        let e1_units = params.elroy1_speed / 5;
        let e2_units = params.elroy2_speed / 5;
        let e1_word = pattern_word(e1_units, elroy_phase(e1_units));
        let e2_word = pattern_word(e2_units, elroy_phase(e2_units));
        let limits = [
            0u16,
            params.pinky_dot_limit,
            params.inky_dot_limit,
            params.clyde_dot_limit,
        ];
        let ghosts: [GhostState; 4] = std::array::from_fn(|index| {
            let (x, y) = if index == 0 && frame_zero {
                (exit_x as u16, board.ghost_starts[0][1])
            } else {
                (board.ghost_starts[index][0], board.ghost_starts[index][1])
            };
            let (col, row) = board.tile_at_pixel(x, y);
            let in_house = col >= ghost_house.min[0] as i16
                && col <= ghost_house.max[0] as i16
                && row >= ghost_house.min[1] as i16
                && row <= ghost_house.max[1] as i16;
            let released = if in_house { limits[index] == 0 } else { true };
            let mut dir = if in_house {
                Direction::Up
            } else {
                Direction::Left
            };
            if in_house && released {
                if x as i32 != exit_x {
                    dir = if (x as i32) < exit_x {
                        Direction::Left
                    } else {
                        Direction::Right
                    };
                } else {
                    dir = Direction::Up;
                }
            }
            let initial_sprite_dir = match index {
                0 => Direction::Left,
                1 => Direction::Down,
                _ => Direction::Up,
            };
            GhostState {
                x,
                y,
                dir,
                status: GhostStatus::Alive,
                frightened: false,
                speed_phase: 0,
                speed_units: 0,
                in_house,
                planned_dir: None,
                normal_phase: 0,
                normal_units: 0,
                normal_s: 0,
                in_tunnel: false,
                tunnel_edge: false,
                slow_remaining: 0,
                tunnel_shifted: false,
                slow_cooldown: false,
                tile: [col, row],
                normal_pattern: pattern_word(g_units, ghost_normal_phase(g_units, index == 0)),
                fright_pattern: gf,
                tunnel_pattern: tunnel_word,
                elroy1_pattern: e1_word,
                elroy2_pattern: e2_word,
                released,
                revived_waiting: false,
                house_phase: if frame_zero { 0 } else { 8 },
                fright_candidate: None,
                pending_eyes: false,
                pending_eyes_default_sprite: false,
                revive_grace: 0,
                just_exited: false,
                sprite: ghost_sprite_value(initial_sprite_dir, false),
                sprite_dir: initial_sprite_dir,
                last_move_dir: dir,
                sprite_prev_dir: dir,
                sprite_prev2_dir: dir,
                sprite_prev_in_house: in_house,
                sprite_prev2_planned: None,
            }
        });
        let timer = if frame_zero { 0u32 } else { 1u32 };
        self.params = params;
        self.state.pacman = PacmanState {
            x: board.pacman_start[0],
            y: board.pacman_start[1],
            dir: Some(Direction::Left),
            desired: None,
            speed_phase: 0,
            pause_frames: 0,
            corner_from: None,
            phase_hold: false,
            pause_advances: false,
            normal_pattern: pn,
            fright_pattern: pf,
            sprite_phase: 4,
            sprite_dir: Direction::Left,
            sprite_prev_pause: false,
            sprite: 194,
            display_sprite: 194,
        };
        self.state.ghosts = ghosts;
        self.state.mode_timer = timer;
        self.state.energizer_timer = 0;
        self.state.ghosts_eaten = 0;
        self.state.phase = ModePhase::Scatter;
        self.state.release = GhostReleaseState {
            home_timer: timer as u16,
            ..GhostReleaseState::default()
        };
        self.state.done = false;
        self.state.ghost_reverse = [false; 4];
        self.state.ghost_freeze = 0;
        self.state.elroy1 = false;
        self.state.elroy2 = false;
        self.state.elroy_suspended = false;
        self.state.rng = 0;
        self.state.energizer_count = 0;
        self.state.freeze_ticks = 0;
        self.state.death_flag = 0;
        self.state.level_substate = 3;
        self.state.death_age = 0;
        self.state.level_clear_age = 0;
        self.state.death_late_slot = false;
        self.state.death_resume_threshold = 0;
        self.state.ghost_sprite_parity = false;
        self.state.ghost_sprite_clock = 0;
        self.state.house_move_phase = if frame_zero { 0 } else { 8 };
        self.state.level_start_pending = frame_zero;
        self.state.level_clear_intermission = 0;
        self.state.pending_eyes_parity = None;
        self.state.pending_special_value = None;
        self.state.pending_special_ready = false;
        self.state.displaced_pinky_sprite = None;
        self.state.elroy_resume_pending = false;
        self.state.suppress_initial_sprite_frame = false;
        self.cur_slot = 1;
        self.cur_ghost_et = 0;
        self.cur_elroy1 = false;
        self.cur_elroy2 = false;
        self.cur_phase = ModePhase::Scatter;
        self.force_fright_slot = false;
        self.dot_released_clyde_early = false;
        self.pending_dot_release = [false; 4];
        self.zero_fright_new_reverse = [false; 4];
        self.zero_fright_pending_rng = [false; 4];
        self.zero_fright_event = false;
        self.ghost_et_arr = [0, 0];
        self.sync_elroy();
    }

    fn step_level_clear(
        &mut self,
        action: Action,
        events: Vec<Event>,
        prev: &SpritePrev,
    ) -> StepResult {
        let age = self.state.level_clear_age.saturating_add(1);
        self.state.level_clear_age = age;
        let clear_frame_mod = (self.state.frame.saturating_sub(age as u64) % 6) as u32;
        // Ghost hide waits for the six-frame cadence at frame mod 6 == 5 after 117 frames.
        let anchor_age = 117 + ((5 + 6 - ((clear_frame_mod + 117) % 6)) % 6);
        if age == 1 {
            self.state.level_substate = 12;
            self.state.pacman.sprite = pacman_sprite_value(2, self.state.pacman.sprite_dir);
            self.clear_fruit();
        } else if age == 2 {
            self.state.level_substate = 13;
        } else if age >= anchor_age {
            let delta = age - anchor_age;
            if delta == 114 {
                let next_raw = self.state.level.saturating_add(1);
                self.state.level_clear_intermission = match next_raw {
                    2 => 1,
                    5 => 2,
                    9 | 13 | 17 => 3,
                    _ => 0,
                };
            }
            let intermission = match self.state.level_clear_intermission {
                1 => Some(1u8),
                2 => Some(2u8),
                3 => Some(3u8),
                _ => None,
            };
            match delta {
                0 => {
                    self.state.level_substate = 15;
                    for ghost in &mut self.state.ghosts {
                        ghost.x = 0;
                        ghost.y = 0;
                        ghost.tile = [0, 0];
                    }
                }
                d if d <= 96 && d % 12 == 0 => {
                    self.state.level_substate = 15 + ((d / 12) as u8) * 2;
                }
                97 => {
                    self.state.mode_timer = 0;
                    self.state.pacman.x = 0;
                    self.state.pacman.y = 0;
                    self.state.release.global_dot_counter = 0;
                    self.state.elroy1 = false;
                    self.state.elroy2 = false;
                }
                99 => {
                    self.state.pacman.x = 8;
                    self.state.pacman.y = 148;
                    self.state.pacman.sprite = 184;
                    for ghost in &mut self.state.ghosts {
                        ghost.x = 0;
                        ghost.y = 148;
                        ghost.sprite = 128;
                    }
                }
                100 => {
                    self.state.pacman.sprite = 176;
                }
                101 => {
                    self.state.pacman.sprite = 194;
                    for ghost in &mut self.state.ghosts {
                        ghost.sprite = 144;
                    }
                }
                114 => {
                    self.state.level_substate = if intermission.is_some() { 32 } else { 34 };
                }
                115 if intermission.is_none() => {
                    self.state.level_substate = 35;
                    self.state.level = self.state.level.saturating_add(1);
                    self.params = LevelParams::for_pacman(self.state.level.saturating_add(1));
                    self.reset_level_counters_and_dots();
                    if self.state.level == 255 {
                        if let Some(tiles) = self.board.kill_screen_tiles.clone() {
                            if tiles.len() == self.board.width as usize * self.board.height as usize
                            {
                                self.board.tiles = tiles;
                            }
                        }
                    }
                }
                116 if intermission.is_none() => {
                    self.state.level_substate = 36;
                }
                118 if intermission.is_none() => {
                    self.state.pacman.x = 0;
                    self.state.pacman.y = 0;
                    for ghost in &mut self.state.ghosts {
                        ghost.x = 0;
                        ghost.y = 0;
                    }
                }
                120 if intermission.is_none() => {
                    self.state.pacman.sprite = 184;
                    for ghost in &mut self.state.ghosts {
                        ghost.sprite = 128;
                    }
                }
                121 if intermission.is_none() => {
                    let board = self.board.clone();
                    let exit_x = (board.ghost_house.exit[0] as i16 - board.tile_x_offset) * 8;
                    self.state.pacman.x = board.pacman_start[0];
                    self.state.pacman.y = board.pacman_start[1];
                    for (index, ghost) in self.state.ghosts.iter_mut().enumerate() {
                        ghost.x = if index == 0 {
                            exit_x as u16
                        } else {
                            board.ghost_starts[index][0]
                        };
                        ghost.y = board.ghost_starts[index][1];
                    }
                }
                122 if intermission.is_none() => {
                    self.state.pacman.sprite = 176;
                }
                123 if intermission.is_none() => {
                    self.state.pacman.sprite = 194;
                    let dirs = [
                        Direction::Left,
                        Direction::Down,
                        Direction::Up,
                        Direction::Up,
                    ];
                    for (index, ghost) in self.state.ghosts.iter_mut().enumerate() {
                        ghost.sprite = ghost_sprite_value(dirs[index], false);
                    }
                }
                d if intermission.is_some() => {
                    let kind = intermission.unwrap();
                    let (sub33_at, sub34_at, inc_at, sub36_at, live_at): (
                        Option<u32>,
                        Option<u32>,
                        u32,
                        u32,
                        u32,
                    ) = match kind {
                        1 => (Some(723), None, 750, 751, 870),
                        2 => (None, Some(624), 625, 626, 744),
                        _ => (Some(606), None, 636, 637, 756),
                    };
                    if sub33_at == Some(d) {
                        self.state.level_substate = 33;
                    }
                    if sub34_at == Some(d) {
                        self.state.level_substate = 34;
                    }
                    if d == inc_at {
                        self.state.level_substate = 35;
                        self.state.level = self.state.level.saturating_add(1);
                        self.params = LevelParams::for_pacman(self.state.level.saturating_add(1));
                        self.reset_level_counters_and_dots();
                    }
                    if d == sub36_at {
                        self.state.level_substate = 36;
                    }
                    if d == live_at {
                        self.initialize_level_start(true);
                    }
                }
                234 if intermission.is_none() => {
                    self.initialize_level_start(true);
                }
                _ => {}
            }
        }
        if self.state.level_substate != 3 {
            self.update_ghost_sprite_parity(prev.mode_timer);
            if age < anchor_age + 99 {
                let display_dirs = self.ghost_display_dirs();
                let parity = self.state.ghost_sprite_parity;
                for index in 0..4 {
                    self.state.ghosts[index].sprite_dir = display_dirs[index];
                    self.state.ghosts[index].sprite =
                        ghost_sprite_value(display_dirs[index], parity);
                }
            }
            self.shift_sprite_histories(prev);
        }
        self.state.pacman.desired = action.direction();
        StepResult {
            events,
            done: self.state.done,
        }
    }

    fn step_death(&mut self, action: Action, events: Vec<Event>, prev: &SpritePrev) -> StepResult {
        let age = self.state.death_age.saturating_add(1);
        self.state.death_age = age;
        if self.state.lives == 0 && age > 220 {
            match age {
                221 => {
                    self.state.level_substate = 6;
                    self.state.release.died_in_level = true;
                }
                222 | 223 => {
                    self.state.level_substate = 7;
                }
                341 => {
                    self.state.level_substate = 0;
                    self.state.game_state = 1;
                }
                _ => {}
            }
            self.update_ghost_sprite_parity(prev.mode_timer);
            self.refresh_ghost_sprites();
            self.state.pacman.desired = action.direction();
            return StepResult {
                events,
                done: self.state.done,
            };
        }
        if age <= 220 {
            self.death_increment_timers();
        }
        let flag = if self.state.death_late_slot {
            match age {
                0..=59 => self.state.death_flag,
                60..=89 => 5,
                90..=97 => 6,
                98..=104 => 7,
                105..=112 => 8,
                113..=119 => 9,
                120..=127 => 10,
                128..=134 => 11,
                135..=142 => 12,
                143..=149 => 13,
                150..=157 => 14,
                158..=172 => 15,
                _ => 16,
            }
        } else {
            match age {
                0..=59 => self.state.death_flag,
                60..=89 => 5,
                90..=96 => 6,
                97..=104 => 7,
                105..=111 => 8,
                112..=119 => 9,
                120..=126 => 10,
                127..=134 => 11,
                135..=141 => 12,
                142..=149 => 13,
                150..=156 => 14,
                157..=171 => 15,
                _ => 16,
            }
        };
        if age < 220 {
            self.state.death_flag = flag;
        }
        let zero_age = if self.state.death_late_slot { 61 } else { 60 };
        if age == zero_age {
            for g in &mut self.state.ghosts {
                g.x = 0;
                g.y = 0;
                g.tile = [0, 0];
                g.status = GhostStatus::Alive;
                g.frightened = false;
                g.pending_eyes = false;
            }
        }
        if age == 220 {
            self.state.death_flag = 16;
            self.state.lives = self.state.lives.saturating_sub(1);
            self.state.level_substate = 4;
            self.clear_fruit();
            self.zero_actor_positions();
            if self.state.lives == 0 {
                self.state.done = true;
            }
        } else if age == 221 {
            self.state.level_substate = 6;
            self.state.release.died_in_level = true;
        } else if age == 222 {
            self.state.level_substate = 9;
        } else if age == 223 {
            self.state.level_substate = 10;
        } else if age == 225 {
            self.state.death_flag = 0;
            self.state.mode_timer = 0;
            self.state.release.home_timer = 0;
            self.state.release.global_dot_counter = 0;
            self.state.elroy1 = false;
            self.state.elroy2 = false;
            self.state.elroy_suspended = true;
        } else if age == 228 {
            self.reset_positions_after_death();
        } else if age == 225 + self.state.death_resume_threshold as u32 {
            self.state.level_substate = 3;
            self.state.death_age = 0;
            self.state.death_flag = 0;
            self.state.pacman.desired = action.direction();
            self.finish_sprites_live(prev);
            return StepResult {
                events,
                done: self.state.done,
            };
        }
        self.state.pacman.desired = action.direction();
        self.finish_sprites_death(prev);
        StepResult {
            events,
            done: self.state.done,
        }
    }

    /// Advance one frame.
    pub fn step_frame_impl(&mut self, action: Action) -> StepResult {
        if self.state.done && self.state.lives == 0 && self.state.game_state != 3 {
            return StepResult::empty(true);
        }
        let prev = SpritePrev::capture(&self.state);
        let mut events = Vec::new();
        self.state.frame += 1;
        if self.state.done
            && self.state.lives > 0
            && (self.state.dots_remaining == 0 || self.state.level_substate >= 12)
        {
            return self.step_level_clear(action, events, &prev);
        }
        if self.state.death_flag != 0 || self.state.level_substate != 3 || self.state.death_age > 0
        {
            return self.step_death(action, events, &prev);
        }
        if self.state.level_start_pending {
            self.initialize_level_start(false);
            self.state.pacman.desired = action.direction();
            return StepResult {
                events,
                done: self.state.done,
            };
        }
        self.zero_fright_event = false;
        self.dot_released_clyde_early = false;
        self.pending_dot_release = [false; 4];
        self.zero_fright_new_reverse = [false; 4];
        if self.state.elroy_resume_pending {
            self.state.elroy_resume_pending = false;
            self.state.elroy_suspended = false;
        }
        self.sync_elroy();
        if self.state.fruit_active {
            if self.state.fruit_timer <= 1 {
                self.clear_fruit();
            } else {
                self.state.fruit_timer -= 1;
            }
        }

        // Frame-start buffered direction handling. Ghost-eat freeze holds Pac-Man's
        // facing and mouth phase until the first unfrozen frame.
        if self.state.freeze_ticks == 0 && self.state.pacman.pause_frames == 0 {
            if let Some(desired) = self.state.pacman.desired {
                let current = self.state.pacman.dir;
                if current.is_none() {
                    if self.can_pacman_move(self.state.pacman.x, self.state.pacman.y, desired) {
                        self.state.pacman.dir = Some(desired);
                    }
                } else if current == Some(opposite(desired)) {
                    if self.can_pacman_move(self.state.pacman.x, self.state.pacman.y, desired) {
                        // Reversing while cornering keeps the old axis adjustment.
                        self.state.pacman.dir = Some(desired);
                    }
                } else if current != Some(desired) {
                    self.pacman_try_turn_inner(desired);
                }
            }
        }

        let frozen_pre = self.state.freeze_ticks.min(2) as usize;
        let mut start_collision = false;
        if frozen_pre == 0 {
            let px = self.state.pacman.x;
            let py = self.state.pacman.y;
            if let Some(collision) = self.find_collision(px, py) {
                match collision {
                    Collision::GhostEat(index) => {
                        self.eat_ghost(index, 0, &mut events);
                        start_collision = true;
                    }
                    Collision::PacmanDeath(index) => {
                        events.push(Event::PacmanDied);
                        self.start_death(index, false);
                        self.state.pacman.desired = action.direction();
                        self.finish_sprites_collision(&prev);
                        return StepResult {
                            events,
                            done: self.state.done,
                        };
                    }
                }
            }
        }

        let mut p_snaps: [Option<PacSnapshot>; 2] = [None, None];
        let mut p_moved_frame = false;
        let mut food_eaten_frame = false;
        let start_pause = self.state.pacman.pause_frames;
        let mut et_dec = [false, false];
        let mut ghost_et = [self.state.energizer_timer; 2];
        let mut home_timer_released_clyde = false;
        let mut elroy_snap = [
            (self.state.elroy1, self.state.elroy2),
            (self.state.elroy1, self.state.elroy2),
        ];
        let mut events_slots: Vec<(usize, u16)> = Vec::new();
        let mut p_processed = [false, false];

        if !start_collision {
            for slot in 0..2usize {
                if slot < frozen_pre {
                    continue;
                }
                self.cur_slot = slot;
                p_processed[slot] = true;
                p_snaps[slot] = Some(self.snapshot_p(events.len()));
                if self.state.pacman.pause_frames > 0 {
                    self.state.pacman.pause_frames -= 1;
                } else {
                    let fright = self.state.energizer_timer > 0;
                    let word = if fright {
                        self.state.pacman.fright_pattern
                    } else {
                        self.state.pacman.normal_pattern
                    };
                    let bit = (word >> 15) & 1;
                    let rotated = word.rotate_left(1);
                    if fright {
                        self.state.pacman.fright_pattern = rotated;
                    } else {
                        self.state.pacman.normal_pattern = rotated;
                    }
                    if bit == 1 {
                        if let Some(desired) = self.state.pacman.desired {
                            if let Some(current) = self.state.pacman.dir {
                                if desired != current && self.state.pacman.corner_from.is_none() {
                                    if desired == opposite(current) {
                                        if self.can_pacman_move(
                                            self.state.pacman.x,
                                            self.state.pacman.y,
                                            desired,
                                        ) {
                                            self.state.pacman.dir = Some(desired);
                                        }
                                    } else {
                                        self.pacman_try_turn_inner(desired);
                                    }
                                }
                            }
                        }
                        let (moved, en, ate) = self.pacman_move_pixel(&mut events);
                        if moved {
                            p_moved_frame = true;
                        }
                        if en || ate {
                            food_eaten_frame = true;
                        }
                        if moved && (en || ate) {
                            self.state.pacman.pause_frames = if en { 7 } else { 2 };
                            if en {
                                let ff = self.params.fright_frames;
                                events_slots.push((slot, ff));
                                if ff == 0 {
                                    self.zero_fright_event = true;
                                    self.zero_fright_event_slot = slot;
                                }
                            }
                        }
                    }
                }
                self.eat_fruit_if_overlap();
                ghost_et[slot] = self.state.energizer_timer;
                elroy_snap[slot] = (self.state.elroy1, self.state.elroy2);
                if self.state.energizer_timer > 0 {
                    self.state.energizer_timer -= 1;
                    et_dec[slot] = true;
                }
            }
        }
        self.ghost_et_arr = ghost_et;

        let home_limit = self.params.home_timer_frames;
        if home_limit > 0 && !food_eaten_frame && (p_moved_frame || start_pause == 0) {
            self.state.release.home_timer = self.state.release.home_timer.saturating_add(1);
            if self.state.release.home_timer >= home_limit {
                self.state.release.home_timer = 0;
                let waiting = (1..4).find(|&i| {
                    let g = &self.state.ghosts[i];
                    g.in_house && g.status == GhostStatus::Alive && !g.released
                });
                if let Some(index) = waiting {
                    self.begin_leaving_house(index);
                    if index == 3 {
                        home_timer_released_clyde = true;
                    }
                }
            }
        }
        let home_timer_post = self.state.release.home_timer;

        let house_snapshot = if !start_collision && frozen_pre <= 1 {
            let snap = self.state.ghosts.clone();
            let elroy = (
                self.state.elroy_suspended,
                self.state.elroy1,
                self.state.elroy2,
            );
            self.house_move(home_timer_released_clyde || self.dot_released_clyde_early);
            if !home_timer_released_clyde || self.dot_released_clyde_early {
                self.sync_elroy();
            }
            elroy_snap[1] = (self.state.elroy1, self.state.elroy2);
            Some((snap, elroy))
        } else {
            None
        };

        self.cur_phase = self.state.phase;
        if self.state.energizer_timer == 0 {
            let (phase, _) = self
                .params
                .phase_at(self.state.mode_timer.saturating_add(1));
            self.cur_phase = phase;
        }
        let mut applied_events = [false; 2];
        let mut frozen_slots = [false, false];
        for slot in 0..2usize {
            self.cur_slot = slot;
            for (idx, &(ev_slot, ff)) in events_slots.iter().enumerate() {
                if ev_slot <= slot && !applied_events[idx] {
                    applied_events[idx] = true;
                    for index in 0..4 {
                        if self.state.ghosts[index].status == GhostStatus::Alive && ff > 0 {
                            self.state.ghosts[index].frightened = true;
                        }
                        if ff == 0 && !self.state.ghost_reverse[index] {
                            self.zero_fright_new_reverse[index] = true;
                            if slot == 1
                                && self.cur_phase == ModePhase::Chase
                                && (self.state.ghosts[index].x & 7) == 4
                                && (self.state.ghosts[index].y & 7) == 4
                            {
                                self.zero_fright_pending_rng[index] = true;
                            }
                        }
                        self.state.ghost_reverse[index] = true;
                    }
                }
            }
            if self.state.freeze_ticks > 0 {
                for index in 0..4 {
                    if self.state.ghosts[index].pending_eyes {
                        continue;
                    }
                    if self.state.ghosts[index].status != GhostStatus::Alive {
                        self.eyes_tick(index);
                    }
                }
                self.state.freeze_ticks = self.state.freeze_ticks.saturating_sub(1);
                frozen_slots[slot] = true;
                continue;
            }
            if start_collision {
                frozen_slots[slot] = true;
                continue;
            }
            for index in 0..4 {
                if self.state.ghosts[index].pending_eyes {
                    self.state.ghosts[index].pending_eyes = false;
                    self.state.ghosts[index].status = GhostStatus::Eyes;
                }
            }
            if slot == 1 {
                let (cpx, cpy) = if p_processed[1] {
                    p_snaps[1]
                        .as_ref()
                        .map(|s| (s.pacman.x, s.pacman.y))
                        .unwrap_or((self.state.pacman.x, self.state.pacman.y))
                } else {
                    (self.state.pacman.x, self.state.pacman.y)
                };
                if let Some(collision) = self.find_collision(cpx, cpy) {
                    if p_processed[1] {
                        if let Some(snap) = p_snaps[1].clone() {
                            self.restore_p(&snap, &mut events);
                        }
                        p_processed[1] = false;
                        et_dec[1] = false;
                    }
                    match collision {
                        Collision::GhostEat(index) => {
                            self.eat_ghost(index, slot, &mut events);
                            if let Some((snap, elroy)) = &house_snapshot {
                                for i in 0..4 {
                                    if snap[i].in_house {
                                        self.state.ghosts[i] = snap[i].clone();
                                    }
                                }
                                self.state.elroy_suspended = elroy.0;
                                self.state.elroy1 = elroy.1;
                                self.state.elroy2 = elroy.2;
                            }
                            self.state.release.home_timer = home_timer_post;
                            self.state.freeze_ticks = self.state.freeze_ticks.saturating_sub(1);
                            for other in 0..4 {
                                if other != index
                                    && self.state.ghosts[other].status == GhostStatus::Eyes
                                {
                                    self.ghost_move_one_pixel(other);
                                }
                            }
                            frozen_slots[slot] = true;
                            continue;
                        }
                        Collision::PacmanDeath(index) => {
                            if let Some((snap, elroy)) = &house_snapshot {
                                for i in 0..4 {
                                    if snap[i].in_house {
                                        self.state.ghosts[i] = snap[i].clone();
                                    }
                                }
                                self.state.elroy_suspended = elroy.0;
                                self.state.elroy1 = elroy.1;
                                self.state.elroy2 = elroy.2;
                            }
                            events.push(Event::PacmanDied);
                            self.start_death(index, true);
                            self.state.pacman.desired = action.direction();
                            self.finish_sprites_collision(&prev);
                            return StepResult {
                                events,
                                done: self.state.done,
                            };
                        }
                    }
                }
            }
            self.cur_ghost_et = ghost_et[slot];
            self.cur_elroy1 = elroy_snap[slot].0;
            self.cur_elroy2 = elroy_snap[slot].1;
            self.force_fright_slot = self.zero_fright_event && slot == self.zero_fright_event_slot;
            for index in 0..4 {
                self.ghost_tick(index, slot);
            }
        }

        for index in 0..4 {
            if self.pending_dot_release[index] {
                self.begin_leaving_house(index);
                self.pending_dot_release[index] = false;
            }
        }
        if home_timer_released_clyde || self.dot_released_clyde_early {
            self.state.elroy_suspended = false;
        }
        self.dot_released_clyde_early = false;
        for slot in 0..2usize {
            if frozen_slots[slot] && p_processed[slot] && et_dec[slot] {
                self.state.energizer_timer = self.state.energizer_timer.saturating_add(1);
            }
        }
        if self.state.energizer_timer == 0 {
            for ghost in &mut self.state.ghosts {
                if ghost.status == GhostStatus::Alive {
                    ghost.frightened = false;
                }
            }
            self.state.ghosts_eaten = 0;
        }
        if self.state.energizer_timer == 0 {
            let total: u32 = self.params.mode_phases.iter().sum();
            if self.state.mode_timer < total {
                self.state.mode_timer = self.state.mode_timer.saturating_add(1);
            }
            let (phase, _) = self.params.phase_at(self.state.mode_timer);
            if phase != self.state.phase {
                self.state.phase = phase;
                for index in 0..4 {
                    self.state.ghost_reverse[index] = true;
                }
            }
        }
        for ghost in &mut self.state.ghosts {
            ghost.just_exited = false;
        }
        self.state.pacman.desired = action.direction();
        self.finish_house_phase();
        self.finish_sprites_live(&prev);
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
            let result = self.step_frame_impl(action);
            events.extend(result.events);
            done = result.done;
            if done && self.state.lives == 0 && self.state.game_state != 3 {
                break;
            }
        }
        StepResult { events, done }
    }

    pub fn step_frame(&mut self, action: Action) -> StepResult {
        self.step_frame_impl(action)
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

// Keep the old public helper name used by some callers/tests.
impl LevelParams {
    fn pacman_speed_units(&self) -> u8 {
        self.pacman_speed / 5
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{GhostHouse, Tunnel};

    fn floor_board(width: u16, height: u16) -> Board {
        Board {
            width,
            height,
            tiles: vec![Tile::Floor; width as usize * height as usize],
            tile_x_offset: 0,
            tile_y_offset: 0,
            pacman_start: [44, 44],
            ghost_starts: [[4, 4], [12, 4], [20, 4], [28, 4]],
            ghost_house: GhostHouse {
                door: [0, 4],
                exit: [0, 0],
                min: [0, 4],
                max: [1, 4],
            },
            tunnel: None,
            no_up_tiles: Vec::new(),
            scatter_targets: [[0, 0], [6, 0], [0, 4], [6, 4]],
            random_directions: None,
            kill_screen_tiles: None,
        }
    }

    #[test]
    fn pattern_words_are_balanced_bresenham_rotations() {
        assert_eq!(pattern_word(16, 16), 0xaaaa_aaaa);
        assert_eq!(pattern_word(20, 4), 0x6b6b_6b6b);
        assert_eq!(pattern_word(10, 10), 0x2492_2492);
        for units in [8u8, 10, 11, 12, 15, 16, 17, 18, 19, 20, 21] {
            let word = pattern_word(units, 7);
            assert_eq!(word.count_ones() as u8, units);
        }
    }

    #[test]
    fn cornering_reversal_keeps_the_old_axis_adjustment() {
        let mut sim = Sim::new(floor_board(8, 8), 1).unwrap();
        sim.state.pacman.x = 11;
        sim.state.pacman.y = 11;
        sim.state.pacman.dir = Some(Direction::Right);
        sim.state.pacman.desired = Some(Direction::Left);
        sim.state.pacman.corner_from = Some(Direction::Up);
        sim.state.pacman.normal_pattern = 0xffff_ffff;
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
            g.status = GhostStatus::Alive;
        }
        sim.step_frame(Action::Noop);
        // One diagonal pixel (Left + old-axis Down) then one Left pixel.
        assert_eq!((sim.state.pacman.x, sim.state.pacman.y), (13, 12));
        assert_eq!(sim.state.pacman.corner_from, None);
    }

    #[test]
    fn reversal_into_a_wall_is_ignored() {
        let mut board = floor_board(8, 8);
        board.tiles[6 * 8 + 5] = Tile::Wall;
        let mut sim = Sim::new(board, 21).unwrap();
        sim.state.pacman.x = 44;
        sim.state.pacman.y = 43;
        sim.state.pacman.dir = Some(Direction::Up);
        sim.state.pacman.desired = Some(Direction::Down);
        sim.state.pacman.normal_pattern = 0xffff_ffff;
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.pacman.dir, Some(Direction::Up));
        assert_eq!((sim.state.pacman.x, sim.state.pacman.y), (44, 41));
    }

    #[test]
    fn tunnel_pattern_runs_while_normal_pattern_is_frozen() {
        let mut board = floor_board(8, 6);
        board.tunnel = Some(Tunnel {
            row: 2,
            left_col: 1,
            right_col: 5,
            offscreen_pixels: 0,
        });
        board.pacman_start = [4, 44];
        board.ghost_starts = [[13, 20], [4, 44], [28, 44], [36, 44]];
        let mut sim = Sim::new(board, 21).unwrap();
        sim.state.ghosts[0].status = GhostStatus::Alive;
        sim.state.ghosts[0].in_house = false;
        sim.state.ghosts[0].dir = Direction::Left;
        sim.state.ghosts[0].normal_pattern = 0x1234_5678;
        sim.state.ghosts[0].tunnel_pattern = 0x0000_8000;
        sim.state.ghosts[0].frightened = false;
        for g in &mut sim.state.ghosts[1..] {
            g.in_house = true;
            g.released = false;
        }
        sim.step_frame(Action::Noop);
        let g = &sim.state.ghosts[0];
        assert_eq!(g.normal_pattern, 0x1234_5678);
        assert_eq!(g.tunnel_pattern, 0x0002_0000);
        assert_eq!((g.x, g.y), (14, 20));
    }

    #[test]
    fn eaten_ghost_freezes_on_six_frame_cadence_and_moves_eyes() {
        let mut board = floor_board(8, 8);
        board.pacman_start = [44, 44];
        board.ghost_starts = [[44, 44], [4, 44], [20, 44], [28, 44]];
        let mut sim = Sim::new(board, 21).unwrap();
        sim.state.ghosts[0].status = GhostStatus::Alive;
        sim.state.ghosts[0].in_house = false;
        sim.state.ghosts[0].frightened = true;
        sim.state.ghosts[1].status = GhostStatus::Eyes;
        sim.state.ghosts[1].in_house = false;
        sim.state.ghosts[1].x = 21;
        sim.state.ghosts[1].y = 44;
        sim.state.ghosts[1].dir = Direction::Left;
        sim.state.ghosts[1].normal_pattern = 0xffff_ffff;
        sim.state.energizer_timer = 20;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.score, 200);
        assert!(sim.state.ghosts[0].pending_eyes);
        // Frame 1: gclear = 1 + ((5 - 1) % 6) + 54 = 59; freeze = 2*58 + 1 = 117,
        // then the two frozen slots of this frame consume two ticks.
        assert_eq!(sim.state.freeze_ticks, 115);
        // Existing eyes still move one pixel per frozen tick (two this frame).
        assert_eq!(sim.state.ghosts[1].x, 23);
    }

    #[test]
    fn frightened_turn_uses_runtime_candidate_table_and_wraps() {
        let mut board = floor_board(8, 8);
        board.pacman_start = [4, 4];
        board.ghost_starts = [[44, 44], [4, 4], [20, 4], [28, 4]];
        board.random_directions = Some(vec![1]); // candidate code 1 = Down
        let mut sim = Sim::new(board, 21).unwrap();
        sim.state.ghosts[0].status = GhostStatus::Alive;
        sim.state.ghosts[0].in_house = false;
        sim.state.ghosts[0].frightened = true;
        sim.state.ghosts[0].dir = Direction::Right;
        sim.state.ghosts[0].fright_candidate = Some(1);
        sim.state.ghosts[0].fright_pattern = 0xffff_ffff;
        for g in &mut sim.state.ghosts[1..] {
            g.in_house = true;
            g.released = false;
        }
        sim.state.energizer_timer = 20;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.ghosts[0].dir, Direction::Down);
        assert_eq!((sim.state.ghosts[0].x, sim.state.ghosts[0].y), (44, 46));
        assert_eq!(sim.state.rng, 1);
        assert_eq!(sim.state.ghosts[0].fright_candidate, Some(1));

        // Candidate Left is the forbidden reverse, so the cyclic fallback picks Up.
        let mut board2 = floor_board(8, 8);
        board2.pacman_start = [4, 4];
        board2.ghost_starts = [[44, 44], [4, 4], [20, 4], [28, 4]];
        board2.random_directions = Some(vec![2]); // code 2 = Left (reverse)
        let mut sim2 = Sim::new(board2, 21).unwrap();
        sim2.state.ghosts[0].status = GhostStatus::Alive;
        sim2.state.ghosts[0].in_house = false;
        sim2.state.ghosts[0].frightened = true;
        sim2.state.ghosts[0].dir = Direction::Right;
        sim2.state.ghosts[0].fright_candidate = Some(2);
        sim2.state.ghosts[0].fright_pattern = 0xffff_ffff;
        for g in &mut sim2.state.ghosts[1..] {
            g.in_house = true;
            g.released = false;
        }
        sim2.state.energizer_timer = 20;
        sim2.step_frame(Action::Noop);
        assert_eq!(sim2.state.ghosts[0].dir, Direction::Up);
    }

    #[test]
    fn frightened_fallback_candidate_is_deterministic() {
        let sim = Sim::new(floor_board(8, 8), 21).unwrap();
        assert_eq!(sim.random_candidate(0), 2);
        assert_eq!(sim.random_candidate(1), 3);
    }

    #[test]
    fn waiting_ghosts_bob_and_released_ghost_exits_without_ticks() {
        let mut board = floor_board(8, 8);
        board.pacman_start = [4, 4];
        board.ghost_house = GhostHouse {
            door: [3, 2],
            exit: [3, 1],
            min: [3, 3],
            max: [4, 3],
        };
        board.ghost_starts = [[28, 12], [28, 28], [36, 28], [44, 28]];
        let mut sim = Sim::new(board, 21).unwrap();
        let center_y = sim.house_center_y() as u16;
        sim.state.ghosts[1].in_house = true;
        sim.state.ghosts[1].released = false;
        sim.state.ghosts[1].house_phase = 0;
        sim.state.ghosts[1].x = 28;
        sim.state.ghosts[1].y = center_y;
        sim.state.ghosts[1].dir = Direction::Up;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.ghosts[1].house_phase, 8);
        assert_eq!(sim.state.ghosts[1].y, center_y);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.ghosts[1].house_phase, 0);
        assert_eq!(sim.state.ghosts[1].y, center_y - 1);

        // Released at one pixel below the exit: exits this frame and skips maze ticks.
        let exit_x = sim.ghost_exit_x() as u16;
        let exit_y = sim.ghost_exit_y() as u16;
        let g = &mut sim.state.ghosts[2];
        g.in_house = true;
        g.released = true;
        g.status = GhostStatus::Alive;
        g.house_phase = 8;
        g.x = exit_x;
        g.y = exit_y + 1;
        g.dir = Direction::Up;
        g.normal_pattern = 0x1234_5678;
        sim.step_frame(Action::Noop);
        let g = &sim.state.ghosts[2];
        assert!(!g.in_house);
        assert_eq!((g.x, g.y), (exit_x, exit_y));
        assert_eq!(g.normal_pattern, 0x1234_5678);
    }

    #[test]
    fn mode_timer_waits_for_fright_and_reverses_all_ghosts_on_phase_change() {
        let mut board = floor_board(8, 8);
        board.pacman_start = [4, 4];
        let mut sim = Sim::new(board, 1).unwrap();
        sim.state.mode_timer = 419; // next frame enters chase at 420
        sim.state.phase = ModePhase::Scatter;
        sim.state.energizer_timer = 4;
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.mode_timer, 419);
        assert_eq!(sim.state.phase, ModePhase::Scatter);
        // Two virtual ticks decrement et from 4 to 2; next frame it reaches 0 and
        // the mode timer advances, reversing every ghost including house ghosts.
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.energizer_timer, 0);
        assert_eq!(sim.state.mode_timer, 420);
        assert_eq!(sim.state.phase, ModePhase::Chase);
        assert_eq!(sim.state.ghost_reverse, [true; 4]);
    }

    #[test]
    fn death_timeline_freezes_actors_and_drops_a_life_at_age_220() {
        let mut board = floor_board(8, 8);
        board.pacman_start = [12, 44];
        board.ghost_starts = [[44, 44], [12, 4], [20, 4], [28, 4]];
        board.ghost_house = GhostHouse {
            door: [0, 4],
            exit: [0, 0],
            min: [0, 4],
            max: [1, 4],
        };
        let mut sim = Sim::new(board, 21).unwrap();
        sim.state.pacman.x = 44;
        sim.state.pacman.y = 44;
        sim.state.pacman.dir = Some(Direction::Left);
        sim.state.pacman.normal_pattern = 0;
        sim.state.pacman.desired = None;
        sim.state.ghosts[0].x = 44;
        sim.state.ghosts[0].y = 44;
        sim.state.ghosts[0].in_house = false;
        sim.state.ghosts[0].status = GhostStatus::Alive;
        sim.state.ghosts[0].frightened = false;
        sim.state.ghosts[0].normal_pattern = 0;
        for g in &mut sim.state.ghosts[1..] {
            g.in_house = true;
            g.released = false;
            g.status = GhostStatus::Alive;
        }
        sim.state.mode_timer = 1;

        let r = sim.step_frame(Action::Noop);
        assert!(r.events.iter().any(|e| matches!(e, Event::PacmanDied)));
        assert_eq!(sim.state().death_flag, 1);
        assert_eq!(sim.state().lives, 3);
        assert_eq!(sim.state().level_substate, 3);
        assert_eq!((sim.state().pacman.x, sim.state().pacman.y), (44, 44));
        assert_eq!((sim.state().ghosts[0].x, sim.state().ghosts[0].y), (44, 44));
        // mode_timer 1 -> 2 on the collision frame, so mode%6 = 2 -> threshold 115.
        assert_eq!(sim.state().mode_timer, 2);
        assert_eq!(sim.state().death_resume_threshold, 115);

        for _ in 0..60 {
            sim.step_frame(Action::Noop);
        }
        assert_eq!(sim.state().death_age, 60);
        assert_eq!(sim.state().death_flag, 5);
        assert_eq!((sim.state().ghosts[0].x, sim.state().ghosts[0].y), (0, 0));
        assert_eq!((sim.state().pacman.x, sim.state().pacman.y), (44, 44));

        for _ in 0..160 {
            sim.step_frame(Action::Noop);
        }
        assert_eq!(sim.state().death_age, 220);
        assert_eq!(sim.state().death_flag, 16);
        assert_eq!(sim.state().lives, 2);
        assert_eq!(sim.state().level_substate, 4);
        assert_eq!((sim.state().pacman.x, sim.state().pacman.y), (0, 0));
        assert_eq!((sim.state().ghosts[0].x, sim.state().ghosts[0].y), (0, 0));

        sim.step_frame(Action::Noop);
        assert_eq!(sim.state().death_age, 221);
        assert_eq!(sim.state().level_substate, 6);
        assert!(sim.state().release.died_in_level);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state().level_substate, 9);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state().level_substate, 10);
        for _ in 0..2 {
            sim.step_frame(Action::Noop);
        }
        assert_eq!(sim.state().death_age, 225);
        assert_eq!(sim.state().death_flag, 0);
        assert_eq!(sim.state().mode_timer, 0);
        assert_eq!(sim.state().release.home_timer, 0);
        for _ in 0..3 {
            sim.step_frame(Action::Noop);
        }
        assert_eq!(sim.state().death_age, 228);
        assert_eq!((sim.state().pacman.x, sim.state().pacman.y), (12, 44));
        assert_eq!((sim.state().ghosts[0].x, sim.state().ghosts[0].y), (0, 4));

        for _ in 0..(340 - 228) {
            sim.step_frame(Action::Noop);
        }
        assert_eq!(sim.state().death_age, 0);
        assert_eq!(sim.state().level_substate, 3);
        assert_eq!(sim.state().death_flag, 0);
    }

    #[test]
    fn death_resume_threshold_follows_frame_counter_mod_six() {
        let expected = [117u16, 116, 115, 114, 113, 118];
        for (residue, threshold) in expected.into_iter().enumerate() {
            let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
            sim.state.frame = if residue == 0 { 5 } else { residue as u64 - 1 };
            sim.state.mode_timer = 5;
            sim.start_death(0, false);
            assert_eq!((sim.state().frame + 1) % 6, residue as u64);
            assert_eq!(sim.state().death_resume_threshold, threshold);
        }
    }

    #[test]
    fn death_resume_threshold_uses_frame_counter_not_mode_timer() {
        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        // mode_timer residue 5 would give 118, but frame residue 4 gives 113.
        sim.state.mode_timer = 5;
        sim.state.frame = 3;
        sim.start_death(0, false);
        assert_eq!(sim.state().death_resume_threshold, 113);
    }

    #[test]
    fn last_life_death_marks_game_done_at_age_220() {
        let mut board = floor_board(8, 8);
        board.pacman_start = [44, 44];
        board.ghost_starts = [[44, 44], [4, 4], [20, 4], [28, 4]];
        let mut sim = Sim::new(board, 21).unwrap();
        sim.state.lives = 1;
        sim.state.pacman.normal_pattern = 0;
        sim.state.ghosts[0].x = 44;
        sim.state.ghosts[0].y = 44;
        sim.state.ghosts[0].in_house = false;
        sim.state.ghosts[0].status = GhostStatus::Alive;
        sim.state.ghosts[0].frightened = false;
        for g in &mut sim.state.ghosts[1..] {
            g.in_house = true;
            g.released = false;
        }
        let r = sim.step_frame(Action::Noop);
        assert!(r.events.iter().any(|e| matches!(e, Event::PacmanDied)));
        for _ in 0..220 {
            sim.step_frame(Action::Noop);
        }
        assert_eq!(sim.state().lives, 0);
        assert_eq!(sim.state().level_substate, 4);
        assert!(sim.state().done);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state().death_age, 221);
        assert_eq!(sim.state().level_substate, 6);
        assert!(sim.state().release.died_in_level);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state().death_age, 222);
        assert_eq!(sim.state().level_substate, 7);
    }
    #[test]
    fn tunnel_speed_pattern_precedes_zero_fright_slot() {
        let mut board = floor_board(8, 6);
        board.tunnel = Some(Tunnel {
            row: 2,
            left_col: 1,
            right_col: 5,
            offscreen_pixels: 0,
        });
        let mut sim = Sim::new(board, 21).unwrap();
        sim.cur_ghost_et = 0;
        sim.force_fright_slot = true;
        sim.state.ghosts[0].frightened = true;
        sim.state.ghosts[0].x = 13;
        sim.state.ghosts[0].y = 20;
        assert_eq!(sim.active_pattern(0), PatternKind::Tunnel);
        sim.state.ghosts[0].x = 52;
        sim.state.ghosts[0].y = 20;
        assert_eq!(sim.active_pattern(0), PatternKind::Fright);
    }

    #[test]
    fn post_death_dot_counter_resets_at_clyde_threshold() {
        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        sim.state.release.died_in_level = true;
        sim.state.release.global_dot_counter = 0;
        for g in &mut sim.state.ghosts {
            g.in_house = false;
            g.released = true;
            g.status = GhostStatus::Alive;
        }
        let clyde = &mut sim.state.ghosts[3];
        clyde.in_house = true;
        clyde.released = false;
        clyde.status = GhostStatus::Alive;
        sim.cur_slot = 0;
        for _ in 0..31 {
            sim.release_dot_event();
        }
        assert!(sim.state.release.died_in_level);
        assert_eq!(sim.state.release.global_dot_counter, 31);
        assert!(!sim.state.ghosts[3].released);
        sim.release_dot_event();
        assert!(!sim.state.release.died_in_level);
        assert_eq!(sim.state.release.global_dot_counter, 0);
        assert!(sim.state.ghosts[3].released);

        let mut already_out = Sim::new(floor_board(8, 8), 21).unwrap();
        already_out.state.release.died_in_level = true;
        already_out.state.release.global_dot_counter = 0;
        for g in &mut already_out.state.ghosts {
            g.in_house = false;
            g.released = true;
            g.status = GhostStatus::Alive;
        }
        for _ in 0..32 {
            already_out.release_dot_event();
        }
        assert!(already_out.state.release.died_in_level);
        assert_eq!(already_out.state.release.global_dot_counter, 32);
    }

    #[test]
    fn death_home_timer_waits_for_pause_and_late_slot_shifts_animation() {
        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        sim.state.release.home_timer = 5;
        sim.state.pacman.pause_frames = 1;
        sim.death_increment_timers();
        assert_eq!(sim.state.release.home_timer, 5);
        sim.state.pacman.pause_frames = 0;
        sim.death_increment_timers();
        assert_eq!(sim.state.release.home_timer, 6);

        assert_eq!(death_sprite_for_age(61, false), Some(208));
        assert_eq!(death_sprite_for_age(61, true), None);
        assert_eq!(death_sprite_for_age(62, true), Some(208));
        assert_eq!(death_sprite_for_age(91, false), Some(212));
        assert_eq!(death_sprite_for_age(91, true), Some(208));
        assert_eq!(death_sprite_for_age(92, true), Some(212));

        let mut late = Sim::new(floor_board(8, 8), 21).unwrap();
        late.state.death_flag = 1;
        late.state.death_late_slot = true;
        late.state.death_age = 97;
        late.state.mode_timer = 1;
        late.step_frame(Action::Noop);
        assert_eq!(late.state.death_age, 98);
        assert_eq!(late.state.death_flag, 7);
        let mut early = Sim::new(floor_board(8, 8), 21).unwrap();
        early.state.death_flag = 1;
        early.state.death_age = 96;
        early.state.mode_timer = 1;
        early.step_frame(Action::Noop);
        assert_eq!(early.state.death_age, 97);
        assert_eq!(early.state.death_flag, 7);

        let mut zero_late = Sim::new(floor_board(8, 8), 21).unwrap();
        zero_late.state.death_flag = 1;
        zero_late.state.death_late_slot = true;
        zero_late.state.death_age = 59;
        zero_late.state.mode_timer = 1;
        zero_late.state.ghosts[0].x = 44;
        zero_late.state.ghosts[0].y = 44;
        zero_late.step_frame(Action::Noop);
        assert_eq!(zero_late.state.death_age, 60);
        assert_eq!(
            (zero_late.state.ghosts[0].x, zero_late.state.ghosts[0].y),
            (44, 44)
        );
        zero_late.step_frame(Action::Noop);
        assert_eq!(zero_late.state.death_age, 61);
        assert_eq!(
            (zero_late.state.ghosts[0].x, zero_late.state.ghosts[0].y),
            (0, 0)
        );
    }

    #[test]
    fn ghost_sprite_parity_clock_runs_in_substates_4_and_6_but_not_9_or_10() {
        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        sim.state.ghost_sprite_parity = false;
        sim.state.ghost_sprite_clock = 6;
        sim.state.level_substate = 4;
        sim.update_ghost_sprite_parity(1);
        assert_eq!(sim.state.ghost_sprite_clock, 7);
        assert!(!sim.state.ghost_sprite_parity);
        sim.state.level_substate = 6;
        sim.update_ghost_sprite_parity(1);
        assert_eq!(sim.state.ghost_sprite_clock, 0);
        assert!(sim.state.ghost_sprite_parity);
        sim.state.level_substate = 12;
        sim.state.ghost_sprite_clock = 7;
        sim.update_ghost_sprite_parity(1);
        assert_eq!(sim.state.ghost_sprite_clock, 0);
        assert!(!sim.state.ghost_sprite_parity);
        sim.state.level_substate = 9;
        sim.update_ghost_sprite_parity(1);
        assert_eq!(sim.state.ghost_sprite_clock, 0);
        assert!(!sim.state.ghost_sprite_parity);
        sim.state.level_substate = 10;
        sim.update_ghost_sprite_parity(1);
        assert_eq!(sim.state.ghost_sprite_clock, 0);
        assert!(!sim.state.ghost_sprite_parity);
    }

    #[test]
    fn tunnel_wrap_uses_actual_pixel_moves_for_sprite_phase_and_direction() {
        let mut board = floor_board(8, 6);
        board.tunnel = Some(Tunnel {
            row: 2,
            left_col: 1,
            right_col: 5,
            offscreen_pixels: 0,
        });
        board.pacman_start = [1, 20];
        let mut sim = Sim::new(board.clone(), 21).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        sim.state.pacman.x = 1;
        sim.state.pacman.y = 20;
        sim.state.pacman.dir = Some(Direction::Right);
        sim.state.pacman.desired = Some(Direction::Right);
        sim.state.pacman.corner_from = None;
        sim.state.pacman.pause_frames = 0;
        sim.state.pacman.normal_pattern = 0xffff_ffff;
        sim.state.pacman.sprite_phase = 0;
        sim.step_frame(Action::Right);
        assert_eq!(sim.state.pacman.x, 63);
        assert_eq!(sim.state.pacman.sprite_phase, 2);

        let mut ghost_board = board;
        ghost_board.pacman_start = [44, 44];
        ghost_board.ghost_starts = [[1, 20], [4, 44], [28, 44], [36, 44]];
        let mut sim = Sim::new(ghost_board, 21).unwrap();
        sim.state.pacman.normal_pattern = 0;
        sim.state.elroy_suspended = true;
        sim.state.elroy1 = false;
        sim.state.elroy2 = false;
        for g in &mut sim.state.ghosts[1..] {
            g.in_house = true;
            g.released = false;
        }
        let g = &mut sim.state.ghosts[0];
        g.x = 1;
        g.y = 20;
        g.dir = Direction::Right;
        g.in_house = false;
        g.status = GhostStatus::Alive;
        g.frightened = false;
        g.normal_pattern = 0xffff_ffff;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.ghosts[0].x, 63);
        assert_eq!(sim.state.ghosts[0].last_move_dir, Direction::Right);
    }

    #[test]
    fn level_clear_runs_through_substates_and_resets_for_next_level() {
        let mut board = floor_board(8, 6);
        board.pacman_start = [12, 20];
        board.tiles[2 * 8 + 2] = Tile::Dot;
        let mut sim = Sim::new(board, 1).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        for _ in 0..4 {
            sim.step_frame(Action::Left);
        }
        assert!(sim.state.done);
        assert_eq!(sim.state.level_substate, 3);
        let clear_frame_mod = sim.state.frame % 6;
        let expected_anchor = 117 + ((5 + 6 - ((clear_frame_mod as u32 + 117) % 6)) % 6);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.level_substate, 12);
        assert_eq!(sim.state.pacman.sprite, 194);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.level_substate, 13);
        while sim.state.level_substate != 15 {
            sim.step_frame(Action::Noop);
        }
        assert_eq!(sim.state.level_clear_age, expected_anchor);
        assert_eq!(sim.state.frame % 6, 5);
        assert_eq!(
            [
                sim.state.ghosts[0].x,
                sim.state.ghosts[1].x,
                sim.state.ghosts[2].x,
                sim.state.ghosts[3].x
            ],
            [0, 0, 0, 0]
        );
        while sim.state.mode_timer != 0 {
            sim.step_frame(Action::Noop);
        }
        assert_eq!(sim.state.level_substate, 31);
        assert_eq!((sim.state.pacman.x, sim.state.pacman.y), (0, 0));
        while sim.state.pacman.x == 0 {
            sim.step_frame(Action::Noop);
        }
        assert_eq!((sim.state.pacman.x, sim.state.pacman.y), (8, 148));
        assert_eq!(sim.state.pacman.sprite, 184);
        assert_eq!(sim.state.ghosts[0].y, 148);
        assert_eq!(sim.state.ghosts[0].sprite, 128);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.pacman.sprite, 176);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.pacman.sprite, 194);
        assert_eq!(sim.state.ghosts[0].sprite, 144);
        while sim.state.level_substate != 34 {
            sim.step_frame(Action::Noop);
        }
        assert_eq!(sim.state.frame % 6, 5);
        sim.state.release.died_in_level = true;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.level_substate, 35);
        assert_eq!(sim.state.level, 1);
        assert_eq!(sim.state.dots_eaten, 0);
        assert_eq!(sim.state.dots_remaining, 1);
        assert!(!sim.state.release.died_in_level);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.level_substate, 36);
    }

    #[test]
    fn level_clear_ghost_hide_aligns_to_six_frame_cadence() {
        for delay in 0..6u64 {
            let mut board = floor_board(8, 6);
            board.pacman_start = [12, 20];
            board.tiles[2 * 8 + 2] = Tile::Dot;
            let mut sim = Sim::new(board, 1).unwrap();
            for g in &mut sim.state.ghosts {
                g.in_house = true;
                g.released = false;
            }
            let pattern = sim.state.pacman.normal_pattern;
            sim.state.pacman.normal_pattern = 0;
            for _ in 0..delay {
                sim.step_frame(Action::Noop);
            }
            sim.state.pacman.normal_pattern = pattern;
            for _ in 0..4 {
                sim.step_frame(Action::Left);
            }
            assert!(sim.state.done);
            while sim.state.level_substate != 15 {
                sim.step_frame(Action::Noop);
            }
            assert_eq!(sim.state.frame % 6, 5);
            assert!((117..123).contains(&sim.state.level_clear_age));
            let clear_frame_mod = ((sim.state.frame - sim.state.level_clear_age as u64) % 6) as u32;
            assert_eq!(
                sim.state.level_clear_age,
                117 + ((5 + 6 - ((clear_frame_mod + 117) % 6)) % 6)
            );
        }
    }

    #[test]
    fn mode_phase_transition_uses_next_phase_for_ghost_targets() {
        let mut board = floor_board(8, 8);
        board.pacman_start = [4, 4];
        board.scatter_targets = [[0, 0], [6, 0], [0, 4], [6, 4]];
        let mut sim = Sim::new(board, 21).unwrap();
        sim.state.pacman.x = 4;
        sim.state.pacman.y = 4;
        sim.state.phase = ModePhase::Chase;
        sim.cur_phase = ModePhase::Scatter;
        assert_eq!(sim.ghost_target_at(3, 7, 7), (6, 4));
        sim.cur_phase = ModePhase::Chase;
        assert_eq!(sim.ghost_target_at(3, 7, 7), (0, 0));

        let mut board = floor_board(8, 8);
        board.pacman_start = [12, 44];
        let mut sim = Sim::new(board, 21).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        sim.state.mode_timer = 1499;
        sim.state.phase = ModePhase::Chase;
        sim.state.pacman.normal_pattern = 0;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.mode_timer, 1500);
        assert_eq!(sim.state.phase, ModePhase::Scatter);
        assert_eq!(sim.cur_phase, ModePhase::Scatter);
    }

    #[test]
    fn collision_sprite_uses_planned_direction_preview() {
        let mut board = floor_board(8, 8);
        board.pacman_start = [44, 44];
        board.ghost_starts = [[44, 44], [4, 44], [20, 44], [28, 44]];
        let mut sim = Sim::new(board, 21).unwrap();
        sim.state.frame = 1;
        sim.state.mode_timer = 1;
        sim.state.pacman.normal_pattern = 0;
        let g = &mut sim.state.ghosts[0];
        g.in_house = false;
        g.status = GhostStatus::Alive;
        g.frightened = false;
        g.dir = Direction::Down;
        g.sprite_dir = Direction::Down;
        g.sprite_prev_dir = Direction::Down;
        g.sprite_prev2_dir = Direction::Down;
        g.sprite_prev_in_house = false;
        g.sprite_prev2_planned = Some(Direction::Left);
        g.last_move_dir = Direction::Down;
        for g in &mut sim.state.ghosts[1..] {
            g.in_house = true;
            g.released = false;
        }
        let result = sim.step_frame(Action::Noop);
        assert!(result.events.iter().any(|e| matches!(e, Event::PacmanDied)));
        assert_eq!(sim.state.ghosts[0].sprite_dir, Direction::Left);
        assert_eq!(sim.state.ghosts[0].sprite, 144);
    }

    #[test]
    fn dot_release_clyde_slot_and_house_defer_control_elroy_clear() {
        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        sim.state.release.died_in_level = true;
        sim.state.release.global_dot_counter = 31;
        sim.state.elroy_suspended = true;
        let g = &mut sim.state.ghosts[3];
        g.in_house = true;
        g.status = GhostStatus::Alive;
        g.released = false;
        sim.cur_slot = 0;
        sim.release_dot_event();
        assert!(!sim.pending_dot_release[3]);
        assert!(sim.state.ghosts[3].released);
        assert!(sim.dot_released_clyde_early);
        assert!(!sim.state.release.died_in_level);
        assert_eq!(sim.state.release.global_dot_counter, 0);

        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        sim.state.release.died_in_level = true;
        sim.state.release.global_dot_counter = 31;
        sim.state.elroy_suspended = true;
        let g = &mut sim.state.ghosts[3];
        g.in_house = true;
        g.status = GhostStatus::Alive;
        g.released = false;
        sim.cur_slot = 1;
        sim.release_dot_event();
        assert!(sim.pending_dot_release[3]);
        assert!(!sim.state.ghosts[3].released);
        assert!(!sim.dot_released_clyde_early);
        assert!(!sim.state.release.died_in_level);
        assert_eq!(sim.state.release.global_dot_counter, 0);

        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = false;
            g.released = true;
        }
        sim.state.elroy_suspended = true;
        let g = &mut sim.state.ghosts[3];
        g.in_house = true;
        g.status = GhostStatus::Alive;
        g.released = true;
        g.house_phase = 0;
        g.x = 4;
        g.y = 4;
        sim.house_move(false);
        assert!(!sim.state.elroy_suspended);

        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = false;
            g.released = true;
        }
        sim.state.elroy_suspended = true;
        let g = &mut sim.state.ghosts[3];
        g.in_house = true;
        g.status = GhostStatus::Alive;
        g.released = true;
        g.house_phase = 8;
        g.x = 4;
        g.y = 4;
        sim.house_move(true);
        assert!(sim.state.elroy_suspended);
        sim.state.ghosts[3].house_phase = 8;
        sim.house_move(false);
        assert!(!sim.state.elroy_suspended);
    }

    #[test]
    fn energizer_last_dot_starts_level_clear() {
        let mut board = floor_board(8, 6);
        board.pacman_start = [12, 20];
        board.tiles[2 * 8 + 2] = Tile::Energizer;
        let mut sim = Sim::new(board, 1).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        let mut cleared = false;
        for _ in 0..4 {
            let result = sim.step_frame(Action::Left);
            if result
                .events
                .iter()
                .any(|e| matches!(e, Event::LevelCleared))
            {
                cleared = true;
            }
        }
        assert!(cleared);
        assert!(sim.state.done);
        assert_eq!(sim.state.dots_remaining, 0);
        assert_eq!(sim.state.level_clear_age, 0);
        assert_eq!(sim.state.score, 50);
    }

    #[test]
    fn game_over_death_keeps_counters_and_updates_sprite_parity() {
        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        sim.state.lives = 0;
        sim.state.done = true;
        sim.state.death_flag = 1;
        sim.state.death_age = 220;
        sim.state.level_substate = 4;
        sim.state.mode_timer = 1;
        sim.state.release.died_in_level = false;
        sim.state.release.global_dot_counter = 9;
        sim.state.release.pinky_counter = 8;
        sim.state.release.inky_counter = 7;
        sim.state.release.clyde_counter = 6;
        sim.state.ghost_sprite_clock = 7;
        sim.state.ghost_sprite_parity = false;
        for g in &mut sim.state.ghosts {
            g.sprite_dir = Direction::Left;
            g.sprite = 144;
        }
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.death_age, 221);
        assert_eq!(sim.state.level_substate, 6);
        assert!(sim.state.release.died_in_level);
        assert_eq!(sim.state.release.global_dot_counter, 9);
        assert_eq!(sim.state.release.pinky_counter, 8);
        assert_eq!(sim.state.release.inky_counter, 7);
        assert_eq!(sim.state.release.clyde_counter, 6);
        assert_eq!(sim.state.ghost_sprite_clock, 0);
        assert!(sim.state.ghost_sprite_parity);
        assert_eq!(sim.state.ghosts[0].sprite, 148);
        assert_eq!(sim.state.game_state, 3);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.death_age, 222);
        assert_eq!(sim.state.level_substate, 7);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.death_age, 223);
        assert_eq!(sim.state.level_substate, 7);
        for _ in 0..(341 - 223) {
            sim.step_frame(Action::Noop);
        }
        assert_eq!(sim.state.death_age, 341);
        assert_eq!(sim.state.level_substate, 0);
        assert_eq!(sim.state.game_state, 1);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.death_age, 341);
        assert_eq!(sim.state.game_state, 1);
    }

    #[test]
    fn death_sprite_preview_updates_direction_before_age_227_override() {
        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        sim.state.frame = 5;
        sim.state.lives = 2;
        sim.state.death_flag = 1;
        sim.state.death_age = 225;
        sim.state.level_substate = 3;
        sim.state.mode_timer = 0;
        sim.state.ghost_sprite_parity = false;
        let g = &mut sim.state.ghosts[3];
        g.sprite_prev_dir = Direction::Right;
        g.sprite_prev2_dir = Direction::Left;
        g.sprite_prev_in_house = false;
        g.sprite_prev2_planned = None;
        g.sprite_dir = Direction::Left;
        g.last_move_dir = Direction::Left;
        let g2 = &mut sim.state.ghosts[2];
        g2.sprite_prev_dir = Direction::Up;
        g2.sprite_prev2_dir = Direction::Left;
        g2.sprite_prev_in_house = false;
        g2.sprite_prev2_planned = None;
        g2.sprite_dir = Direction::Left;
        g2.last_move_dir = Direction::Left;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.death_age, 226);
        assert_eq!(sim.state.ghosts[3].sprite_dir, Direction::Right);
        assert_eq!(sim.state.ghosts[3].sprite, 128);
        assert_eq!(sim.state.ghosts[2].sprite_dir, Direction::Up);
        assert_eq!(sim.state.ghosts[2].sprite, 152);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.death_age, 227);
        assert_eq!(sim.state.ghosts[2].sprite_dir, Direction::Right);
        assert_eq!(sim.state.ghosts[2].sprite, 128);
    }

    #[test]
    fn level_clear_updates_sprite_parity_and_display_directions() {
        let mut board = floor_board(8, 6);
        board.pacman_start = [12, 20];
        board.tiles[2 * 8 + 2] = Tile::Dot;
        let mut sim = Sim::new(board, 1).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        for _ in 0..4 {
            sim.step_frame(Action::Left);
        }
        assert!(sim.state.done);
        assert_eq!(sim.state.level_clear_age, 0);
        sim.state.frame = 5;
        sim.state.mode_timer = 1;
        sim.state.ghost_sprite_clock = 7;
        sim.state.ghost_sprite_parity = false;
        let g = &mut sim.state.ghosts[3];
        g.sprite_prev_dir = Direction::Right;
        g.sprite_prev2_dir = Direction::Left;
        g.sprite_prev_in_house = false;
        g.sprite_prev2_planned = None;
        g.sprite_dir = Direction::Left;
        g.last_move_dir = Direction::Left;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.level_clear_age, 1);
        assert_eq!(sim.state.level_substate, 12);
        assert_eq!(sim.state.ghost_sprite_clock, 0);
        assert!(sim.state.ghost_sprite_parity);
        assert_eq!(sim.state.ghosts[3].sprite_dir, Direction::Right);
        assert_eq!(sim.state.ghosts[3].sprite, 132);
    }

    #[test]
    fn blinky_tile_for_inky_projects_using_simulated_tick_direction() {
        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        sim.cur_slot = 0;
        sim.cur_ghost_et = 0;
        sim.ghost_et_arr = [0, 0];
        sim.state.elroy_suspended = true;
        sim.state.pacman.x = 4;
        sim.state.pacman.y = 4;
        for g in &mut sim.state.ghosts[1..] {
            g.in_house = true;
            g.released = false;
            g.status = GhostStatus::Alive;
        }
        let g = &mut sim.state.ghosts[0];
        g.status = GhostStatus::Alive;
        g.in_house = false;
        g.frightened = false;
        g.just_exited = false;
        g.pending_eyes = false;
        g.x = 44;
        g.y = 44;
        g.dir = Direction::Left;
        g.planned_dir = Some(Direction::Up);
        g.normal_pattern = 0xffff_ffff;
        g.tile = [5, 5];
        let tile = sim.blinky_tile_for_inky();
        assert_eq!(tile, (5, 4));
        assert_eq!((sim.state.ghosts[0].x, sim.state.ghosts[0].y), (44, 44));
        assert_eq!(sim.state.ghosts[0].dir, Direction::Left);
        assert_eq!(sim.state.ghosts[0].planned_dir, Some(Direction::Up));
        assert_eq!(sim.state.ghosts[0].normal_pattern, 0xffff_ffff);

        sim.board.tile_x_offset = -2;
        let g = &mut sim.state.ghosts[0];
        g.x = 13;
        g.y = 44;
        g.dir = Direction::Left;
        g.planned_dir = None;
        g.normal_pattern = 0xffff_ffff;
        g.tile = [0, 5];
        let tile = sim.blinky_tile_for_inky();
        assert_eq!(tile, (1, 5));

        let mut wide = Sim::new(floor_board(32, 8), 21).unwrap();
        wide.cur_slot = 0;
        wide.cur_ghost_et = 0;
        wide.ghost_et_arr = [0, 0];
        wide.state.elroy_suspended = true;
        wide.state.pacman.x = 4;
        wide.state.pacman.y = 4;
        for g in &mut wide.state.ghosts[1..] {
            g.in_house = true;
            g.released = false;
            g.status = GhostStatus::Alive;
        }
        let g = &mut wide.state.ghosts[0];
        g.status = GhostStatus::Alive;
        g.in_house = false;
        g.frightened = false;
        g.just_exited = false;
        g.pending_eyes = false;
        g.x = 241;
        g.y = 44;
        g.dir = Direction::Left;
        g.planned_dir = None;
        g.normal_pattern = 0xffff_ffff;
        g.tile = [27, 5];
        let tile = wide.blinky_tile_for_inky();
        assert_eq!(tile, (30, 5));

        let mut real_width = Sim::new(floor_board(28, 31), 21).unwrap();
        real_width.board.tile_x_offset = -2;
        real_width.board.tile_y_offset = -1;
        real_width.board.tunnel = Some(crate::board::Tunnel {
            row: 14,
            left_col: 0,
            right_col: 27,
            offscreen_pixels: 32,
        });
        real_width.cur_slot = 0;
        real_width.cur_ghost_et = 0;
        real_width.ghost_et_arr = [0, 0];
        real_width.state.elroy_suspended = true;
        real_width.state.pacman.x = 4;
        real_width.state.pacman.y = 4;
        for g in &mut real_width.state.ghosts[1..] {
            g.in_house = true;
            g.released = false;
            g.status = GhostStatus::Alive;
        }
        let g = &mut real_width.state.ghosts[0];
        g.status = GhostStatus::Alive;
        g.in_house = false;
        g.frightened = false;
        g.just_exited = false;
        g.pending_eyes = false;
        g.x = 255;
        g.y = 124;
        g.dir = Direction::Right;
        g.planned_dir = None;
        g.normal_pattern = 0xffff_ffff;
        g.tile = [-2, 14];
        assert_eq!(real_width.blinky_tile_for_inky(), (-3, 14));
    }

    #[test]
    fn zero_fright_reverse_uses_frightened_planned_choice_only_for_new_reversals() {
        let make_sim = || {
            let mut board = floor_board(8, 8);
            board.pacman_start = [4, 4];
            board.scatter_targets[0] = [4, 5];
            board.tiles[5 * 8 + 6] = Tile::Wall;
            let mut sim = Sim::new(board, 21).unwrap();
            sim.state.pacman.x = 4;
            sim.state.pacman.y = 4;
            sim.cur_phase = ModePhase::Scatter;
            sim.state.phase = ModePhase::Scatter;
            sim.cur_ghost_et = 0;
            sim.zero_fright_event = true;
            sim.zero_fright_event_slot = sim.cur_slot;
            let g = &mut sim.state.ghosts[0];
            g.status = GhostStatus::Alive;
            g.in_house = false;
            g.frightened = false;
            g.x = 44;
            g.y = 44;
            g.dir = Direction::Right;
            g.fright_candidate = Some(3);
            g.last_move_dir = Direction::Right;
            sim.state.ghost_reverse[0] = true;
            sim
        };
        let mut fresh = make_sim();
        fresh.zero_fright_new_reverse[0] = true;
        fresh.ghost_center_choice(0);
        assert_eq!(fresh.state.ghosts[0].dir, Direction::Up);
        let mut old = make_sim();
        old.zero_fright_new_reverse[0] = false;
        old.ghost_center_choice(0);
        assert_eq!(old.state.ghosts[0].dir, Direction::Right);
    }

    #[test]
    fn collision_after_house_move_restores_house_ghosts_and_elroy() {
        let mut board = floor_board(8, 8);
        board.pacman_start = [44, 44];
        board.ghost_starts = [[39, 44], [4, 36], [12, 36], [20, 36]];
        let mut sim = Sim::new(board, 21).unwrap();
        sim.state.pacman.x = 44;
        sim.state.pacman.y = 44;
        sim.state.pacman.dir = Some(Direction::Left);
        sim.state.pacman.normal_pattern = 0;
        sim.state.pacman.desired = None;
        sim.state.elroy_suspended = true;
        sim.state.elroy1 = false;
        sim.state.elroy2 = false;
        sim.state.release.home_timer = 0;
        for g in &mut sim.state.ghosts {
            g.status = GhostStatus::Alive;
            g.in_house = false;
            g.released = true;
            g.frightened = false;
            g.just_exited = false;
            g.pending_eyes = false;
        }
        let blinky = &mut sim.state.ghosts[0];
        blinky.x = 39;
        blinky.y = 44;
        blinky.dir = Direction::Left;
        blinky.normal_pattern = 0xffff_ffff;
        blinky.planned_dir = None;
        for (index, x) in [(1, 4), (2, 12), (3, 4)] {
            let g = &mut sim.state.ghosts[index];
            g.in_house = true;
            g.released = index == 3;
            g.house_phase = if index == 3 { 8 } else { 0 };
            g.x = x;
            g.y = 36;
            g.dir = Direction::Down;
        }
        let result = sim.step_frame(Action::Noop);
        assert!(result.events.iter().any(|e| matches!(e, Event::PacmanDied)));
        assert_eq!(sim.state.ghosts[3].x, 4);
        assert_eq!(sim.state.ghosts[3].y, 36);
        assert_eq!(sim.state.ghosts[3].house_phase, 8);
        assert!(sim.state.ghosts[3].in_house);
        assert!(sim.state.elroy_suspended);
        assert_eq!(sim.state.ghosts[0].x, 40);
    }

    #[test]
    fn delayed_zero_fright_reversal_consumes_rng_with_normal_plan() {
        let make_sim = || {
            let mut board = floor_board(8, 8);
            board.pacman_start = [4, 4];
            board.scatter_targets[0] = [4, 5];
            board.tiles[5 * 8 + 6] = Tile::Wall;
            let mut sim = Sim::new(board, 21).unwrap();
            sim.state.pacman.x = 4;
            sim.state.pacman.y = 4;
            sim.cur_phase = ModePhase::Scatter;
            sim.state.phase = ModePhase::Scatter;
            sim.cur_ghost_et = 0;
            sim.zero_fright_event = false;
            let g = &mut sim.state.ghosts[0];
            g.status = GhostStatus::Alive;
            g.in_house = false;
            g.frightened = false;
            g.x = 44;
            g.y = 44;
            g.dir = Direction::Right;
            g.fright_candidate = Some(3);
            g.last_move_dir = Direction::Right;
            sim.state.ghost_reverse[0] = true;
            sim
        };
        let mut delayed = make_sim();
        delayed.zero_fright_pending_rng[0] = true;
        delayed.ghost_center_choice(0);
        assert_eq!(delayed.state.rng, 1);
        assert_eq!(delayed.state.ghosts[0].fright_candidate, Some(2));
        assert!(!delayed.zero_fright_pending_rng[0]);
        assert_eq!(delayed.state.ghosts[0].dir, Direction::Right);

        let mut same_frame = make_sim();
        same_frame.zero_fright_event = true;
        same_frame.zero_fright_event_slot = same_frame.cur_slot;
        same_frame.zero_fright_new_reverse[0] = true;
        same_frame.zero_fright_pending_rng[0] = true;
        same_frame.ghost_center_choice(0);
        assert_eq!(same_frame.state.rng, 1);
        assert!(!same_frame.zero_fright_pending_rng[0]);
        assert_eq!(same_frame.state.ghosts[0].dir, Direction::Up);
    }

    #[test]
    fn zero_fright_pending_rng_only_for_centered_ghost_on_second_tick_chase() {
        fn event_sim(pac_x: u16, phase: ModePhase, ghost_x: u16) -> Sim {
            let mut board = floor_board(8, 8);
            board.pacman_start = [pac_x, 20];
            board.tiles[2 * 8 + 2] = Tile::Energizer;
            board.tiles[0] = Tile::Dot;
            let mut sim = Sim::new(board, 21).unwrap();
            sim.state.pacman.x = pac_x;
            sim.state.pacman.y = 20;
            sim.state.pacman.dir = Some(Direction::Left);
            sim.state.pacman.desired = Some(Direction::Left);
            sim.state.pacman.normal_pattern = 0xffff_ffff;
            sim.state.pacman.corner_from = None;
            sim.state.pacman.pause_frames = 0;
            sim.state.phase = phase;
            sim.state.mode_timer = if phase == ModePhase::Chase { 600 } else { 100 };
            sim.state.elroy_suspended = true;
            for g in &mut sim.state.ghosts {
                g.in_house = true;
                g.released = false;
                g.status = GhostStatus::Alive;
                g.normal_pattern = 0;
            }
            let g = &mut sim.state.ghosts[0];
            g.in_house = false;
            g.released = true;
            g.status = GhostStatus::Alive;
            g.x = ghost_x;
            g.y = 44;
            g.dir = Direction::Right;
            g.planned_dir = Some(Direction::Right);
            g.normal_pattern = 0;
            sim
        }

        let mut slot1_chase = event_sim(12, ModePhase::Chase, 44);
        for _ in 0..4 {
            slot1_chase.step_frame(Action::Left);
        }
        assert!(slot1_chase.zero_fright_pending_rng[0]);
        assert_eq!(slot1_chase.state.rng, 0);
        slot1_chase.state.ghosts[0].normal_pattern = 0x0000_8000;
        slot1_chase.step_frame(Action::Noop);
        assert!(!slot1_chase.zero_fright_pending_rng[0]);
        assert_eq!(slot1_chase.state.rng, 1);
        assert_eq!(slot1_chase.state.ghosts[0].fright_candidate, Some(2));

        let mut slot0_chase = event_sim(13, ModePhase::Chase, 44);
        for _ in 0..4 {
            slot0_chase.step_frame(Action::Left);
        }
        assert!(!slot0_chase.zero_fright_pending_rng[0]);
        slot0_chase.state.ghosts[0].normal_pattern = 0x0000_8000;
        slot0_chase.step_frame(Action::Noop);
        assert_eq!(slot0_chase.state.rng, 0);

        let mut slot1_scatter = event_sim(12, ModePhase::Scatter, 44);
        for _ in 0..4 {
            slot1_scatter.step_frame(Action::Left);
        }
        assert!(!slot1_scatter.zero_fright_pending_rng[0]);
        slot1_scatter.state.ghosts[0].normal_pattern = 0x0000_8000;
        slot1_scatter.step_frame(Action::Noop);
        assert_eq!(slot1_scatter.state.rng, 0);

        let mut off_center = event_sim(12, ModePhase::Chase, 43);
        for _ in 0..4 {
            off_center.step_frame(Action::Left);
        }
        assert!(!off_center.zero_fright_pending_rng[0]);
        off_center.state.ghosts[0].normal_pattern = 0x0000_8000;
        off_center.step_frame(Action::Noop);
        assert_eq!(off_center.state.rng, 0);
    }

    #[test]
    fn non_gameover_death_resets_global_counter_but_keeps_personal_counters_at_age_225() {
        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        sim.state.lives = 2;
        sim.state.death_flag = 1;
        sim.state.death_age = 220;
        sim.state.level_substate = 4;
        sim.state.mode_timer = 1;
        sim.state.release.died_in_level = false;
        sim.state.release.global_dot_counter = 112;
        sim.state.release.pinky_counter = 5;
        sim.state.release.inky_counter = 6;
        sim.state.release.clyde_counter = 7;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.death_age, 221);
        assert_eq!(sim.state.level_substate, 6);
        assert!(sim.state.release.died_in_level);
        assert_eq!(sim.state.release.global_dot_counter, 112);
        assert_eq!(sim.state.release.pinky_counter, 5);
        assert_eq!(sim.state.release.inky_counter, 6);
        assert_eq!(sim.state.release.clyde_counter, 7);
        for _ in 0..4 {
            sim.step_frame(Action::Noop);
        }
        assert_eq!(sim.state.death_age, 225);
        assert_eq!(sim.state.release.global_dot_counter, 0);
        assert_eq!(sim.state.release.pinky_counter, 5);
        assert_eq!(sim.state.release.inky_counter, 6);
        assert_eq!(sim.state.release.clyde_counter, 7);
    }

    #[test]
    fn fruit_values_follow_the_level_table() {
        let values: Vec<u16> = (1..=14)
            .map(|level| LevelParams::for_pacman(level).fruit_value)
            .collect();
        assert_eq!(
            values,
            vec![100, 300, 500, 500, 700, 700, 1000, 1000, 2000, 2000, 3000, 3000, 5000, 5000]
        );
        assert_eq!(LevelParams::for_pacman(21).fruit_value, 5000);
    }

    #[test]
    fn fruit_spawns_at_70_and_170_dots_with_level_value() {
        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        sim.state.dots_eaten = 69;
        sim.spawn_fruit_if_due();
        assert!(!sim.state.fruit_active);
        sim.state.dots_eaten = 70;
        sim.spawn_fruit_if_due();
        assert!(sim.state.fruit_active);
        assert_eq!(sim.state.fruit_spawned, 1);
        assert_eq!(sim.state.fruit_value, 5000);
        assert_eq!(sim.state.fruit_timer, Sim::FRUIT_LIFETIME_FRAMES);
        sim.spawn_fruit_if_due();
        assert_eq!(sim.state.fruit_spawned, 1);
        sim.state.dots_eaten = 169;
        sim.spawn_fruit_if_due();
        assert_eq!(sim.state.fruit_spawned, 1);
        sim.state.dots_eaten = 170;
        sim.spawn_fruit_if_due();
        assert_eq!(sim.state.fruit_spawned, 2);
        assert!(sim.state.fruit_active);
        assert_eq!(sim.state.fruit_value, 5000);

        let mut board = floor_board(8, 8);
        board.pacman_start = [12, 20];
        board.tiles[2 * 8 + 2] = Tile::Dot;
        let mut level1 = Sim::new(board, 1).unwrap();
        level1.state.dots_eaten = 69;
        level1.state.dots_remaining = 2;
        level1.state.pacman.x = 12;
        level1.state.pacman.y = 20;
        level1.state.pacman.dir = Some(Direction::Left);
        level1.state.pacman.desired = Some(Direction::Left);
        level1.state.pacman.normal_pattern = 0xffff_ffff;
        for g in &mut level1.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        for _ in 0..4 {
            level1.step_frame(Action::Left);
        }
        assert!(level1.state.fruit_active);
        assert_eq!(level1.state.fruit_value, 100);
    }

    #[test]
    fn fruit_is_eaten_on_pacman_overlap_once_and_clears_on_timer() {
        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        let (fx, fy) = sim.fruit_center();
        sim.state.pacman.x = fx;
        sim.state.pacman.y = fy;
        sim.state.pacman.dir = Some(Direction::Left);
        sim.state.pacman.desired = None;
        sim.state.pacman.normal_pattern = 0;
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        sim.state.fruit_active = true;
        sim.state.fruit_value = 5000;
        sim.state.fruit_timer = 100;
        sim.state.fruit_spawned = 1;
        sim.state.score = 6000;
        sim.step_frame(Action::Noop);
        assert!(!sim.state.fruit_active);
        assert_eq!(sim.state.score, 11000);
        assert_eq!(sim.state.lives, 4);
        assert!(sim.state.extra_life_awarded);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.score, 11000);

        let mut timed = Sim::new(floor_board(8, 8), 21).unwrap();
        timed.state.pacman.normal_pattern = 0;
        for g in &mut timed.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        timed.state.fruit_active = true;
        timed.state.fruit_value = 5000;
        timed.state.fruit_timer = 2;
        timed.step_frame(Action::Noop);
        assert!(timed.state.fruit_active);
        assert_eq!(timed.state.fruit_timer, 1);
        timed.step_frame(Action::Noop);
        assert!(!timed.state.fruit_active);
        assert_eq!(timed.state.fruit_timer, 0);
    }

    #[test]
    fn fruit_clears_on_death_and_level_clear_and_snapshot_restores_it() {
        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        sim.state.fruit_active = true;
        sim.state.fruit_timer = 10;
        sim.state.fruit_value = 5000;
        sim.state.fruit_spawned = 1;
        let mut events = Vec::new();
        let snap = sim.snapshot_p(0);
        sim.state.fruit_active = false;
        sim.state.fruit_timer = 0;
        sim.state.fruit_value = 0;
        sim.state.fruit_spawned = 2;
        sim.restore_p(&snap, &mut events);
        assert!(sim.state.fruit_active);
        assert_eq!(sim.state.fruit_timer, 10);
        assert_eq!(sim.state.fruit_value, 5000);
        assert_eq!(sim.state.fruit_spawned, 1);

        sim.state.lives = 2;
        sim.state.death_flag = 1;
        sim.state.death_age = 219;
        sim.state.level_substate = 3;
        sim.state.mode_timer = 1;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.death_age, 220);
        assert!(!sim.state.fruit_active);
        assert_eq!(sim.state.fruit_spawned, 1);

        let mut board = floor_board(8, 6);
        board.pacman_start = [12, 20];
        board.tiles[2 * 8 + 2] = Tile::Dot;
        let mut clear = Sim::new(board, 1).unwrap();
        for g in &mut clear.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        for _ in 0..4 {
            clear.step_frame(Action::Left);
        }
        assert!(clear.state.done);
        clear.state.fruit_active = true;
        clear.state.fruit_timer = 10;
        clear.state.fruit_spawned = 2;
        clear.step_frame(Action::Noop);
        assert_eq!(clear.state.level_clear_age, 1);
        assert!(!clear.state.fruit_active);
    }

    #[test]
    fn fruit_requires_the_center_pixel() {
        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        let (fx, fy) = sim.fruit_center();
        assert_eq!((fx, fy), (8, 52));
        sim.state.fruit_active = true;
        sim.state.fruit_value = 5000;
        sim.state.fruit_timer = 100;
        sim.state.pacman.normal_pattern = 0;
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        sim.state.pacman.x = fx + 1;
        sim.state.pacman.y = fy;
        sim.step_frame(Action::Noop);
        assert!(sim.state.fruit_active);
        sim.state.pacman.x = fx;
        sim.step_frame(Action::Noop);
        assert!(!sim.state.fruit_active);
        assert_eq!(sim.state.score, 5000);
    }

    #[test]
    fn kill_screen_tiles_replace_the_board_at_level_256() {
        let mut board = floor_board(8, 6);
        board.pacman_start = [12, 20];
        board.tiles[2 * 8 + 2] = Tile::Dot;
        let mut kill_tiles = vec![Tile::Wall; 8 * 6];
        kill_tiles[0] = Tile::Dot;
        kill_tiles[1] = Tile::Energizer;
        board.kill_screen_tiles = Some(kill_tiles.clone());
        let mut sim = Sim::new(board, 255).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        for _ in 0..4 {
            sim.step_frame(Action::Left);
        }
        assert!(sim.state.done);
        while sim.state.level != 255 {
            sim.step_frame(Action::Noop);
        }
        assert_eq!(sim.board.tiles, kill_tiles);
        assert_eq!(sim.state.level_substate, 35);
        assert_eq!(sim.state.dots_remaining, 1);
    }

    #[test]
    fn level_clear_resets_counters_and_updates_level_params() {
        let mut board = floor_board(8, 6);
        board.pacman_start = [12, 20];
        board.tiles[2 * 8 + 2] = Tile::Dot;
        let mut sim = Sim::new(board, 1).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        sim.state.release.pinky_counter = 3;
        sim.state.release.inky_counter = 4;
        sim.state.release.clyde_counter = 5;
        for _ in 0..4 {
            sim.step_frame(Action::Left);
        }
        assert!(sim.state.done);
        while sim.state.level != 1 {
            sim.step_frame(Action::Noop);
        }
        assert_eq!(sim.state.release.pinky_counter, 0);
        assert_eq!(sim.state.release.inky_counter, 0);
        assert_eq!(sim.state.release.clyde_counter, 0);
        assert_eq!(sim.params.pacman_speed, 90);
        while !sim.state.level_start_pending {
            sim.step_frame(Action::Noop);
        }
        assert_eq!(sim.state.level_substate, 3);
        assert!(sim.state.level_start_pending);
        assert_eq!(sim.state.mode_timer, 0);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.level_substate, 3);
        assert!(!sim.state.level_start_pending);
        assert_eq!(sim.state.mode_timer, 1);
    }

    #[test]
    fn frightened_sprites_swap_pacman_and_blinky_and_use_blue_frames() {
        let mut sim = Sim::new(floor_board(8, 8), 1).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = false;
            g.released = true;
            g.frightened = true;
        }
        sim.state.energizer_timer = 100;
        sim.state.ghost_sprite_parity = false;
        sim.state.ghost_sprite_clock = 0;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.pacman.sprite, 112);
        assert_eq!(sim.state.ghosts[0].sprite, sim.state.pacman.display_sprite);
        assert_eq!(sim.state.ghosts[1].sprite, 112);
        assert_eq!(sim.state.ghosts[2].sprite, 112);
        assert_eq!(sim.state.ghosts[3].sprite, 112);
    }

    #[test]
    fn pending_eyes_special_sprite_waits_for_late_slot_delay() {
        let mut sim = Sim::new(floor_board(8, 8), 1).unwrap();
        sim.state.freeze_ticks = 10;
        sim.state.ghosts[0].pending_eyes = true;
        sim.state.pending_special_value = Some(160);
        sim.state.pending_special_ready = false;
        sim.step_frame(Action::Noop);
        assert_ne!(sim.state.ghosts[1].sprite, 160);
        assert!(sim.state.pending_special_ready);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.ghosts[1].sprite, 160);
    }

    #[test]
    fn collision_checks_ghosts_from_last_to_first() {
        let mut sim = Sim::new(floor_board(8, 8), 21).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        sim.state.pacman.x = 44;
        sim.state.pacman.y = 44;
        for index in [0, 2] {
            let g = &mut sim.state.ghosts[index];
            g.x = 44;
            g.y = 44;
            g.in_house = false;
            g.status = GhostStatus::Alive;
        }
        assert!(matches!(
            sim.find_collision(44, 44),
            Some(Collision::PacmanDeath(2))
        ));
    }

    #[test]
    fn elroy_resumes_one_frame_after_blinky_leaves_the_house() {
        let mut sim = Sim::new(floor_board(8, 8), 1).unwrap();
        sim.state.dots_remaining = 10;
        sim.state.elroy_suspended = true;
        sim.state.elroy_resume_pending = true;
        sim.state.pacman.normal_pattern = 0;
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        sim.step_frame(Action::Noop);
        assert!(!sim.state.elroy_suspended);
        assert!(sim.state.elroy1);
    }

    #[test]
    fn home_timer_increments_during_ghost_eat_freeze() {
        let mut sim = Sim::new(floor_board(8, 8), 1).unwrap();
        sim.state.freeze_ticks = 4;
        sim.state.release.home_timer = 0;
        sim.state.pacman.normal_pattern = 0;
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.release.home_timer, 1);
    }

    #[test]
    fn snapshot_start_can_skip_initial_sprite_frame() {
        let board = floor_board(8, 8);
        let start = StartState {
            pacman_x: board.pacman_start[0],
            pacman_y: board.pacman_start[1],
            ghost_positions: board.ghost_starts,
            mode_timer: 2,
            home_timer: 2,
            house_phase: 0,
            ghost_sprite_clock: Some(1),
            pacman_sprite_phase: Some(5),
            suppress_initial_sprite_frame: true,
        };
        let sim = Sim::new_with_start(board, 1, start).unwrap();
        assert_eq!(sim.state.ghost_sprite_clock, 1);
        assert_eq!(sim.state.pacman.sprite_phase, 5);
        assert!(sim.state.suppress_initial_sprite_frame);
    }

    #[test]
    fn blinky_revives_at_y128_with_house_phase_and_elroy_suspended() {
        let mut sim = Sim::new(floor_board(8, 8), 1).unwrap();
        let exit_x = sim.ghost_exit_x() as u16;
        let g = &mut sim.state.ghosts[0];
        g.status = GhostStatus::EnteringHouse;
        g.x = exit_x;
        g.y = 127;
        g.in_house = false;
        sim.eyes_tick(0);
        let g = &sim.state.ghosts[0];
        assert_eq!(g.status, GhostStatus::Alive);
        assert_eq!((g.x, g.y), (exit_x, 128));
        assert_eq!(g.house_phase, 8);
        assert_eq!(g.dir, Direction::Down);
        assert!(sim.house_revived[0]);
        assert!(sim.state.elroy_suspended);
    }

    #[test]
    fn pacman_sprite_uses_pixel_position_and_facing_direction() {
        assert_eq!(pacman_sprite_for(Direction::Right, 128, 0), 184);
        assert_eq!(pacman_sprite_for(Direction::Right, 130, 0), 176);
        assert_eq!(pacman_sprite_for(Direction::Right, 134, 0), 192);
        assert_eq!(pacman_sprite_for(Direction::Left, 128, 0), 194);
        assert_eq!(pacman_sprite_for(Direction::Left, 130, 0), 186);
        assert_eq!(pacman_sprite_for(Direction::Down, 0, 128), 192);
        assert_eq!(pacman_sprite_for(Direction::Down, 0, 130), 188);
        assert_eq!(pacman_sprite_for(Direction::Down, 0, 132), 180);
        assert_eq!(pacman_sprite_for(Direction::Up, 0, 128), 189);
        assert_eq!(pacman_sprite_for(Direction::Up, 0, 130), 181);
        assert_eq!(pacman_sprite_for(Direction::Up, 0, 132), 189);
        assert_eq!(pacman_sprite_for(Direction::Up, 0, 134), 192);
    }

    #[test]
    fn ghost_eat_freeze_waits_for_next_tick_from_collision_slot() {
        let mut board = floor_board(8, 8);
        board.pacman_start = [44, 44];
        board.ghost_starts = [[44, 44], [4, 44], [20, 44], [28, 44]];
        let mut sim = Sim::new(board, 21).unwrap();
        sim.state.frame = 4;
        let mut events = Vec::new();
        sim.eat_ghost(0, 0, &mut events);
        assert_eq!(sim.state.freeze_ticks, 111);
        let mut events = Vec::new();
        sim.eat_ghost(0, 1, &mut events);
        assert_eq!(sim.state.freeze_ticks, 122);
    }

    #[test]
    fn elroy_waits_while_clyde_is_at_home() {
        let mut sim = Sim::new(floor_board(8, 8), 1).unwrap();
        sim.state.dots_remaining = 1;
        sim.state.elroy1 = false;
        sim.state.elroy2 = false;
        let g = &mut sim.state.ghosts[3];
        g.status = GhostStatus::Alive;
        g.in_house = true;
        g.released = false;
        sim.sync_elroy();
        assert!(!sim.state.elroy1);
        assert!(!sim.state.elroy2);
        sim.state.ghosts[3].released = true;
        sim.sync_elroy();
        assert!(sim.state.elroy1);
        assert!(sim.state.elroy2);
    }

    #[test]
    fn pending_eyes_cleared_during_freeze_uses_default_eyes_picture_next_frame() {
        let mut sim = Sim::new(floor_board(8, 8), 1).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        sim.state.freeze_ticks = 1;
        sim.state.ghosts[2].pending_eyes = true;
        sim.state.ghosts[2].sprite = 116;
        sim.step_frame(Action::Noop);
        assert!(!sim.state.ghosts[2].pending_eyes);
        assert!(sim.state.ghosts[2].pending_eyes_default_sprite);
        assert_eq!(sim.state.ghosts[2].sprite, 116);
        sim.state.freeze_ticks = 5;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.ghosts[2].sprite, 128);
        assert!(!sim.state.ghosts[2].pending_eyes_default_sprite);
    }

    #[test]
    fn special_score_sprite_displaces_pinky_into_pacman_slot_during_freeze() {
        let mut sim = Sim::new(floor_board(8, 8), 1).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = false;
            g.released = true;
        }
        sim.state.energizer_timer = 100;
        sim.state.freeze_ticks = 5;
        sim.state.ghosts[0].pending_eyes = true;
        sim.state.ghosts[1].status = GhostStatus::Eyes;
        sim.state.ghosts[1].sprite = 152;
        sim.state.ghosts[0].sprite = 112;
        sim.state.pending_special_value = Some(164);
        sim.state.pending_special_ready = true;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.ghosts[1].sprite, 164);
        assert_eq!(sim.state.pacman.sprite, 152);
        assert_eq!(sim.state.displaced_pinky_sprite, Some(152));

        sim.state.ghosts[0].pending_eyes = true;
        sim.state.pending_special_ready = false;
        sim.state.ghosts[1].sprite = 164;
        sim.state.pacman.sprite = 152;
        sim.state.freeze_ticks = 5;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.displaced_pinky_sprite, None);
        assert_ne!(sim.state.ghosts[1].sprite, 164);
    }

    #[test]
    fn freeze_holds_pacman_facing_and_buffered_turn_until_unfrozen() {
        let mut sim = Sim::new(floor_board(8, 8), 1).unwrap();
        sim.state.pacman.dir = Some(Direction::Left);
        sim.state.pacman.desired = Some(Direction::Up);
        sim.state.pacman.normal_pattern = 0;
        sim.state.freeze_ticks = 2;
        let held = sim.state.pacman.display_sprite;
        sim.step_frame(Action::Up);
        assert_eq!(sim.state.pacman.dir, Some(Direction::Left));
        assert_eq!(sim.state.pacman.sprite, held);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.pacman.dir, Some(Direction::Up));
    }

    #[test]
    fn pause_defers_buffered_turn_until_movement_resumes() {
        let mut sim = Sim::new(floor_board(8, 8), 1).unwrap();
        sim.state.pacman.dir = Some(Direction::Up);
        sim.state.pacman.desired = Some(Direction::Left);
        sim.state.pacman.pause_frames = 2;
        sim.state.pacman.normal_pattern = 0;
        sim.state.pacman.sprite_phase = 4;
        sim.step_frame(Action::Left);
        assert_eq!(sim.state.pacman.dir, Some(Direction::Up));
        assert_eq!(sim.state.pacman.pause_frames, 0);
        assert_eq!(sim.state.pacman.sprite_phase, 4);
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.pacman.dir, Some(Direction::Left));
    }

    #[test]
    fn corner_reversal_resets_mouth_phase_from_two_minus_phase() {
        let mut sim = Sim::new(floor_board(8, 8), 1).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        sim.state.pacman.x = 44;
        sim.state.pacman.y = 44;
        sim.state.pacman.dir = Some(Direction::Up);
        sim.state.pacman.desired = Some(Direction::Right);
        sim.state.pacman.corner_from = Some(Direction::Left);
        sim.state.pacman.normal_pattern = 0xffff_ffff;
        sim.state.pacman.sprite_phase = 0;
        let old_x = sim.state.pacman.x;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.pacman.dir, Some(Direction::Right));
        let dx = (sim.state.pacman.x as i32 - old_x as i32).unsigned_abs() as u8;
        assert_eq!(sim.state.pacman.sprite_phase, (2 + dx) & 7);
    }

    #[test]
    fn revived_side_ghost_uses_global_house_phase_and_same_frame_step() {
        let mut board = floor_board(20, 20);
        board.ghost_starts[2][0] = 144;
        let mut sim = Sim::new(board, 1).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        sim.state.pacman.normal_pattern = 0;
        let g = &mut sim.state.ghosts[2];
        g.status = GhostStatus::ReturningHome;
        g.in_house = false;
        g.released = true;
        g.x = 143;
        g.y = 128;
        g.dir = Direction::Left;
        sim.state.house_move_phase = 8;
        sim.step_frame(Action::Noop);
        let g = &sim.state.ghosts[2];
        assert_eq!(g.status, GhostStatus::Alive);
        assert_eq!((g.x, g.y), (144, 127));
        assert_eq!(g.dir, Direction::Up);
        assert!(!g.released);
        assert!(g.revived_waiting);
        assert_eq!(g.house_phase, 0);
        assert_eq!(sim.state.house_move_phase, 0);
    }

    #[test]
    fn revived_side_ghost_waits_when_freeze_holds_house_phase() {
        let mut board = floor_board(20, 20);
        board.ghost_starts[2][0] = 144;
        let mut sim = Sim::new(board, 1).unwrap();
        for g in &mut sim.state.ghosts {
            g.in_house = true;
            g.released = false;
        }
        sim.state.pacman.normal_pattern = 0;
        let g = &mut sim.state.ghosts[2];
        g.status = GhostStatus::ReturningHome;
        g.in_house = false;
        g.released = true;
        g.x = 143;
        g.y = 128;
        g.dir = Direction::Left;
        sim.state.house_move_phase = 0;
        sim.step_frame(Action::Noop);
        let g = &sim.state.ghosts[2];
        assert_eq!((g.x, g.y), (144, 128));
        assert_eq!(g.dir, Direction::Down);
        assert_eq!(g.house_phase, 8);
        assert_eq!(sim.state.house_move_phase, 8);
    }

    #[test]
    fn side_ghost_revived_during_freeze_waits_for_release() {
        let mut board = floor_board(8, 8);
        board.ghost_starts[1][0] = 0;
        let mut sim = Sim::new(board, 1).unwrap();
        let exit_x = sim.ghost_exit_x() as u16;
        let g = &mut sim.state.ghosts[1];
        g.status = GhostStatus::EnteringHouse;
        g.x = exit_x;
        g.y = 127;
        g.in_house = false;
        sim.state.freeze_ticks = 5;
        sim.eyes_tick(1);
        assert_eq!(sim.state.ghosts[1].status, GhostStatus::Alive);
        assert!(!sim.state.ghosts[1].released);
        assert_eq!(sim.state.ghosts[1].revive_grace, 2);
        let g = &mut sim.state.ghosts[1];
        g.status = GhostStatus::EnteringHouse;
        g.y = 127;
        sim.state.freeze_ticks = 0;
        sim.eyes_tick(1);
        assert!(sim.state.ghosts[1].released);
    }

    #[test]
    fn house_ghost_sprite_direction_lags_and_revival_keeps_facing() {
        let mut sim = Sim::new(floor_board(8, 8), 1).unwrap();
        let g = &mut sim.state.ghosts[0];
        g.in_house = true;
        g.status = GhostStatus::Alive;
        g.dir = Direction::Right;
        g.sprite_prev_dir = Direction::Right;
        g.sprite_prev2_dir = Direction::Up;
        g.sprite_prev_in_house = true;
        g.last_move_dir = Direction::Up;
        g.revive_grace = 0;
        assert_eq!(sim.ghost_display_dirs()[0], Direction::Up);
        sim.state.ghosts[0].revive_grace = 1;
        assert_eq!(sim.ghost_display_dirs()[0], Direction::Right);
        let g = &mut sim.state.ghosts[0];
        g.in_house = false;
        g.sprite_prev_dir = Direction::Left;
        g.sprite_prev2_dir = Direction::Left;
        g.last_move_dir = Direction::Up;
        assert_eq!(sim.ghost_display_dirs()[0], Direction::Left);
    }

    #[test]
    fn fresh_level_one_starts_blinky_at_house_exit() {
        let board = floor_board(8, 8);
        let exit_x = (board.ghost_house.exit[0] as i16 - board.tile_x_offset) * 8;
        let start_x = board.ghost_starts[0][0];
        let one = Sim::new(board.clone(), 1).unwrap();
        assert_eq!(one.state.ghosts[0].x as i16, exit_x);
        let two = Sim::new(board, 2).unwrap();
        assert_eq!(two.state.ghosts[0].x, start_x);
    }
}
