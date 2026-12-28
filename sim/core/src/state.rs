use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Action {
    Noop = 0,
    Up = 1,
    Down = 2,
    Left = 3,
    Right = 4,
}

impl Action {
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Noop),
            1 => Some(Self::Up),
            2 => Some(Self::Down),
            3 => Some(Self::Left),
            4 => Some(Self::Right),
            _ => None,
        }
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn direction(self) -> Option<Direction> {
        match self {
            Self::Noop => None,
            Self::Up => Some(Direction::Up),
            Self::Down => Some(Direction::Down),
            Self::Left => Some(Direction::Left),
            Self::Right => Some(Direction::Right),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Direction {
    #[default]
    Up,
    Down,
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum GhostStatus {
    #[default]
    Alive,
    Eyes,
    EnteringHouse,
    LeavingHouse,
    ReturningHome,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ModePhase {
    #[default]
    Scatter,
    Chase,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PacmanState {
    pub x: u16,
    pub y: u16,
    pub dir: Option<Direction>,
    pub desired: Option<Direction>,
    /// Speed-pattern remainder, in sixteenths of a pixel (0..16).
    #[serde(default)]
    pub speed_phase: u8,
    /// Frames still paused after eating a dot or energizer.
    #[serde(default)]
    pub pause_frames: u8,
    /// Direction being left while cornering around a tile centre.
    #[serde(default)]
    pub corner_from: Option<Direction>,
    /// Speed phase held for one frame after a dot eaten mid-move.
    #[serde(default)]
    pub phase_hold: bool,
    /// Whether the current pause advances the speed phase (energizer pause).
    #[serde(default)]
    pub pause_advances: bool,
    /// Rotating normal-speed bit pattern (bit 15 read before each rotate-left).
    #[serde(default)]
    pub normal_pattern: u32,
    /// Rotating frightened-speed bit pattern.
    #[serde(default)]
    pub fright_pattern: u32,
    /// Mouth animation phase (0..7) before the frame's movement is applied.
    #[serde(default = "default_pacman_sprite_phase")]
    pub sprite_phase: u8,
    /// Direction drawn on the current sprite (one frame behind movement).
    #[serde(default = "default_sprite_dir")]
    pub sprite_dir: Direction,
    /// True when the previous frame was a dot/energizer pause frame.
    #[serde(default)]
    pub sprite_prev_pause: bool,
    /// Pac-Man sprite register value.
    #[serde(default = "default_pacman_sprite")]
    pub sprite: u8,
    /// Unswapped Pac-Man sprite value for the current frame (used while sprite
    /// registers are swapped during an energizer).
    #[serde(default = "default_pacman_sprite")]
    pub display_sprite: u8,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GhostState {
    pub x: u16,
    pub y: u16,
    pub dir: Direction,
    pub status: GhostStatus,
    pub frightened: bool,
    /// Speed-pattern remainder, in sixteenths of a pixel (0..16).
    #[serde(default)]
    pub speed_phase: u8,
    /// Speed percent used by the current speed pattern (to detect changes).
    #[serde(default)]
    pub speed_units: u8,
    /// True while the ghost is still inside the house or leaving it.
    #[serde(default)]
    pub in_house: bool,
    /// One-tile lookahead direction decided at the previous tile centre.
    #[serde(default)]
    pub planned_dir: Option<Direction>,
    /// Normal-speed pattern phase, advancing every frame even in the house
    /// and tunnel so that leaving them resumes on the right frame.
    #[serde(default)]
    pub normal_phase: u8,
    #[serde(default)]
    pub normal_units: u8,
    /// Pattern-offset index (0..4) for normal ghost speed; shifts at
    /// energizers (+2) and tunnel passages (+3).
    #[serde(default)]
    pub normal_s: u8,
    /// True while crossing the tunnel (slow tiles and off-screen lane).
    #[serde(default)]
    pub in_tunnel: bool,
    /// At the outer edge of the tunnel slow zone: first frame is slow, the
    /// next uses normal speed.
    #[serde(default)]
    pub tunnel_edge: bool,
    /// Frames left in the 63-frame tunnel slow traversal.
    #[serde(default)]
    pub slow_remaining: u8,
    /// Whether this ghost has already applied the one-time tunnel phase shift.
    #[serde(default)]
    pub tunnel_shifted: bool,
    /// Suppresses re-entering slow mode until the ghost leaves the slow zone.
    #[serde(default)]
    pub slow_cooldown: bool,
    /// Last tile centre reached (used for Inky's off-screen Blinky reference).
    #[serde(default)]
    pub tile: [i16; 2],
    /// Rotating normal-speed bit pattern.
    #[serde(default)]
    pub normal_pattern: u32,
    /// Rotating frightened-speed bit pattern.
    #[serde(default)]
    pub fright_pattern: u32,
    /// Rotating tunnel-speed bit pattern.
    #[serde(default)]
    pub tunnel_pattern: u32,
    /// Rotating Elroy-1 bit pattern.
    #[serde(default)]
    pub elroy1_pattern: u32,
    /// Rotating Elroy-2 bit pattern.
    #[serde(default)]
    pub elroy2_pattern: u32,
    /// House release flag (leaving ghosts stay in_house until the exit).
    #[serde(default)]
    pub released: bool,
    /// Revived during a ghost-eat freeze and still waiting to leave the house.
    #[serde(default)]
    pub revived_waiting: bool,
    /// Half-pixel house movement phase (0..16).
    #[serde(default)]
    pub house_phase: u8,
    /// Frightened-turn candidate direction code (0=R, 1=D, 2=L, 3=U).
    #[serde(default)]
    pub fright_candidate: Option<u8>,
    /// Eaten this slot, waiting to turn into eyes on the first unfrozen slot.
    #[serde(default)]
    pub pending_eyes: bool,
    /// Pending eyes cleared during a ghost-eat freeze: draw the default eyes picture next frame.
    #[serde(default)]
    pub pending_eyes_default_sprite: bool,
    /// Frames after revival during which the in-house sprite keeps the revived facing.
    #[serde(default)]
    pub revive_grace: u8,
    /// Skip maze ticks on the frame a ghost exits the house.
    #[serde(default)]
    pub just_exited: bool,
    /// Ghost sprite register value.
    #[serde(default = "default_ghost_sprite")]
    pub sprite: u8,
    /// Direction drawn on the ghost sprite (frozen during death/reset).
    #[serde(default = "default_sprite_dir")]
    pub sprite_dir: Direction,
    /// Direction of the ghost's last pixel movement.
    #[serde(default = "default_sprite_dir")]
    pub last_move_dir: Direction,
    /// Ghost dir from the previous frame (for sprite direction preview).
    #[serde(default = "default_sprite_dir")]
    pub sprite_prev_dir: Direction,
    /// Ghost dir from two frames ago.
    #[serde(default = "default_sprite_dir")]
    pub sprite_prev2_dir: Direction,
    /// Ghost in_house flag from the previous frame.
    #[serde(default)]
    pub sprite_prev_in_house: bool,
    /// Ghost planned_dir from two frames ago.
    #[serde(default)]
    pub sprite_prev2_planned: Option<Direction>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GhostReleaseState {
    pub global_dot_counter: u16,
    pub pinky_counter: u16,
    pub inky_counter: u16,
    pub clyde_counter: u16,
    pub died_in_level: bool,
    pub home_timer: u16,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct State {
    pub frame: u64,
    /// Raw game level byte (0-based); displayed level is `level + 1`.
    pub level: u8,
    pub score: u32,
    pub lives: u8,
    pub dots_eaten: u16,
    pub dots_remaining: u16,
    pub pacman: PacmanState,
    pub ghosts: [GhostState; 4],
    pub mode_timer: u32,
    pub energizer_timer: u16,
    pub ghosts_eaten: u8,
    pub phase: ModePhase,
    pub release: GhostReleaseState,
    pub done: bool,
    /// Packed bitmap of eaten dot/energizer tiles (bit index = row * width + col).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub eaten_mask: Vec<u8>,
    /// Forced-reversal request for each ghost, applied at the next tile centre.
    #[serde(default)]
    pub ghost_reverse: [bool; 4],
    /// Frames the ghosts are frozen by an energizer eaten this frame.
    #[serde(default)]
    pub ghost_freeze: u8,
    #[serde(default)]
    pub elroy1: bool,
    #[serde(default)]
    pub elroy2: bool,
    #[serde(default)]
    pub elroy_suspended: bool,
    #[serde(default)]
    pub extra_life_awarded: bool,
    /// Small deterministic random state for frightened-ghost turns.
    #[serde(default)]
    pub rng: u32,
    /// Energizers eaten this level (used by the empirically observed phase
    /// cadence of Pac-Man's speed pattern).
    #[serde(default)]
    pub energizer_count: u8,
    /// Tick slots remaining in a ghost-eaten freeze.
    #[serde(default)]
    pub freeze_ticks: u32,
    /// Death animation / caught-ghost marker (0 while alive, 1..4 caught ghost,
    /// 5..16 death animation frames).
    #[serde(default)]
    pub death_flag: u8,
    /// 3 during live play; 4/6/9/10 during the death and reset sequence.
    #[serde(default = "default_level_substate")]
    pub level_substate: u8,
    #[serde(default = "default_game_state")]
    pub game_state: u8,
    /// Frames since the fatal collision frame (0 on the collision frame).
    #[serde(default)]
    pub death_age: u32,
    /// Frames since the level-clear frame (0 on the last-dot frame).
    #[serde(default)]
    pub level_clear_age: u32,
    /// True when the fatal collision happened in the second tick slot of the frame.
    #[serde(default)]
    pub death_late_slot: bool,
    /// Frame-counter threshold after death-flag reset at age 225.
    #[serde(default)]
    pub death_resume_threshold: u16,
    /// Coin credits (0 in gameplay traces; kept for trace/state parity).
    #[serde(default)]
    pub credits: u8,
    /// Shared ghost sprite colour/parity bit (toggles every 8 sprite clocks).
    #[serde(default)]
    pub ghost_sprite_parity: bool,
    /// Ghost sprite clock within the 8-frame parity cycle.
    #[serde(default)]
    pub ghost_sprite_clock: u8,
    /// Global ghost-house movement phase (8 = move this frame, 0 = skip).
    #[serde(default)]
    pub house_move_phase: u8,
    /// True while the bonus fruit is on the board.
    #[serde(default)]
    pub fruit_active: bool,
    /// Frames remaining before the bonus fruit disappears.
    #[serde(default)]
    pub fruit_timer: u16,
    /// Points the current or most recent bonus fruit is worth.
    #[serde(default)]
    pub fruit_value: u16,
    /// How many of the level's two fruit spawn thresholds have passed (0..2).
    #[serde(default)]
    pub fruit_spawned: u8,
    /// True on the first live frame of a new level before actors start ticking.
    #[serde(default)]
    pub level_start_pending: bool,
    /// Intermission kind for the current level-clear sequence (0 none).
    #[serde(default)]
    pub level_clear_intermission: u8,
    /// Sprite parity held while an eaten ghost is in its pending-eyes freeze.
    #[serde(default)]
    pub pending_eyes_parity: Option<bool>,
    /// Special sprite value shown in the second ghost slot while an eaten
    /// ghost is pending eyes, and whether it is ready to show.
    #[serde(default)]
    pub pending_special_value: Option<u8>,
    #[serde(default)]
    pub pending_special_ready: bool,
    /// Normal Pinky sprite displaced when the eaten-ghost score sprite uses slot 1.
    #[serde(default)]
    pub displaced_pinky_sprite: Option<u8>,
    /// True after Blinky leaves the house following an eaten-ghost return.
    #[serde(default)]
    pub elroy_resume_pending: bool,
    /// Snapshot start that already passed the first sprite frame.
    #[serde(default)]
    pub suppress_initial_sprite_frame: bool,
}

fn default_level_substate() -> u8 {
    3
}

fn default_game_state() -> u8 {
    3
}

fn default_sprite_dir() -> Direction {
    Direction::Left
}

fn default_pacman_sprite_phase() -> u8 {
    4
}

fn default_pacman_sprite() -> u8 {
    194
}

fn default_ghost_sprite() -> u8 {
    128
}

/// Optional recorded frame-0 starting snapshot, used when a route begins after an
/// extra boot frame (the level-1 recording).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StartState {
    pub pacman_x: u16,
    pub pacman_y: u16,
    pub ghost_positions: [[u16; 2]; 4],
    pub mode_timer: u32,
    pub home_timer: u16,
    pub house_phase: u8,
    #[serde(default)]
    pub ghost_sprite_clock: Option<u8>,
    #[serde(default)]
    pub pacman_sprite_phase: Option<u8>,
    #[serde(default)]
    pub suppress_initial_sprite_frame: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Event {
    DotEaten,
    EnergizerEaten,
    GhostEaten { index: usize },
    PacmanDied,
    LevelCleared,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepResult {
    pub events: Vec<Event>,
    pub done: bool,
}

impl StepResult {
    pub fn empty(done: bool) -> Self {
        Self {
            events: Vec::new(),
            done,
        }
    }
}
