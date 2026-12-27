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
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GhostState {
    pub x: u16,
    pub y: u16,
    pub dir: Direction,
    pub status: GhostStatus,
    pub frightened: bool,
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
