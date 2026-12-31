use serde::{Deserialize, Serialize};

use crate::pyramid::{CubeMove, CUBES};

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    #[default]
    Noop,
    UpRight,
    DownRight,
    DownLeft,
    UpLeft,
}

impl Action {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Action::Noop),
            1 => Some(Action::UpRight),
            2 => Some(Action::DownRight),
            3 => Some(Action::DownLeft),
            4 => Some(Action::UpLeft),
            _ => None,
        }
    }
    pub fn as_u8(self) -> u8 {
        self as u8
    }
    pub fn cube_move(self) -> Option<CubeMove> {
        CubeMove::from_action(self)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    #[default]
    Playing,
    Dying,
    RoundClear,
    GameOver,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hop {
    pub mv: Option<CubeMove>,
    /// Air frames already moved (0..=25).
    pub moves: u8,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QbertState {
    /// 8.8 fixed point; low byte is the fraction.
    pub x_fp: u16,
    pub y_fp: u16,
    /// Cube he is on or hopping to; 0 or out of range is off the pyramid.
    pub row: i8,
    pub col: i8,
    /// 0 in the air; 24 down to 16 on the ground, 16 ready.
    pub timer: u8,
    pub off: bool,
    pub on_disc: bool,
    pub intro: bool,
    pub hop: Option<Hop>,
    #[serde(default)]
    pub pending: Option<CubeMove>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Discs {
    pub right: [u16; 7],
    pub left: [u16; 7],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnemyState {
    pub active: u8,
    pub kind: u8,
    pub look: u8,
    pub timer: u8,
    pub x: u8,
    pub y: u8,
    pub row: i8,
    pub col: i8,
    #[serde(default)]
    pub turn: u8,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct State {
    pub schema: u32,
    pub frame: u64,
    pub phase: Phase,
    pub score: u32,
    pub lives: u8,
    pub level: u8,
    pub color_start: u8,
    pub color_other: u8,
    pub color_target: u8,
    pub cubes: [u8; CUBES],
    pub discs: Discs,
    pub qbert: QbertState,
    pub enemies: [EnemyState; 10],
    pub spawn_timer: u16,
    pub freeze_timer: u16,
    pub greens_left: u8,
    pub frozen: bool,
    pub coily: u8,
    #[serde(default)]
    pub clear_timer: u16,
    #[serde(default)]
    pub clear_reset: u8,
    #[serde(default)]
    pub start_pause: u8,
    #[serde(default)]
    pub done: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepResult {
    pub events: Vec<String>,
    pub done: bool,
}
