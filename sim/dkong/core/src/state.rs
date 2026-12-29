use serde::{Deserialize, Serialize};

use crate::barrel::BarrelState;
use crate::conveyor::{PieState, SideLadderState};
use crate::elevator::{LiftState, SpringState};
use crate::rivet::{FireballState, HammerState};
use crate::rng::RngState;
use crate::scene::ScreenKind;

/// 8.8 fixed-point value.
pub type Fix = i32;
pub const FX_ONE: Fix = 256;

pub fn fx_px(px: i32) -> Fix {
    px << 8
}

pub fn fx_to_px(value: Fix) -> i32 {
    value >> 8
}

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Action {
    #[default]
    Noop = 0,
    Left = 1,
    Right = 2,
    Up = 3,
    Down = 4,
    Jump = 5,
    JumpLeft = 6,
    JumpRight = 7,
}

impl Action {
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Noop),
            1 => Some(Self::Left),
            2 => Some(Self::Right),
            3 => Some(Self::Up),
            4 => Some(Self::Down),
            5 => Some(Self::Jump),
            6 => Some(Self::JumpLeft),
            7 => Some(Self::JumpRight),
            _ => None,
        }
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn has_jump(self) -> bool {
        matches!(self, Self::Jump | Self::JumpLeft | Self::JumpRight)
    }

    /// -1 left, +1 right, 0 none.
    pub fn horizontal(self) -> i32 {
        match self {
            Self::Left | Self::JumpLeft => -1,
            Self::Right | Self::JumpRight => 1,
            _ => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Facing {
    #[default]
    Right,
    Left,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    #[default]
    Playing,
    Dying,
    ScreenClear,
    GameOver,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarioState {
    pub x: Fix,
    pub y: Fix,
    /// Horizontal air speed, 0.5 px per frame as 128 in 8.8.
    pub vx: Fix,
    /// Upward launch speed, 328 in 8.8 at takeoff.
    pub launch: Fix,
    pub facing: Facing,
    pub on_ladder: bool,
    #[serde(default)]
    pub on_lift: bool,
    pub jumping: bool,
    pub jump_frames: u16,
    pub past_apex: bool,
    pub fell: bool,
    pub landing: u8,
    pub alive: bool,
    pub hammer: bool,
    pub jump_held: bool,
    pub walk_phase: u8,
    pub climb_phase: u8,
    pub takeoff_y: Fix,
    /// First horizontal moves after leaving a ladder move every frame.
    #[serde(default)]
    pub ladder_exit_boost: u8,
    #[serde(default)]
    pub jump_scored: bool,
}

impl MarioState {
    pub fn at(x_px: i16, y_px: i16) -> Self {
        Self {
            x: fx_px(x_px as i32),
            y: fx_px(y_px as i32),
            vx: 0,
            launch: 0,
            facing: Facing::Right,
            on_ladder: false,
            on_lift: false,
            jumping: false,
            jump_frames: 0,
            past_apex: false,
            fell: false,
            landing: 0,
            alive: true,
            hammer: false,
            jump_held: false,
            walk_phase: 1,
            climb_phase: 0,
            takeoff_y: fx_px(y_px as i32),
            ladder_exit_boost: 0,
            jump_scored: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct State {
    pub schema: u32,
    pub frame: u64,
    pub phase: Phase,
    pub level: u8,
    pub screen: ScreenKind,
    pub screen_position: u8,
    pub score: u32,
    pub lives: u8,
    pub bonus_start: u16,
    pub bonus_left: u16,
    pub difficulty: u8,
    pub mario: MarioState,
    pub rng: RngState,
    pub collected: Vec<bool>,
    pub extra_life_awarded: bool,
    pub death_timer: u16,
    pub done: bool,
    #[serde(default)]
    pub latched_action: Action,
    #[serde(default)]
    pub barrels: Vec<BarrelState>,
    #[serde(default)]
    pub oil_lit: bool,
    #[serde(default)]
    pub throw_wanted: bool,
    #[serde(default)]
    pub throwing: bool,
    #[serde(default)]
    pub next_barrel: u8,
    #[serde(default)]
    pub blue_bonus: u8,
    #[serde(default)]
    pub fireballs: Vec<FireballState>,
    #[serde(default)]
    pub hammers: Vec<HammerState>,
    #[serde(default)]
    pub rivets_left: u8,
    #[serde(default)]
    pub rivet_present: Vec<bool>,
    #[serde(default)]
    pub bonus_timer: u8,
    #[serde(default)]
    pub fire_counter: u8,
    #[serde(default)]
    pub difficulty_counter: u8,
    #[serde(default)]
    pub spawn_pending: bool,
    #[serde(default)]
    pub freeze_timer: u16,
    #[serde(default)]
    pub hammer_timer: u16,
    #[serde(default)]
    pub pending_rivet_score: u32,
    #[serde(default)]
    pub active_hammer: Option<usize>,
    #[serde(default)]
    pub rivet_items: Vec<bool>,
    #[serde(default)]
    pub belt_way: u8,
    #[serde(default)]
    pub belt_count: u8,
    #[serde(default)]
    pub middle_belt_way: u8,
    #[serde(default)]
    pub middle_belt_count: u8,
    #[serde(default)]
    pub side_ladders: Vec<SideLadderState>,
    #[serde(default)]
    pub pies: Vec<PieState>,
    #[serde(default)]
    pub pie_flag: u8,
    #[serde(default)]
    pub pie_timer: u8,
    #[serde(default)]
    pub conveyor_fire_count: u8,
    #[serde(default)]
    pub conveyor_item: bool,
    #[serde(default)]
    pub wave_clock: u16,
    #[serde(default)]
    pub conveyor_extra_spawned: bool,
    #[serde(default)]
    pub lifts: Vec<LiftState>,
    #[serde(default)]
    pub springs: Vec<SpringState>,
    #[serde(default)]
    pub lift_timer: u8,
    #[serde(default)]
    pub spring_flag: u8,
    #[serde(default)]
    pub spring_slot: u8,
    #[serde(default)]
    pub elevator_fall_pending: bool,
    /// Step code while `Phase::ScreenClear`: 22 clear celebration, 8 next screen,
    /// 10 loading, 11 ready.
    #[serde(default)]
    pub transition_step: u8,
    #[serde(default)]
    pub clear_stage: u8,
    #[serde(default)]
    pub clear_timer: u8,
    #[serde(default)]
    pub clear_countdown: u16,
    #[serde(default)]
    pub transition_reset: u8,
    #[serde(default)]
    pub screen_pointer: u16,
    #[serde(default)]
    pub height: u8,
    #[serde(default)]
    pub bonus_timeout_active: u8,
    #[serde(default)]
    pub bonus_timeout_timer: u8,
    #[serde(default)]
    pub timeout_death: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Event {
    Jumped,
    Landed,
    LifeLost,
    Respawned,
    ExtraLife,
    Scored { item: u16, points: u32 },
    ScreenCleared,
    GameOver,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
