use serde::{Deserialize, Serialize};

/// Fixed screen layout measured from the game's own RAM and play.
pub const FLOOR_Y: [i32; 5] = [240, 200, 160, 120, 80];
pub const FLOOR_X: [(i32, i32); 5] = [(21, 234), (21, 234), (28, 226), (36, 218), (44, 210)];
pub const RIVET_X: [i32; 2] = [75, 179];
pub const HAMMER_POS: [(i32, i32); 2] = [(27, 140), (124, 100)];
pub const KONG_X: (i32, i32) = (104, 152);
pub const FIRE_X: [(i32, i32); 5] = [(16, 239), (24, 231), (32, 223), (40, 215), (48, 207)];
pub const GAP_LEFT: i32 = 4;
pub const GAP_RIGHT: i32 = 5;
pub const SPAWN_LEFT_X: [i32; 4] = [18, 27, 35, 43];
pub const SPAWN_RIGHT_X: [i32; 4] = [238, 230, 219, 214];
pub const HAMMER_TICKS: u16 = 512;
pub const HAMMER_SMASH_FREEZE: u16 = 72;
pub const HAMMER_HIT_DX: i32 = 9;
pub const HAMMER_HIT_DY: i32 = 5;
pub const FIRE_HIT_X: i32 = 8;
pub const FIRE_HIT_Y: i32 = 7;
pub const BOUNCE_TABLE: [i8; 18] = [
    -1, 0, -1, -1, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -1, -1, 0,
];
pub const PICK_EVERY: u8 = 42;

pub fn ladders(floor: usize) -> &'static [i32] {
    match floor {
        0 => &[27, 123, 227],
        1 => &[35, 91, 163, 219],
        2 => &[43, 123, 211],
        3 => &[51, 83, 171, 203],
        _ => &[],
    }
}

pub fn floor_at_y(y: i32) -> usize {
    for floor in (0..FLOOR_Y.len()).rev() {
        if FLOOR_Y[floor] >= y - 1 {
            return floor;
        }
    }
    0
}

pub fn floor_index(y: i32) -> Option<usize> {
    FLOOR_Y.iter().position(|&fy| fy == y)
}

pub fn rivet_bit(floor: usize, index: usize) -> usize {
    2 * (4 - floor) + index
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FireballState {
    pub status: u8,
    pub x: i16,
    pub y: i16,
    pub way: u8,
    pub base: i16,
    pub wait: u8,
    pub frozen: u8,
    pub end: u8,
    pub bob: u8,
    pub climb: u8,
    pub anim: u8,
    #[serde(default)]
    pub emerging: bool,
    #[serde(default)]
    pub emerge_step: u8,
    #[serde(default)]
    pub mark: u8,
    #[serde(default)]
    pub ladder_top: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HammerState {
    pub there: bool,
    pub used: bool,
    pub x: i16,
    pub y: i16,
}

impl HammerState {
    pub fn new(x: i32, y: i32) -> Self {
        Self {
            there: true,
            used: false,
            x: x as i16,
            y: y as i16,
        }
    }
}

pub fn update_mask(difficulty: u8, frame_clock: u8) -> bool {
    let bit = frame_clock & 7;
    match difficulty.clamp(1, 5) {
        1 => matches!(bit, 1 | 3 | 5 | 7),
        2 => bit <= 4,
        3 | 4 => bit <= 5,
        _ => bit <= 6,
    }
}
