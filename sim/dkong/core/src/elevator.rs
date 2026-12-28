use serde::{Deserialize, Serialize};

/// The elevator screen's fixed lift columns and heights, measured from the game's RAM.
pub const LIFT_UP_X: i32 = 55;
pub const LIFT_DOWN_X: i32 = 119;
pub const LIFT_TOP: i32 = 12;
/// A lift holds Mario while his fixed-point x is within this half-open span around its middle.
pub const LIFT_X_MIN: i32 = -11 * 256 - 128;
pub const LIFT_X_MAX: i32 = 11 * 256 + 128;
/// Landing window: lift_y_fixed - new_y_fixed is in [7.5, 10] pixels.
pub const LIFT_LAND_MIN: i32 = 7 * 256 + 128;
pub const LIFT_LAND_MAX: i32 = 10 * 256;

pub const SPRING_TABLE_LOW: u8 = 0xAA;
pub const SPRING_BOUNCE: [i8; 24] = [
    -3, -3, -3, -2, -2, -2, -2, -1, -1, 0, -1, 0, 0, 1, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3,
];
pub const SPRING_TOP: i32 = 80;
pub const SPRING_DROP_FROM: i32 = 183;
pub const SPRING_END: i32 = 246;
pub const SPRING_HIT_X: i32 = 5;
pub const SPRING_HIT_Y: i32 = 7;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiftState {
    pub status: u8,
    pub x: i16,
    pub y: i16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpringState {
    pub status: u8,
    pub x: i16,
    pub y: i16,
    pub arc: u8,
}

impl LiftState {
    pub fn new(status: u8, x: i32, y: i32) -> Self {
        Self {
            status,
            x: x as i16,
            y: y as i16,
        }
    }
}

pub fn elevator_bonus_reload(level: u8) -> u8 {
    match level {
        2 => 100,
        3 => 80,
        _ => 60,
    }
}

pub fn elevator_fireball_active(difficulty: u8, frame_clock: u8) -> bool {
    match difficulty {
        1 => matches!(frame_clock & 7, 1 | 3 | 5 | 7),
        2 => (frame_clock & 7) <= 4,
        3 | 4 => (frame_clock & 3) != 3,
        _ => (frame_clock & 7) != 7,
    }
}

/// Fireball floor bounds per slot: name, base y, low x, high x.
pub const FIRE0_FLOORS: [(&str, i32, i32, i32); 2] = [("C1", 128, 72, 103), ("C0", 200, 80, 103)];
pub const FIRE1_FLOORS: [(&str, i32, i32, i32); 3] = [
    ("R8", 96, 224, 239),
    ("R7", 136, 200, 239),
    ("R6", 168, 200, 215),
];

/// Ladder x, floor at foot, floor at top.
pub const FIRE0_LADDERS: [(i32, &str, &str); 2] = [(83, "C0", "C1"), (99, "C0", "C1")];
pub const FIRE1_LADDERS: [(i32, &str, &str); 2] = [(227, "R7", "R8"), (203, "R6", "R7")];

pub fn fire_floors(slot: usize) -> &'static [(&'static str, i32, i32, i32)] {
    if slot == 0 {
        &FIRE0_FLOORS
    } else {
        &FIRE1_FLOORS
    }
}

pub fn fire_ladders(slot: usize) -> &'static [(i32, &'static str, &'static str)] {
    if slot == 0 {
        &FIRE0_LADDERS
    } else {
        &FIRE1_LADDERS
    }
}

pub fn fire_floor_index(slot: usize, base: i32) -> usize {
    fire_floors(slot)
        .iter()
        .position(|&(_, y, _, _)| y == base)
        .unwrap_or(0)
}

pub fn fire_ladder_for(
    slot: usize,
    floor_name: &str,
    x: i32,
    up: bool,
) -> Option<(i32, &'static str, &'static str)> {
    for &(lx, foot, top) in fire_ladders(slot).iter() {
        if lx == x {
            if up && foot == floor_name {
                return Some((lx, foot, top));
            }
            if !up && top == floor_name {
                return Some((lx, foot, top));
            }
        }
    }
    None
}
