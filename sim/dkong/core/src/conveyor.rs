use serde::{Deserialize, Serialize};

pub const FLOOR_X: [(i32, i32); 5] = [(21, 234), (21, 234), (28, 226), (36, 218), (44, 210)];

// Conveyor screen geometry, measured from the game's RAM and play.
pub const CONVEYOR_FLOORS: [(&str, i32, i32, i32); 8] = [
    ("F0", 240, 21, 234),
    ("F1", 200, 21, 234),
    ("F2a", 160, 21, 67),
    ("F2b", 160, 76, 171),
    ("F2c", 160, 180, 234),
    ("F3a", 120, 22, 112),
    ("F3b", 120, 141, 233),
    ("TOP", 80, 22, 233),
];

// x, floor at foot, floor at top
pub const CONVEYOR_LADDERS: [(i32, &str, &str); 12] = [
    (43, "F0", "F1"),
    (99, "F0", "F1"),
    (155, "F0", "F1"),
    (211, "F0", "F1"),
    (83, "F1", "F2b"),
    (163, "F1", "F2b"),
    (43, "F2a", "F3a"),
    (99, "F2b", "F3a"),
    (155, "F2b", "F3b"),
    (211, "F2c", "F3b"),
    (35, "F3a", "TOP"),
    (219, "F3b", "TOP"),
];

pub const SIDE_LADDER_X: [i32; 2] = [35, 219];

// Fireball floor bounds: name, y, low x, high x.
pub const FIRE_FLOORS: [(&str, i32, i32, i32); 8] = [
    ("F0", 240, 16, 239),
    ("F1", 200, 16, 239),
    ("F2a", 160, 24, 63),
    ("F2b", 160, 80, 167),
    ("F2c", 160, 184, 231),
    ("F3a", 120, 15, 119),
    ("F3b", 120, 136, 240),
    ("TOP", 80, 16, 239),
];

pub const EMERGE_Y: [i32; 24] = [
    128, 123, 120, 118, 116, 115, 114, 113, 112, 112, 111, 111, 111, 112, 112, 113, 114, 115, 116,
    117, 118, 119, 120, 120,
];

pub const PIE_TIMER_RELOAD: u8 = 124;
pub const PIE_REACH_X: i32 = 12;
pub const PIE_REACH_ABOVE: i32 = 8;
pub const PIE_REACH_BELOW: i32 = 8;
pub const FIRE_REACH_X: i32 = 7;
pub const FIRE_REACH_ABOVE: i32 = 7;
pub const FIRE_REACH_BELOW: i32 = 9;
pub const PIE_LIMIT: u8 = 96;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SideLadderState {
    pub phase: u8,
    pub count: u8,
    pub x: i16,
    pub y: i16,
    #[serde(default)]
    pub anim: u8,
    #[serde(default)]
    pub timer: u8,
    #[serde(default)]
    pub fresh: bool,
}

impl SideLadderState {
    pub fn new(x: i32, count: u8) -> Self {
        Self {
            phase: 0,
            count,
            x: x as i16,
            y: 104,
            anim: 1,
            timer: 0,
            fresh: false,
        }
    }

    pub fn ready(&self) -> bool {
        self.phase == 0 && !self.fresh
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PieState {
    pub status: u8,
    pub x: i16,
    pub y: i16,
}

pub fn conveyor_floor_at(x: i32, y: i32) -> Option<&'static str> {
    for &(name, fy, low, high) in CONVEYOR_FLOORS.iter() {
        if fy == y && x >= low && x <= high {
            return Some(name);
        }
    }
    None
}

pub fn fire_floor_at(x: i32, y: i32) -> usize {
    let mut best = 0usize;
    let mut best_dist = i32::MAX;
    for (index, &(_name, fy, low, high)) in FIRE_FLOORS.iter().enumerate() {
        let out = if x < low {
            low - x
        } else if x > high {
            x - high
        } else {
            0
        };
        let dist = (fy - y).abs() + out;
        if dist < best_dist {
            best_dist = dist;
            best = index;
        }
    }
    best
}

pub fn fire_floor_name_index(name: &str) -> usize {
    FIRE_FLOORS
        .iter()
        .position(|&(n, _, _, _)| n == name)
        .unwrap_or(0)
}

pub fn fire_ladder_for_floor(
    floor_name: &str,
    x: i32,
    up: bool,
) -> Option<(i32, &'static str, &'static str)> {
    for &(lx, foot, top) in CONVEYOR_LADDERS.iter() {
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

pub fn mario_fire_floor_y(mario_y: i32) -> i32 {
    for fy in [80, 120, 160, 200, 240] {
        if fy >= mario_y - 1 {
            return fy;
        }
    }
    240
}

pub fn fireball_active(difficulty: u8, frame_clock: u8) -> bool {
    if difficulty >= 5 {
        (frame_clock & 7) != 7
    } else {
        (frame_clock & 3) != 3
    }
}

pub fn conveyor_belt_at(x: i32, y: i32, lower_way: u8) -> i32 {
    if y == 200 {
        if lower_way < 128 {
            1
        } else {
            -1
        }
    } else if y == 120 {
        if x <= 112 {
            1
        } else if x >= 141 {
            -1
        } else {
            0
        }
    } else if y == 80 {
        if (22..=233).contains(&x) {
            1
        } else {
            0
        }
    } else {
        0
    }
}
