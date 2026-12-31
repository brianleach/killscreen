//! The fixed pyramid: 28 cubes, the four hops, discs and colour rules.

use serde::{Deserialize, Serialize};

pub const ROWS: u8 = 7;
pub const CUBES: usize = 28;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CubeMove {
    UpRight,
    DownRight,
    DownLeft,
    UpLeft,
}

impl CubeMove {
    pub const ALL: [CubeMove; 4] = [
        CubeMove::UpRight,
        CubeMove::DownRight,
        CubeMove::DownLeft,
        CubeMove::UpLeft,
    ];

    pub fn delta(self) -> (i8, i8) {
        match self {
            CubeMove::UpRight => (-1, -1),
            CubeMove::DownRight => (1, 0),
            CubeMove::DownLeft => (1, 1),
            CubeMove::UpLeft => (-1, 0),
        }
    }

    pub fn action(self) -> crate::Action {
        match self {
            CubeMove::UpRight => crate::Action::UpRight,
            CubeMove::DownRight => crate::Action::DownRight,
            CubeMove::DownLeft => crate::Action::DownLeft,
            CubeMove::UpLeft => crate::Action::UpLeft,
        }
    }

    pub fn from_action(action: crate::Action) -> Option<Self> {
        match action {
            crate::Action::UpRight => Some(CubeMove::UpRight),
            crate::Action::DownRight => Some(CubeMove::DownRight),
            crate::Action::DownLeft => Some(CubeMove::DownLeft),
            crate::Action::UpLeft => Some(CubeMove::UpLeft),
            crate::Action::Noop => None,
        }
    }
}

pub fn cube_index(row: i8, col: i8) -> Option<usize> {
    if row < 1 || row > ROWS as i8 || col < 1 || col > row {
        return None;
    }
    let r = row as usize;
    Some(r * (r - 1) / 2 + col as usize - 1)
}

pub fn cube_rc(index: usize) -> (i8, i8) {
    let mut row = 1u8;
    while (row as usize) * (row as usize + 1) / 2 <= index {
        row += 1;
    }
    let start = (row as usize - 1) * (row as usize) / 2;
    (row as i8, (index - start + 1) as i8)
}

pub fn step_cube(row: i8, col: i8, mv: CubeMove) -> (i8, i8) {
    let (dr, dc) = mv.delta();
    (row + dr, col + dc)
}

/// The disc reached by a hop off an edge, if any: side (0 right, 1 left) and row slot 0..7.
pub fn disc_slot(row: i8, col: i8, mv: CubeMove) -> Option<(usize, usize)> {
    match mv {
        CubeMove::UpRight if col == 1 => Some((0, (row - 1) as usize)),
        CubeMove::UpLeft if col == row => Some((1, (row - 1) as usize)),
        _ => None,
    }
}

pub const START: u8 = 0;
pub const BETWEEN: u8 = 1;
pub const TARGET: u8 = 2;

/// Next colour part after a landing, by level group (levels 0-3, 4-7, ..., 32+).
pub fn next_part(group: usize, part: u8) -> u8 {
    const RULES: [[u8; 3]; 5] = [
        [TARGET, TARGET, TARGET],
        [BETWEEN, TARGET, TARGET],
        [TARGET, TARGET, START],
        [BETWEEN, TARGET, BETWEEN],
        [BETWEEN, TARGET, START],
    ];
    RULES[group.min(RULES.len() - 1)][part.min(2) as usize]
}

pub fn level_group(level: u8) -> usize {
    (level / 4) as usize
}

pub fn part_of(color: u8, start: u8, other: u8, target: u8) -> u8 {
    if color == target {
        TARGET
    } else if color == start {
        START
    } else if color == other {
        BETWEEN
    } else {
        START
    }
}

pub fn color_of(part: u8, start: u8, other: u8, target: u8) -> u8 {
    match part {
        TARGET => target,
        BETWEEN => other,
        _ => start,
    }
}

/// Landings still needed for a cube with this part.
pub fn landings_needed(group: usize, part: u8) -> u8 {
    if part == TARGET {
        0
    } else if part == START && next_part(group, START) == TARGET {
        1
    } else {
        2
    }
}

/// Exact 8.8 fixed-point hop deltas measured from the game: 25 air frames.
pub fn hop_dx(mv: CubeMove) -> i32 {
    match mv {
        CubeMove::DownLeft | CubeMove::UpLeft => -162,
        CubeMove::DownRight | CubeMove::UpRight => 162,
    }
}

pub fn hop_dy(mv: CubeMove, frame: usize) -> i32 {
    let down = 320 - 47 * frame as i32;
    match mv {
        CubeMove::DownRight | CubeMove::DownLeft => down,
        CubeMove::UpRight | CubeMove::UpLeft => -(320 - 47 * (24 - frame) as i32),
    }
}
