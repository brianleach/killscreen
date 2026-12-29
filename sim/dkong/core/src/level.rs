use crate::scene::ScreenKind;

/// Starting bonus in hundreds. The 8-bit arithmetic wraps at level 22 to 4, then caps at
/// 80 for any value of 81 or more.
pub fn bonus_start_hundreds(level: u8) -> u16 {
    let value = level.wrapping_mul(10).wrapping_add(40);
    if value >= 81 { 80 } else { value as u16 }
}

/// The timer reload in frames from the screen's starting bonus in hundreds.
pub fn bonus_timer_reload(level: u8) -> u8 {
    (220u16 - 2 * bonus_start_hundreds(level)) as u8
}

pub const SCREEN_LIST: u16 = 0x3A65;

/// The game's screen-list pointer for a level and position in that level's screen list.
pub fn screen_pointer(level: u8, position: u8) -> u16 {
    let upto = level.min(5);
    let mut offset = 0u16;
    for earlier in 1..upto {
        offset += screen_order(earlier).len() as u16;
    }
    SCREEN_LIST + offset + position as u16
}

/// Screens in one level, in order. Level 5's list repeats from level 5 on.
pub fn screen_order(level: u8) -> &'static [ScreenKind] {
    use ScreenKind::{Barrels, Conveyors, Elevators, Rivets};
    const LEVEL_1: &[ScreenKind] = &[Barrels, Rivets];
    const LEVEL_2: &[ScreenKind] = &[Barrels, Elevators, Rivets];
    const LEVEL_3: &[ScreenKind] = &[Barrels, Conveyors, Elevators, Rivets];
    const LEVEL_4: &[ScreenKind] = &[Barrels, Conveyors, Barrels, Elevators, Rivets];
    const LEVEL_5: &[ScreenKind] = &[
        Barrels, Conveyors, Barrels, Elevators, Barrels, Rivets,
    ];
    match level {
        1 => LEVEL_1,
        2 => LEVEL_2,
        3 => LEVEL_3,
        4 => LEVEL_4,
        _ => LEVEL_5,
    }
}
