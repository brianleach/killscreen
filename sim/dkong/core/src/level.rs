use crate::scene::ScreenKind;

/// Starting bonus in hundreds. The 8-bit arithmetic wraps at level 22 to 4, then caps at
/// 80 for any value of 81 or more.
pub fn bonus_start_hundreds(level: u8) -> u16 {
    let value = level.wrapping_mul(10).wrapping_add(40);
    if value >= 81 { 80 } else { value as u16 }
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
