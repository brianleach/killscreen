use serde::{Deserialize, Serialize};

use crate::scene::Platform;
use crate::state::Fix;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BarrelGirder {
    pub segments: Vec<Platform>,
}

impl BarrelGirder {
    pub fn surface_y(&self, x_px: i32) -> Option<i32> {
        self.segments.iter().find_map(|p| p.y_at(x_px))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BarrelScene {
    /// Girders bottom first.
    pub girders: Vec<BarrelGirder>,
    pub goal_y: i16,
}

impl BarrelScene {
    pub fn surface_y(&self, girder: usize, x_px: i32) -> Option<i32> {
        self.girders.get(girder)?.surface_y(x_px)
    }

    /// The girder whose surface at `x` is closest to `surface`.
    pub fn girder_for_surface(&self, x_px: i32, surface: i32) -> Option<usize> {
        let mut best: Option<(i32, usize)> = None;
        for (index, girder) in self.girders.iter().enumerate() {
            let Some(y) = girder.surface_y(x_px) else {
                continue;
            };
            let d = (y - surface).abs();
            if best.is_none_or(|(best_d, _)| d < best_d) {
                best = Some((d, index));
            }
        }
        best.map(|(_, index)| index)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BarrelState {
    /// 0 free, 1 active, 2 being thrown.
    pub status: u8,
    pub wild: bool,
    /// Bit 0 down a ladder, bit 1 rolling right, bit 2 rolling left, bit 3 off a girder end.
    pub motion: u8,
    pub x: Fix,
    pub y: Fix,
    /// Signed horizontal speed in 8.8 fixed point.
    pub speed: Fix,
    /// Vertical launch speed in 8.8 fixed point.
    pub launch: Fix,
    pub air: u8,
    pub foot: u8,
    pub last_girder_y: u8,
    /// Frames left in the throw animation while status is 2.
    pub throw_timer: u8,
    pub throw_wild: bool,
    /// End-of-girder / bottom bounce stage (0 none, 1 end drift, 2 first bounce, 3 second bounce, 4 bottom bounce 1, 5 bottom bounce 2, 6 outward bounce).
    pub bounce_stage: u8,
    /// Surface y of the girder a barrel just rolled off.
    #[serde(default)]
    pub end_surface: i16,
}

impl BarrelState {
    pub fn speed_parts(&self) -> (u8, u8) {
        let sp = ((self.speed >> 8) & 0xFF) as u8;
        let spp = (self.speed & 0xFF) as u8;
        (sp, spp)
    }
}
