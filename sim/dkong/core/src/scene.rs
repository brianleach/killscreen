use serde::{Deserialize, Serialize};

use crate::barrel::BarrelScene;
use crate::rng::RngState;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScreenKind {
    Synthetic,
    Barrels,
    Conveyors,
    Elevators,
    Rivets,
}

impl ScreenKind {
    pub fn id(self) -> u8 {
        match self {
            Self::Synthetic => 0,
            Self::Barrels => 1,
            Self::Conveyors => 2,
            Self::Elevators => 3,
            Self::Rivets => 4,
        }
    }

    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::Synthetic),
            1 => Some(Self::Barrels),
            2 => Some(Self::Conveyors),
            3 => Some(Self::Elevators),
            4 => Some(Self::Rivets),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Point {
    pub x: i16,
    pub y: i16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Platform {
    pub x0: i16,
    pub y0: i16,
    pub x1: i16,
    pub y1: i16,
}

impl Platform {
    /// Surface height in whole pixels at `x`, if `x` is on the platform.
    pub fn y_at(&self, x: i32) -> Option<i32> {
        let x0 = self.x0 as i32;
        let x1 = self.x1 as i32;
        if x < x0 || x > x1 {
            return None;
        }
        if x0 == x1 {
            return Some(self.y0 as i32);
        }
        let y0 = self.y0 as i32;
        let y1 = self.y1 as i32;
        let num = (y1 - y0) * (x - x0);
        let den = x1 - x0;
        let dy = if num >= 0 {
            (num + den / 2) / den
        } else {
            -((-num + den / 2) / den)
        };
        Some(y0 + dy)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ladder {
    pub x: i16,
    pub bottom_y: i16,
    pub top_y: i16,
    #[serde(default)]
    pub broken: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemKind {
    Hazard,
    Collectible,
    Goal,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Item {
    pub id: u16,
    pub x: i16,
    pub y: i16,
    pub w: i16,
    pub h: i16,
    pub kind: ItemKind,
    #[serde(default)]
    pub points: u32,
}

/// Motion tables the game keeps in its ROM. This crate ships none: the scene carries them,
/// read at run time from the user's own ROM (`killscreen.dkong_rom`) or made up for a test.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotionTables {
    /// A spring's change of y on each frame of a bounce.
    pub spring_arc: [i8; 24],
    /// A fireball's y above its floor, by bob phase.
    pub fireball_bob: [i8; 18],
    /// A fireball's y on each frame of its jump out of the conveyor screen's drum.
    pub fireball_emerge: [u8; 23],
    /// Where the six lifts start, as x and y.
    pub lift_starts: [(i16, i16); 6],
}

fn default_fall_death_px() -> i16 {
    15
}

fn default_extra_life_score() -> u32 {
    7000
}

/// A scene is runtime data: functional geometry only, never committed for the real game.
/// Tests construct small made-up scenes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scene {
    pub name: String,
    pub screen: ScreenKind,
    pub level: u8,
    pub screen_position: u8,
    pub initial_lives: u8,
    pub bonus_start_hundreds: u16,
    pub world_left: i16,
    pub world_right: i16,
    pub world_top: i16,
    pub world_bottom: i16,
    pub spawn: Point,
    pub platforms: Vec<Platform>,
    pub ladders: Vec<Ladder>,
    #[serde(default)]
    pub items: Vec<Item>,
    #[serde(default)]
    pub difficulty: u8,
    #[serde(default = "default_fall_death_px")]
    pub fall_death_px: i16,
    #[serde(default = "default_extra_life_score")]
    pub extra_life_score: u32,
    #[serde(default)]
    pub rng: RngState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub barrel: Option<BarrelScene>,
    pub tables: MotionTables,
}

impl Scene {
    pub fn from_json(json: &str) -> Result<Self, String> {
        let scene: Self = serde_json::from_str(json).map_err(|e| e.to_string())?;
        scene.validate()?;
        Ok(scene)
    }

    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|e| e.to_string())
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() {
            return Err("scene name must not be empty".into());
        }
        if self.level == 0 {
            return Err("scene level must be >= 1".into());
        }
        if self.initial_lives == 0 {
            return Err("scene initial_lives must be >= 1".into());
        }
        if self.world_left >= self.world_right {
            return Err("world_left must be less than world_right".into());
        }
        if self.world_top >= self.world_bottom {
            return Err("world_top must be less than world_bottom".into());
        }
        if self.fall_death_px <= 0 {
            return Err("fall_death_px must be > 0".into());
        }
        if self.platforms.is_empty() {
            return Err("scene needs at least one platform".into());
        }
        for (index, platform) in self.platforms.iter().enumerate() {
            if platform.x0 >= platform.x1 {
                return Err(format!("platform {index} needs x0 < x1"));
            }
            if platform.x0 < self.world_left || platform.x1 > self.world_right {
                return Err(format!("platform {index} lies outside the world bounds"));
            }
        }
        for (index, ladder) in self.ladders.iter().enumerate() {
            if ladder.top_y >= ladder.bottom_y {
                return Err(format!("ladder {index} needs top_y < bottom_y"));
            }
            if ladder.x < self.world_left || ladder.x > self.world_right {
                return Err(format!("ladder {index} lies outside the world bounds"));
            }
        }
        let mut ids = std::collections::BTreeSet::new();
        for item in &self.items {
            if !ids.insert(item.id) {
                return Err(format!("duplicate item id {}", item.id));
            }
            if item.w <= 0 || item.h <= 0 {
                return Err(format!("item {} needs positive width and height", item.id));
            }
        }
        let spawn_x = self.spawn.x as i32;
        let spawn_y = self.spawn.y as i32;
        if spawn_x < self.world_left as i32
            || spawn_x > self.world_right as i32
            || spawn_y < self.world_top as i32
            || spawn_y > self.world_bottom as i32
        {
            return Err("spawn lies outside the world bounds".into());
        }
        let on_platform = self
            .platforms
            .iter()
            .any(|p| p.y_at(spawn_x).is_some_and(|y| (y - spawn_y).abs() <= 1));
        if !on_platform {
            return Err("spawn must stand on a platform".into());
        }
        Ok(())
    }

    /// The platform surface at or just below `from_y` for a character at `x`.
    pub fn platform_below(&self, x_px: i32, from_y_px: i32, max_drop: i32) -> Option<(i32, usize)> {
        let mut best: Option<(i32, usize)> = None;
        for (index, platform) in self.platforms.iter().enumerate() {
            let Some(y) = platform.y_at(x_px) else {
                continue;
            };
            if y < from_y_px - 1 || y > from_y_px + max_drop {
                continue;
            }
            if best.is_none_or(|(best_y, _)| y < best_y) {
                best = Some((y, index));
            }
        }
        best
    }

    /// A platform crossed between two heights while moving downward. The game waits until
    /// the mover is strictly past the surface before the probe snaps Mario onto it.
    pub fn landing_platform(
        &self,
        x_px: i32,
        old_y_px: i32,
        new_y_px: i32,
    ) -> Option<(i32, usize)> {
        if new_y_px <= old_y_px {
            return None;
        }
        let mut best: Option<(i32, usize)> = None;
        for (index, platform) in self.platforms.iter().enumerate() {
            let Some(y) = platform.y_at(x_px) else {
                continue;
            };
            if y < old_y_px || y >= new_y_px {
                continue;
            }
            if best.is_none_or(|(best_y, _)| y < best_y) {
                best = Some((y, index));
            }
        }
        best
    }
}
