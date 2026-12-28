use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tile {
    Wall,
    Floor,
    Dot,
    Energizer,
    Door,
    House,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tunnel {
    pub row: u16,
    pub left_col: u16,
    pub right_col: u16,
    pub offscreen_pixels: u16,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GhostHouse {
    pub door: [u16; 2],
    pub exit: [u16; 2],
    pub min: [u16; 2],
    pub max: [u16; 2],
}

/// A board is data, never ROM artwork. Real boards are loaded at runtime from the user's
/// MAME session; tests use small synthetic boards.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Board {
    pub width: u16,
    pub height: u16,
    /// Row-major: `tiles[row * width + col]`.
    pub tiles: Vec<Tile>,
    pub tile_x_offset: i16,
    pub tile_y_offset: i16,
    pub pacman_start: [u16; 2],
    pub ghost_starts: [[u16; 2]; 4],
    pub ghost_house: GhostHouse,
    pub tunnel: Option<Tunnel>,
    pub no_up_tiles: Vec<[u16; 2]>,
    pub scatter_targets: [[i16; 2]; 4],
    /// Optional runtime-only frightened-turn candidate table, indexed by the old
    /// 13-bit random value. Never committed; synthetic boards may supply a small
    /// made-up table for tests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub random_directions: Option<Vec<u8>>,
    /// Optional runtime-only tilemap used on the level-256 kill screen. Never
    /// committed; synthetic boards may supply their own made-up tiles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kill_screen_tiles: Option<Vec<Tile>>,
}

impl Board {
    pub fn from_json(json: &str) -> Result<Self, String> {
        serde_json::from_str(json).map_err(|e| e.to_string())
    }

    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|e| e.to_string())
    }

    pub fn tile(&self, col: u16, row: u16) -> Option<Tile> {
        if col < self.width && row < self.height {
            Some(self.tiles[row as usize * self.width as usize + col as usize])
        } else {
            None
        }
    }

    pub fn tile_at_pixel(&self, x: u16, y: u16) -> (i16, i16) {
        (
            (x >> 3) as i16 + self.tile_x_offset,
            (y >> 3) as i16 + self.tile_y_offset,
        )
    }

    pub fn pixel_at_tile(&self, col: u16, row: u16) -> (u16, u16) {
        (
            ((col as i16 - self.tile_x_offset) * 8 + 4) as u16,
            ((row as i16 - self.tile_y_offset) * 8 + 4) as u16,
        )
    }
}
