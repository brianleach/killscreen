use serde::{Deserialize, Serialize};

/// One enemy arrival entry in a round list. `kind` is the raw game byte; the decoded kind is
/// its masked form. `byte` is the entry's second byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Arrival {
    pub kind: u8,
    #[serde(default)]
    pub byte: u8,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoundData {
    pub color_start: u8,
    pub color_other: u8,
    pub color_target: u8,
    #[serde(default)]
    pub discs_right: [u16; 7],
    #[serde(default)]
    pub discs_left: [u16; 7],
    #[serde(default)]
    pub arrivals: Vec<Arrival>,
    #[serde(default = "default_spawn")]
    pub spawn_timer: u16,
    #[serde(default = "default_greens")]
    pub greens_left: u8,
}

fn default_spawn() -> u16 { 74 }
fn default_greens() -> u8 { 1 }

fn default_lives() -> u8 { 3 }
fn default_x() -> u16 { (125 << 8) | 255 }
fn default_y() -> u16 { (202 << 8) | 255 }

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scene {
    #[serde(default = "default_schema")]
    pub schema: u32,
    pub name: String,
    #[serde(default = "default_lives")]
    pub initial_lives: u8,
    #[serde(default)]
    pub start_level: u8,
    #[serde(default = "default_x")]
    pub start_x_fp: u16,
    #[serde(default = "default_y")]
    pub start_y_fp: u16,
    pub rounds: Vec<RoundData>,
    /// Runtime random-number sequence, one value per enemy arrival.
    #[serde(default)]
    pub rng_values: Vec<u16>,
}

fn default_schema() -> u32 { 1 }

impl Scene {
    pub fn from_json(text: &str) -> Result<Self, String> {
        serde_json::from_str(text).map_err(|e| e.to_string())
    }
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|e| e.to_string())
    }
    pub fn round(&self, level: u8) -> &RoundData {
        &self.rounds[level as usize % self.rounds.len()]
    }
}
