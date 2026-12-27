use serde::{Deserialize, Serialize};

/// Difficulty parameters for one displayed level. Values are functional game rules gathered
/// from public descriptions and black-box observation of play, written fresh in this crate.
/// No ROM code, disassembly text, or ROM byte tables are copied here.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LevelParams {
    pub pacman_speed: u8,
    pub ghost_speed: u8,
    pub tunnel_speed: u8,
    pub elroy1_speed: u8,
    pub elroy2_speed: u8,
    pub elroy1_dots: u16,
    pub elroy2_dots: u16,
    /// Frames ghosts stay frightened; zero from level 19 on.
    pub fright_frames: u16,
    /// Finite scatter/chase phases in frames, starting with scatter.
    pub mode_phases: Vec<u32>,
    pub pinky_dot_limit: u16,
    pub inky_dot_limit: u16,
    pub clyde_dot_limit: u16,
    pub global_pinky_dots: u16,
    pub global_inky_dots: u16,
    pub global_clyde_dots: u16,
    pub home_timer_frames: u16,
}

impl LevelParams {
    /// `display_level` is 1..=256. The scaffold has the level-21 defaults; the core agent
    /// replaces this with the full table from the game's difficulty data.
    pub fn for_pacman(display_level: u8) -> Self {
        let _ = display_level;
        Self {
            pacman_speed: 90,
            ghost_speed: 95,
            tunnel_speed: 50,
            elroy1_speed: 100,
            elroy2_speed: 105,
            elroy1_dots: 120,
            elroy2_dots: 60,
            fright_frames: 0,
            mode_phases: vec![300, 1200, 300, 1200, 300, 62220, 1],
            pinky_dot_limit: 0,
            inky_dot_limit: 0,
            clyde_dot_limit: 0,
            global_pinky_dots: 7,
            global_inky_dots: 17,
            global_clyde_dots: 32,
            home_timer_frames: 180,
        }
    }
}
