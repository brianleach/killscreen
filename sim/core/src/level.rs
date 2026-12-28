use serde::{Deserialize, Serialize};

/// Difficulty parameters for one displayed level.
///
/// Provenance: the numbers are functional game rules gathered from public descriptions
/// of the arcade game (level speed table, frightened durations, scatter/chase wave
/// lengths, Cruise Elroy thresholds and ghost-house dot limits) and checked against
/// black-box observations of live play. They are written here in this crate's own
/// compact form; no ROM bytes, disassembly text, or copied data tables are used.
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
    /// Pac-Man's speed percent while ghosts are frightened (0 when unused).
    #[serde(default)]
    pub pacman_fright_speed: u8,
    /// Ghost speed percent while frightened.
    #[serde(default)]
    pub ghost_fright_speed: u8,
    /// Bonus fruit points for this level.
    #[serde(default)]
    pub fruit_value: u16,
}

impl LevelParams {
    /// `display_level` is 1..=256. The game's difficulty table stops at level 21;
    /// levels 21 and above share the last row.
    pub fn for_pacman(display_level: u8) -> Self {
        let raw = display_level.saturating_sub(1).min(20) as usize;
        // Speed rows, indexed by raw level 0..=20. Each row is:
        // Pac-Man, ghost, tunnel, Elroy 1, Elroy 2, Elroy 1 dots, Elroy 2 dots.
        const SPEED_ROWS: [(u8, u8, u8, u8, u8, u16, u16); 21] = [
            (80, 75, 40, 80, 85, 20, 10),
            (90, 85, 45, 90, 95, 30, 15),
            (90, 85, 45, 90, 95, 40, 20),
            (90, 85, 45, 90, 95, 40, 20),
            (100, 95, 50, 100, 105, 40, 20),
            (100, 95, 50, 100, 105, 50, 25),
            (100, 95, 50, 100, 105, 50, 25),
            (100, 95, 50, 100, 105, 50, 25),
            (100, 95, 50, 100, 105, 60, 30),
            (100, 95, 50, 100, 105, 60, 30),
            (100, 95, 50, 100, 105, 60, 30),
            (100, 95, 50, 100, 105, 80, 40),
            (100, 95, 50, 100, 105, 80, 40),
            (100, 95, 50, 100, 105, 80, 40),
            (100, 95, 50, 100, 105, 100, 50),
            (100, 95, 50, 100, 105, 100, 50),
            (100, 95, 50, 100, 105, 100, 50),
            (100, 95, 50, 100, 105, 100, 50),
            (100, 95, 50, 100, 105, 120, 60),
            (100, 95, 50, 100, 105, 120, 60),
            (90, 95, 50, 100, 105, 120, 60),
        ];
        let (
            pacman_speed,
            ghost_speed,
            tunnel_speed,
            elroy1_speed,
            elroy2_speed,
            elroy1_dots,
            elroy2_dots,
        ) = SPEED_ROWS[raw];

        // Frightened duration in seconds by raw level; 0 means no blue time.
        const FRIGHT_SECS: [u16; 19] = [6, 5, 4, 3, 2, 5, 2, 2, 1, 5, 2, 1, 1, 3, 1, 1, 0, 1, 0];
        let fright_secs = if raw < FRIGHT_SECS.len() {
            FRIGHT_SECS[raw]
        } else {
            0
        };

        // Pac-Man and ghost speed while frightened, by level band.
        let (pacman_fright_speed, ghost_fright_speed) = match raw {
            0 => (90, 50),
            1..=3 => (95, 55),
            4..=19 => (100, 60),
            _ => (0, 0),
        };

        // Scatter/chase wave lengths (frames), starting with scatter. The final
        // short wave exists to force a reversal; chase then lasts indefinitely.
        let mode_phases = match raw {
            0 => vec![420, 1200, 420, 1200, 300, 1200, 300],
            1..=3 => vec![420, 1200, 420, 1200, 300, 61980, 1],
            _ => vec![300, 1200, 300, 1200, 300, 62220, 1],
        };

        // Personal dot limits for the ghosts in the house.
        let (inky_dot_limit, clyde_dot_limit) = match raw {
            0 => (30, 60),
            1 => (0, 50),
            _ => (0, 0),
        };
        let home_timer_frames = if raw < 4 { 240 } else { 180 };
        let fruit_value = match raw {
            0 => 100,
            1 => 300,
            2 | 3 => 500,
            4 | 5 => 700,
            6 | 7 => 1000,
            8 | 9 => 2000,
            10 | 11 => 3000,
            _ => 5000,
        };

        Self {
            pacman_speed,
            ghost_speed,
            tunnel_speed,
            elroy1_speed,
            elroy2_speed,
            elroy1_dots,
            elroy2_dots,
            fright_frames: fright_secs * 60,
            mode_phases,
            pinky_dot_limit: 0,
            inky_dot_limit,
            clyde_dot_limit,
            global_pinky_dots: 7,
            global_inky_dots: 17,
            global_clyde_dots: 32,
            home_timer_frames,
            pacman_fright_speed,
            ghost_fright_speed,
            fruit_value,
        }
    }

    /// Current scatter/chase phase and the index of the active finite wave
    /// (the wave after the last entry is chase forever).
    pub fn phase_at(&self, mode_timer: u32) -> (crate::state::ModePhase, usize) {
        let mut end = 0u32;
        for (index, duration) in self.mode_phases.iter().enumerate() {
            end = end.saturating_add(*duration);
            if mode_timer < end {
                let phase = if index % 2 == 0 {
                    crate::state::ModePhase::Scatter
                } else {
                    crate::state::ModePhase::Chase
                };
                return (phase, index);
            }
        }
        (crate::state::ModePhase::Chase, self.mode_phases.len())
    }
}
