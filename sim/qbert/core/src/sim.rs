use crate::pyramid::{
    color_of, cube_index, hop_dx, hop_dy, level_group, next_part, part_of, step_cube, CUBES,
    TARGET,
};
use crate::scene::Scene;
use crate::state::{
    Action, EnemyState, Hop, Phase, QbertState, State, StepResult, SCHEMA_VERSION,
};

#[derive(Clone, Debug)]
pub struct Sim {
    pub scene: Scene,
    pub state: State,
}

impl Sim {
    pub fn new(scene: Scene) -> Result<Self, String> {
        if scene.rounds.is_empty() {
            return Err("scene has no rounds".into());
        }
        let round = scene.round(scene.start_level).clone();
        let state = State {
            schema: SCHEMA_VERSION,
            frame: 0,
            phase: Phase::Playing,
            score: 0,
            lives: scene.initial_lives,
            level: scene.start_level,
            color_start: round.color_start,
            color_other: round.color_other,
            color_target: round.color_target,
            cubes: [round.color_start; CUBES],
            discs: crate::Discs {
                right: round.discs_right,
                left: round.discs_left,
            },
            qbert: QbertState {
                x_fp: scene.start_x_fp,
                y_fp: scene.start_y_fp,
                row: 1,
                col: 1,
                timer: 16,
                off: false,
                on_disc: false,
                intro: false,
                hop: None,
                pending: None,
            },
            enemies: [EnemyState::default(); 10],
            spawn_timer: round.spawn_timer,
            freeze_timer: 0,
            greens_left: round.greens_left,
            frozen: false,
            coily: 0,
            clear_timer: 0,
            clear_reset: 0,
            start_pause: 0,
            done: false,
        };
        Ok(Self { scene, state })
    }

    pub fn from_json(scene_json: &str, state_json: &str) -> Result<Self, String> {
        let scene = Scene::from_json(scene_json)?;
        let state: State = serde_json::from_str(state_json).map_err(|e| e.to_string())?;
        Ok(Self { scene, state })
    }

    pub fn to_state_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.state).map_err(|e| e.to_string())
    }

    pub fn set_scene(&mut self, scene: Scene) -> Result<(), String> {
        if scene.rounds.is_empty() {
            return Err("scene has no rounds".into());
        }
        self.scene = scene;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.state.frame = 0;
        self.state.phase = Phase::Playing;
        self.state.score = 0;
        self.state.lives = self.scene.initial_lives;
        self.state.level = self.scene.start_level;
        let round = self.scene.round(self.state.level).clone();
        self.state.color_start = round.color_start;
        self.state.color_other = round.color_other;
        self.state.color_target = round.color_target;
        self.state.cubes = [round.color_start; CUBES];
        self.state.discs = crate::Discs { right: round.discs_right, left: round.discs_left };
        self.state.qbert = QbertState {
            x_fp: self.scene.start_x_fp,
            y_fp: self.scene.start_y_fp,
            row: 1,
            col: 1,
            timer: 16,
            off: false,
            on_disc: false,
            intro: false,
            hop: None,
            pending: None,
        };
        self.state.enemies = [EnemyState::default(); 10];
        self.state.spawn_timer = round.spawn_timer;
        self.state.freeze_timer = 0;
        self.state.greens_left = round.greens_left;
        self.state.frozen = false;
        self.state.coily = 0;
        self.state.clear_timer = 0;
        self.state.clear_reset = 0;
        self.state.start_pause = 0;
        self.state.done = false;
    }

    pub fn step(&mut self, action: Action, frames: u8) -> StepResult {
        let mut events = Vec::new();
        for _ in 0..frames {
            let r = self.step_frame(action);
            events.extend(r.events);
            if r.done {
                return StepResult { events, done: true };
            }
        }
        StepResult { events, done: self.state.done }
    }

    pub fn step_frame(&mut self, action: Action) -> StepResult {
        let mut events = Vec::new();
        self.state.frame += 1;
        match self.state.phase {
            Phase::RoundClear => {
                self.step_round_clear(&mut events);
                return StepResult { events, done: self.state.done };
            }
            Phase::Dying => {
                self.step_dying(&mut events);
                return StepResult { events, done: self.state.done };
            }
            Phase::GameOver => return StepResult { events, done: true },
            Phase::Playing => {}
        }
        if self.state.start_pause > 0 {
            self.state.start_pause -= 1;
            return StepResult { events, done: self.state.done };
        }
        let q = &mut self.state.qbert;
        if q.hop.is_some() {
            let hop = q.hop.unwrap();
            if hop.moves < 25 {
                let mv = hop.mv.unwrap();
                let dx = hop_dx(mv);
                let dy = hop_dy(mv, hop.moves as usize);
                q.x_fp = (q.x_fp as i32 + dx) as u16;
                q.y_fp = (q.y_fp as i32 + dy) as u16;
                q.hop = Some(Hop { mv: Some(mv), moves: hop.moves + 1 });
            } else {
                q.hop = None;
                q.timer = 24;
                self.land(&mut events);
            }
        } else if let Some(mv) = self.state.qbert.pending.take() {
            self.start_hop(mv);
        } else if self.state.qbert.timer > 16 {
            self.state.qbert.timer -= 1;
        } else if self.state.qbert.timer == 16
            && !self.state.qbert.off
            && !self.state.qbert.on_disc
            && !self.state.qbert.intro
        {
            if let Some(mv) = action.cube_move() {
                self.state.qbert.pending = Some(mv);
            }
        }
        if self.state.phase == Phase::Playing && self.state.spawn_timer > 0 {
            self.state.spawn_timer -= 1;
        }
        StepResult { events, done: self.state.done }
    }

    fn start_hop(&mut self, mv: crate::CubeMove) {
        let row = self.state.qbert.row;
        let col = self.state.qbert.col;
        let (nr, nc) = step_cube(row, col, mv);
        self.state.qbert.row = nr;
        self.state.qbert.col = nc;
        self.state.qbert.timer = 0;
        self.state.qbert.hop = Some(Hop { mv: Some(mv), moves: 0 });
    }

    fn land(&mut self, events: &mut Vec<String>) {
        let row = self.state.qbert.row;
        let col = self.state.qbert.col;
        if let Some(i) = cube_index(row, col) {
            let group = level_group(self.state.level);
            let old_color = self.state.cubes[i];
            let old_part = part_of(
                old_color,
                self.state.color_start,
                self.state.color_other,
                self.state.color_target,
            );
            let new_part = next_part(group, old_part);
            if new_part != old_part {
                let new_color = color_of(
                    new_part,
                    self.state.color_start,
                    self.state.color_other,
                    self.state.color_target,
                );
                self.state.cubes[i] = new_color;
                if new_part == TARGET {
                    self.state.score += 25;
                    events.push(format!("cube {} target +25", i));
                } else {
                    self.state.score += 15;
                    events.push(format!("cube {} between +15", i));
                }
            }
            if self.state.cubes.iter().all(|&c| {
                part_of(
                    c,
                    self.state.color_start,
                    self.state.color_other,
                    self.state.color_target,
                ) == TARGET
            }) {
                self.state.phase = Phase::RoundClear;
                self.state.clear_timer = 0;
                self.state.clear_reset = 0;
                self.state.enemies = [EnemyState::default(); 10];
                self.state.coily = 0;
                events.push("round clear".into());
            }
        } else {
            self.fall(events);
        }
    }

    fn fall(&mut self, events: &mut Vec<String>) {
        self.state.qbert.off = true;
        self.state.qbert.timer = 0;
        self.state.lives = self.state.lives.saturating_sub(1);
        self.state.phase = Phase::Dying;
        self.state.clear_timer = 0;
        self.state.enemies = [EnemyState::default(); 10];
        self.state.coily = 0;
        events.push("fall".into());
        if self.state.lives == 0 {
            self.state.phase = Phase::GameOver;
            self.state.done = true;
        }
    }

    fn step_dying(&mut self, _events: &mut Vec<String>) {
        // Placeholder death pause: 90 frames then respawn at the top cube.
        self.state.clear_timer += 1;
        if self.state.clear_timer >= 90 {
            let old_x = self.state.qbert.x_fp;
            let old_y = self.state.qbert.y_fp;
            self.state.qbert = QbertState {
                x_fp: (125 << 8) | (old_x & 0xFF),
                y_fp: (202 << 8) | (old_y & 0xFF),
                row: 1,
                col: 1,
                timer: 16,
                off: false,
                on_disc: false,
                intro: false,
                hop: None,
                pending: None,
            };
            self.state.phase = Phase::Playing;
            self.state.clear_timer = 0;
        }
    }

    fn step_round_clear(&mut self, events: &mut Vec<String>) {
        if self.state.clear_reset > 0 {
            self.state.clear_reset -= 1;
            if self.state.clear_reset == 0 {
                self.begin_next_round();
            }
            return;
        }
        self.state.clear_timer += 1;
        let t = self.state.clear_timer;
        if t == 125 {
            let bonus = 1000 + 250 * self.state.level as u32;
            self.state.score += bonus;
            events.push(format!("round clear +{bonus}"));
        } else if t >= 215 && (t - 215) % 25 == 0 {
            let mut paid = false;
            for r in 0..7 {
                if self.state.discs.right[r] != 0 {
                    self.state.discs.right[r] = 0;
                    self.state.score += 50;
                    events.push("disc +50".into());
                    paid = true;
                    break;
                }
            }
            if !paid {
                for r in 0..7 {
                    if self.state.discs.left[r] != 0 {
                        self.state.discs.left[r] = 0;
                        self.state.score += 50;
                        events.push("disc +50".into());
                        paid = true;
                        break;
                    }
                }
            }
            if !paid {
                self.state.level += 1;
                events.push(format!("level {}", self.state.level));
                self.state.clear_reset = 3;
            }
        }
    }

    fn begin_next_round(&mut self) {
        let old_x = self.state.qbert.x_fp;
        let old_y = self.state.qbert.y_fp;
        let round = self.scene.round(self.state.level).clone();
        self.state.color_start = round.color_start;
        self.state.color_other = round.color_other;
        self.state.color_target = round.color_target;
        self.state.cubes = [round.color_start; CUBES];
        self.state.discs = crate::Discs { right: round.discs_right, left: round.discs_left };
        self.state.qbert = QbertState {
            x_fp: (125 << 8) | (old_x & 0xFF),
            y_fp: (202 << 8) | (old_y & 0xFF),
            row: 1,
            col: 1,
            timer: 16,
            off: false,
            on_disc: false,
            intro: false,
            hop: None,
            pending: None,
        };
        self.state.enemies = [EnemyState::default(); 10];
        self.state.spawn_timer = round.spawn_timer;
        self.state.greens_left = round.greens_left;
        self.state.coily = 0;
        self.state.clear_timer = 0;
        self.state.start_pause = 19;
        self.state.phase = Phase::Playing;
    }

}
