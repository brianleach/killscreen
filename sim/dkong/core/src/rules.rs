use crate::barrel::BarrelState;
use crate::rng::RngState;
use crate::scene::{ItemKind, Scene};
use crate::state::{
    Action, Event, Facing, Fix, MarioState, Phase, State, StepResult, FX_ONE, SCHEMA_VERSION,
    fx_px, fx_to_px,
};

const CLIMB_STEP_PX: i32 = 2;
const LADDER_GRIP_PX: i32 = 4;
const JUMP_LAUNCH: Fix = 328;
const JUMP_AIR_SPEED: Fix = 128;
const JUMP_GRAVITY_STEP: Fix = 8;
const APEX_FRAMES: u16 = 20;
const LANDING_PAUSE: u8 = 4;
const MARIO_HALF_WIDTH_PX: i32 = 5;
const MARIO_HEIGHT_PX: i32 = 15;

// The game's death and respawn timeline, counted in frames after the hit.
pub(crate) const DEATH_LIVES_FRAME: u16 = 297;
pub(crate) const DEATH_CLEAR_FRAME: u16 = 459;
pub(crate) const DEATH_BARRELS_FRAME: u16 = 460;
pub(crate) const DEATH_BONUS_FRAME: u16 = 461;
pub(crate) const DEATH_RESPAWN_FRAME: u16 = 525;

/// Clean-room Donkey Kong rules engine. A state is plain data, so cloning a `Sim` is a save
/// state.
#[derive(Clone, Debug)]
pub struct Sim {
    pub scene: Scene,
    pub state: State,
}

impl Sim {
    pub fn new(scene: Scene) -> Result<Self, String> {
        scene.validate()?;
        let difficulty = if scene.difficulty == 0 {
            scene.level.clamp(1, 5)
        } else {
            scene.difficulty
        };
        if !(1..=5).contains(&difficulty) {
            return Err("scene difficulty must be in 1..=5".into());
        }
        let barrels = if scene.barrel.is_some() {
            vec![BarrelState::default(); 10]
        } else {
            Vec::new()
        };
        let state = State {
            schema: SCHEMA_VERSION,
            frame: 0,
            phase: Phase::Playing,
            level: scene.level,
            screen: scene.screen,
            screen_position: scene.screen_position,
            score: 0,
            lives: scene.initial_lives,
            bonus_start: scene.bonus_start_hundreds,
            bonus_left: scene.bonus_start_hundreds,
            difficulty,
            mario: MarioState::at(scene.spawn.x, scene.spawn.y),
            rng: scene.rng,
            collected: vec![false; scene.items.len()],
            extra_life_awarded: false,
            death_timer: 0,
            done: false,
            latched_action: Action::Noop,
            barrels,
            oil_lit: false,
            throw_wanted: false,
            throwing: false,
            next_barrel: 0,
            blue_bonus: scene.bonus_start_hundreds.min(255) as u8,
        };
        Ok(Self { scene, state })
    }

    pub fn state(&self) -> &State {
        &self.state
    }

    pub fn to_state_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.state).map_err(|e| e.to_string())
    }

    pub fn from_json(scene_json: &str, state_json: &str) -> Result<Self, String> {
        let scene = Scene::from_json(scene_json)?;
        let state: State = serde_json::from_str(state_json).map_err(|e| e.to_string())?;
        Self::from_state(scene, state)
    }

    pub fn from_state(scene: Scene, state: State) -> Result<Self, String> {
        scene.validate()?;
        if state.schema != SCHEMA_VERSION {
            return Err(format!(
                "unsupported state schema {}, expected {SCHEMA_VERSION}",
                state.schema
            ));
        }
        if state.collected.len() != scene.items.len() {
            return Err("state collected flags do not match the scene items".into());
        }
        Ok(Self { scene, state })
    }

    pub fn set_rng(&mut self, rng: RngState) {
        self.state.rng = rng;
    }

    pub fn step(&mut self, action: Action, frames: u8) -> StepResult {
        let mut events = Vec::new();
        let mut done = self.state.done;
        for _ in 0..frames {
            let result = self.step_frame(action);
            events.extend(result.events);
            done = result.done;
            if done {
                break;
            }
        }
        StepResult { events, done }
    }

    pub fn step_frame(&mut self, requested: Action) -> StepResult {
        if self.state.done {
            return StepResult::empty(true);
        }
        self.state.rng.tick_frame();
        self.state.frame += 1;
        let mut events = Vec::new();
        // MAME's input port is read one frame after the bridge sets it.
        let active = self.state.latched_action;
        self.state.latched_action = requested;
        let jump_pressed = active.has_jump() && !self.state.mario.jump_held;
        self.state.mario.jump_held = active.has_jump();

        match self.state.phase {
            Phase::Playing => self.update_playing(active, jump_pressed, &mut events),
            Phase::Dying => self.update_dying(&mut events),
            Phase::ScreenClear | Phase::GameOver => {}
        }
        StepResult {
            events,
            done: self.state.done,
        }
    }

    fn update_playing(&mut self, action: Action, jump_pressed: bool, events: &mut Vec<Event>) {
        if !self.state.mario.alive {
            return;
        }
        if self.state.mario.landing > 0 {
            self.state.mario.landing -= 1;
        } else if self.state.mario.on_ladder {
            self.update_ladder(action);
        } else if self.state.mario.jumping {
            self.update_air(events);
        } else {
            self.update_ground(action, jump_pressed, events);
        }
        if self.state.phase != Phase::Playing {
            return;
        }
        if self.scene.barrel.is_some() {
            self.update_barrel_screen(action, events);
            if self.state.phase == Phase::Playing {
                self.check_barrel_goal(events);
            }
        } else {
            self.check_items(events);
        }
    }

    fn check_barrel_goal(&mut self, events: &mut Vec<Event>) {
        let Some(barrel) = self.scene.barrel.as_ref() else {
            return;
        };
        if self.state.mario.on_ladder || self.state.mario.jumping || !self.state.mario.alive {
            return;
        }
        if fx_to_px(self.state.mario.y) <= barrel.goal_y as i32 {
            self.state.phase = Phase::ScreenClear;
            self.state.done = true;
            events.push(Event::ScreenCleared);
        }
    }

    fn update_ground(&mut self, action: Action, jump_pressed: bool, events: &mut Vec<Event>) {
        if jump_pressed {
            self.start_jump(action, events);
            return;
        }
        if matches!(action, Action::Up | Action::Down) {
            self.try_start_ladder(action);
            return;
        }
        let horizontal = action.horizontal();
        if horizontal == 0 {
            return;
        }
        self.state.mario.facing = if horizontal < 0 {
            Facing::Left
        } else {
            Facing::Right
        };
        if self.state.mario.walk_phase == 0 {
            self.state.mario.walk_phase = 2;
            return;
        }
        self.state.mario.walk_phase -= 1;
        let old_y_px = fx_to_px(self.state.mario.y);
        let mut new_x = self.state.mario.x + horizontal * FX_ONE;
        let left = fx_px(self.scene.world_left as i32);
        let right = fx_px(self.scene.world_right as i32);
        if new_x < left {
            new_x = left;
        } else if new_x > right {
            new_x = right;
        }
        let new_x_px = fx_to_px(new_x);
        if let Some((surface_y, _)) = self.scene.platform_below(new_x_px, old_y_px, 4) {
            let frac = self.state.mario.y & 0xFF;
            self.state.mario.x = new_x;
            self.state.mario.y = fx_px(surface_y) | frac;
        } else {
            self.state.mario.x = new_x;
            self.state.mario.jumping = true;
            self.state.mario.launch = 0;
            self.state.mario.jump_frames = 0;
            self.state.mario.past_apex = true;
            self.state.mario.fell = false;
            self.state.mario.takeoff_y = self.state.mario.y;
            self.state.mario.vx = 0;
            self.state.mario.on_ladder = false;
            self.state.mario.landing = 0;
        }
    }

    fn try_start_ladder(&mut self, action: Action) -> bool {
        let x_px = fx_to_px(self.state.mario.x);
        let y_px = fx_to_px(self.state.mario.y);
        let Some(ladder) = self
            .scene
            .ladders
            .iter()
            .find(|ladder| {
                !ladder.broken
                    && (x_px - ladder.x as i32).abs() <= LADDER_GRIP_PX
                    && match action {
                        Action::Up => {
                            y_px > ladder.top_y as i32 && y_px <= ladder.bottom_y as i32 + 2
                        }
                        Action::Down => {
                            y_px >= ladder.top_y as i32 - 2 && y_px < ladder.bottom_y as i32
                        }
                        _ => false,
                    }
            })
            .copied()
        else {
            return false;
        };
        if self.state.mario.walk_phase != 0 {
            self.state.mario.walk_phase -= 1;
            return true;
        }
        self.state.mario.on_ladder = true;
        self.state.mario.jumping = false;
        self.state.mario.landing = 0;
        let x_frac = self.state.mario.x & 0xFF;
        self.state.mario.x = fx_px(ladder.x as i32) | x_frac;
        self.state.mario.climb_phase = 0;
        self.state.mario.walk_phase = if action == Action::Up { 4 } else { 3 };
        self.state.mario.ladder_exit_boost = 0;
        let top = fx_px(ladder.top_y as i32);
        let bottom = fx_px(ladder.bottom_y as i32);
        match action {
            Action::Up => {
                self.state.mario.y -= CLIMB_STEP_PX * FX_ONE;
                if self.state.mario.y <= top {
                    self.state.mario.y = top;
                    self.finish_ladder();
                }
            }
            Action::Down => {
                self.state.mario.y += CLIMB_STEP_PX * FX_ONE;
                if self.state.mario.y >= bottom {
                    self.state.mario.y = bottom;
                    self.finish_ladder();
                }
            }
            _ => {}
        }
        true
    }

    fn finish_ladder(&mut self) {
        self.state.mario.on_ladder = false;
        self.state.mario.climb_phase = 0;
        self.state.mario.walk_phase = 4;
    }

    fn update_ladder(&mut self, action: Action) {
        let x_px = fx_to_px(self.state.mario.x);
        let y_px = fx_to_px(self.state.mario.y);
        let Some(ladder) = self
            .scene
            .ladders
            .iter()
            .filter(|ladder| {
                !ladder.broken
                    && (x_px - ladder.x as i32).abs() <= LADDER_GRIP_PX
                    && y_px >= ladder.top_y as i32 - 2
                    && y_px <= ladder.bottom_y as i32 + 2
            })
            .min_by_key(|ladder| {
                (y_px - ladder.top_y as i32).abs() + (y_px - ladder.bottom_y as i32).abs()
            })
            .copied()
        else {
            self.state.mario.on_ladder = false;
            return;
        };
        let top = fx_px(ladder.top_y as i32);
        let bottom = fx_px(ladder.bottom_y as i32);
        match action {
            Action::Up => {
                if self.state.mario.walk_phase == 0 {
                    self.state.mario.walk_phase = 4;
                    self.state.mario.y -= CLIMB_STEP_PX * FX_ONE;
                } else {
                    self.state.mario.walk_phase -= 1;
                }
                if self.state.mario.y <= top {
                    self.state.mario.y = top;
                    self.finish_ladder();
                }
            }
            Action::Down => {
                let phase = self.state.mario.walk_phase.min(3);
                if phase == 0 {
                    self.state.mario.walk_phase = 3;
                    self.state.mario.y += CLIMB_STEP_PX * FX_ONE;
                } else {
                    self.state.mario.walk_phase = phase - 1;
                }
                if self.state.mario.y >= bottom {
                    self.state.mario.y = bottom;
                    self.finish_ladder();
                }
            }
            _ => {}
        }
    }

    fn start_jump(&mut self, action: Action, events: &mut Vec<Event>) {
        let horizontal = action.horizontal();
        self.state.mario.jumping = true;
        self.state.mario.jump_frames = 0;
        self.state.mario.past_apex = false;
        self.state.mario.fell = false;
        self.state.mario.landing = 0;
        self.state.mario.on_ladder = false;
        self.state.mario.jump_scored = false;
        self.state.mario.x &= !0xFF;
        self.state.mario.y &= !0xFF;
        self.state.mario.takeoff_y = self.state.mario.y;
        self.state.mario.launch = JUMP_LAUNCH;
        self.state.mario.vx = horizontal * JUMP_AIR_SPEED;
        if horizontal < 0 {
            self.state.mario.facing = Facing::Left;
        } else if horizontal > 0 {
            self.state.mario.facing = Facing::Right;
        }
        events.push(Event::Jumped);
    }

    fn air_mover_body(&mut self) {
        self.state.mario.x += self.state.mario.vx;
        let n = self.state.mario.jump_frames as i32;
        self.state.mario.y -= self.state.mario.launch;
        self.state.mario.y += (2 * n + 1) * JUMP_GRAVITY_STEP;
        self.state.mario.jump_frames += 1;
        if self.state.mario.jump_frames >= APEX_FRAMES {
            self.state.mario.past_apex = true;
        }
    }

    fn update_air(&mut self, events: &mut Vec<Event>) {
        let old_y_px = fx_to_px(self.state.mario.y);
        let old_n = self.state.mario.jump_frames;
        let old_launch = self.state.mario.launch;

        self.air_mover_body();

        let left = fx_px(self.scene.world_left as i32);
        let right = fx_px(self.scene.world_right as i32);
        let bounced_left = self.state.mario.x < left;
        let bounced_right = self.state.mario.x >= right;
        if bounced_left || bounced_right {
            if bounced_left {
                self.state.mario.x = left;
                self.state.mario.vx = JUMP_AIR_SPEED;
                self.state.mario.facing = Facing::Right;
            } else {
                self.state.mario.x = right;
                self.state.mario.vx = -JUMP_AIR_SPEED;
                self.state.mario.facing = Facing::Left;
            }
            if !self.state.mario.fell {
                self.state.mario.launch = 16 * old_n as i32 - old_launch;
                self.state.mario.jump_frames = 0;
                self.air_mover_body();
            }
        }

        let new_y_px = fx_to_px(self.state.mario.y);
        if let Some((platform_y, _)) =
            self.scene
                .landing_platform(fx_to_px(self.state.mario.x), old_y_px, new_y_px)
        {
            let frac = self.state.mario.y & 0xFF;
            self.state.mario.y = fx_px(platform_y) | frac;
            self.state.mario.jumping = false;
            self.state.mario.on_ladder = false;
            self.state.mario.past_apex = false;
            self.state.mario.landing = LANDING_PAUSE;
            if self.state.mario.fell {
                self.die(events);
            } else {
                events.push(Event::Landed);
            }
            return;
        }

        if self.state.mario.past_apex && !self.state.mario.fell {
            let takeoff_px = fx_to_px(self.state.mario.takeoff_y);
            if new_y_px >= takeoff_px + self.scene.fall_death_px as i32 {
                self.state.mario.fell = true;
            }
        }
        if new_y_px > self.scene.world_bottom as i32 + 64 {
            self.die(events);
        }
    }

    fn mario_box(&self) -> (i32, i32, i32, i32) {
        let x = fx_to_px(self.state.mario.x);
        let y = fx_to_px(self.state.mario.y);
        (
            x - MARIO_HALF_WIDTH_PX,
            y - MARIO_HEIGHT_PX,
            x + MARIO_HALF_WIDTH_PX,
            y,
        )
    }

    fn check_items(&mut self, events: &mut Vec<Event>) {
        let (ml, mt, mr, mb) = self.mario_box();
        for index in 0..self.scene.items.len() {
            if self.state.collected[index] {
                continue;
            }
            let (id, x, y, w, h, kind, points) = {
                let item = &self.scene.items[index];
                (item.id, item.x, item.y, item.w, item.h, item.kind, item.points)
            };
            let il = x as i32;
            let it = y as i32;
            let ir = il + w as i32;
            let ib = it + h as i32;
            if ml >= ir || mr <= il || mt >= ib || mb <= it {
                continue;
            }
            match kind {
                ItemKind::Hazard => {
                    self.die(events);
                    return;
                }
                ItemKind::Collectible => {
                    self.state.collected[index] = true;
                    self.add_score(id, points, events);
                }
                ItemKind::Goal => {
                    self.state.phase = Phase::ScreenClear;
                    self.state.done = true;
                    events.push(Event::ScreenCleared);
                    return;
                }
            }
        }
    }

    pub(crate) fn add_score(&mut self, item: u16, points: u32, events: &mut Vec<Event>) {
        self.state.score += points;
        events.push(Event::Scored { item, points });
        if !self.state.extra_life_awarded
            && self.scene.extra_life_score > 0
            && self.state.score >= self.scene.extra_life_score
        {
            self.state.extra_life_awarded = true;
            self.state.lives = self.state.lives.saturating_add(1);
            events.push(Event::ExtraLife);
        }
    }

    pub(crate) fn die(&mut self, events: &mut Vec<Event>) {
        if !self.state.mario.alive && self.state.phase == Phase::Dying {
            return;
        }
        self.state.mario.alive = false;
        self.state.phase = Phase::Dying;
        self.state.death_timer = 0;
        events.push(Event::LifeLost);
    }

    fn update_dying(&mut self, events: &mut Vec<Event>) {
        self.state.death_timer = self.state.death_timer.saturating_add(1);
        if self.state.death_timer == DEATH_LIVES_FRAME {
            self.state.lives = self.state.lives.saturating_sub(1);
            if self.state.lives == 0 {
                self.state.phase = Phase::GameOver;
                self.state.done = true;
                events.push(Event::GameOver);
                return;
            }
        }
        if self.state.death_timer == DEATH_CLEAR_FRAME {
            self.state.mario.x = 0;
            self.state.mario.y = 0;
            self.state.mario.vx = 0;
            self.state.mario.launch = 0;
            self.state.mario.jumping = false;
            self.state.mario.on_ladder = false;
            self.state.mario.jump_frames = 0;
            self.state.mario.landing = 0;
            self.state.mario.past_apex = false;
            self.state.mario.fell = false;
            self.state.bonus_start = 0;
            self.state.bonus_left = 0;
            self.state.blue_bonus = 0;
            self.state.oil_lit = false;
        }
        if self.state.death_timer == DEATH_BARRELS_FRAME {
            self.state.throw_wanted = false;
            self.state.throwing = false;
            self.state.next_barrel = 0;
            for barrel in &mut self.state.barrels {
                *barrel = BarrelState::default();
            }
        }
        if self.state.death_timer == DEATH_BONUS_FRAME {
            self.state.bonus_start = self.scene.bonus_start_hundreds;
            self.state.bonus_left = self.scene.bonus_start_hundreds;
            self.state.blue_bonus = self.scene.bonus_start_hundreds.min(255) as u8;
        }
        if self.state.death_timer == DEATH_RESPAWN_FRAME {
            self.state.mario = MarioState::at(self.scene.spawn.x, self.scene.spawn.y);
            self.state.phase = Phase::Playing;
            self.state.death_timer = 0;
            events.push(Event::Respawned);
        }
    }
}

