use crate::barrel::BarrelState;
use crate::conveyor::{conveyor_floor_at, SideLadderState, SIDE_LADDER_X};
use crate::elevator::{LiftState, SpringState, LIFT_TOP};
use crate::level::{bonus_start_hundreds, bonus_timer_reload, screen_pointer};
use crate::rivet::{FireballState, HammerState, HAMMER_POS};
use crate::rng::RngState;
use crate::scene::{ItemKind, Scene, ScreenKind};
use crate::state::{
    fx_px, fx_to_px, Action, Event, Facing, Fix, MarioState, Phase, State, StepResult, FX_ONE,
    SCHEMA_VERSION,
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
pub(crate) const DEATH_RESPAWN_FRAME_RIVETS: u16 = 524;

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
        let rivets = scene.screen == ScreenKind::Rivets;
        let elevators = scene.screen == ScreenKind::Elevators;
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
            fireballs: if rivets
                || scene.screen == ScreenKind::Conveyors
                || scene.screen == ScreenKind::Elevators
            {
                let mut fireballs = vec![FireballState::default(); 5];
                if elevators {
                    fireballs[0].status = 1;
                    fireballs[0].x = 88;
                    fireballs[0].y = 128;
                    fireballs[0].base = 128;
                    fireballs[1].status = 1;
                    fireballs[1].x = 235;
                    fireballs[1].y = 96;
                    fireballs[1].base = 96;
                }
                fireballs
            } else {
                Vec::new()
            },
            hammers: if rivets {
                vec![
                    HammerState::new(HAMMER_POS[0].0, HAMMER_POS[0].1),
                    HammerState::new(HAMMER_POS[1].0, HAMMER_POS[1].1),
                ]
            } else {
                Vec::new()
            },
            rivets_left: if rivets { 8 } else { 0 },
            rivet_present: if rivets { vec![true; 8] } else { Vec::new() },
            bonus_timer: bonus_timer_reload(scene.level),
            fire_counter: 0,
            difficulty_counter: 1,
            spawn_pending: false,
            freeze_timer: 0,
            hammer_timer: 0,
            pending_rivet_score: 0,
            active_hammer: None,
            rivet_items: if rivets { vec![true; 3] } else { Vec::new() },
            belt_way: if scene.screen == ScreenKind::Conveyors {
                255
            } else {
                0
            },
            belt_count: if scene.screen == ScreenKind::Conveyors {
                255
            } else {
                0
            },
            middle_belt_way: if scene.screen == ScreenKind::Conveyors {
                255
            } else {
                0
            },
            middle_belt_count: if scene.screen == ScreenKind::Conveyors {
                192
            } else {
                0
            },
            side_ladders: if scene.screen == ScreenKind::Conveyors {
                vec![
                    SideLadderState::new(SIDE_LADDER_X[0], 0),
                    SideLadderState::new(SIDE_LADDER_X[1], 16),
                ]
            } else {
                Vec::new()
            },
            pies: if scene.screen == ScreenKind::Conveyors {
                vec![Default::default(); 6]
            } else {
                Vec::new()
            },
            pie_flag: 0,
            pie_timer: 0,
            conveyor_fire_count: 0,
            conveyor_item: false,
            wave_clock: 0,
            conveyor_extra_spawned: false,
            lifts: if elevators {
                vec![
                    LiftState::new(1, 55, 244),
                    LiftState::new(1, 55, 192),
                    LiftState::new(1, 55, 140),
                    LiftState::new(1, 119, 112),
                    LiftState::new(1, 119, 164),
                    LiftState::new(1, 119, 216),
                ]
            } else {
                Vec::new()
            },
            springs: if elevators {
                vec![SpringState::default(); 10]
            } else {
                Vec::new()
            },
            lift_timer: if elevators { 52 } else { 0 },
            spring_flag: 0,
            spring_slot: 0,
            elevator_fall_pending: false,
            transition_step: 0,
            clear_stage: 0,
            clear_timer: 0,
            clear_countdown: 0,
            transition_reset: 0,
            screen_pointer: screen_pointer(scene.level, scene.screen_position),
            height: scene.screen_position.min(5),
            bonus_timeout_active: 0,
            bonus_timeout_timer: 0,
            timeout_death: false,
        };
        Ok(Self { scene, state })
    }

    /// Replace the screen geometry while keeping the running state. Used when a screen
    /// clear moves to the next screen.
    pub fn set_scene(&mut self, scene: Scene) -> Result<(), String> {
        scene.validate()?;
        self.scene = scene;
        Ok(())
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
        let skip_clock = self.state.phase == Phase::Dying
            && self.state.screen == ScreenKind::Elevators
            && (458..=460).contains(&self.state.death_timer);
        if !skip_clock {
            self.state.rng.tick_frame();
        }
        self.state.frame += 1;
        if self.state.phase == Phase::Playing
            && self.state.screen == ScreenKind::Rivets
            && self.state.freeze_timer > 0
        {
            self.state.freeze_timer -= 1;
            self.tick_rivet_counters();
            return StepResult::empty(self.state.done);
        }
        let mut events = Vec::new();
        // MAME's input port is read one frame after the bridge sets it.
        let active = self.state.latched_action;
        self.state.latched_action = requested;
        let jump_pressed = active.has_jump() && !self.state.mario.jump_held;
        self.state.mario.jump_held = active.has_jump();

        match self.state.phase {
            Phase::Playing => self.update_playing(active, jump_pressed, &mut events),
            Phase::Dying => self.update_dying(&mut events),
            Phase::ScreenClear => self.update_screen_clear(&mut events),
            Phase::GameOver => {}
        }
        let skip_death_tick = self.state.phase == Phase::Dying
            && match self.state.screen {
                ScreenKind::Rivets => {
                    self.state.death_timer == 458 || self.state.death_timer == 459
                }
                ScreenKind::Conveyors | ScreenKind::Elevators => {
                    self.state.death_timer == 458
                        || self.state.death_timer == 459
                        || self.state.death_timer == 460
                }
                _ => false,
            };
        let skip_transition_tick = self.state.phase == Phase::ScreenClear
            && self.state.transition_step == 10
            && (self.state.clear_countdown == 0 || self.state.transition_reset != 0);
        if !skip_death_tick && !skip_transition_tick {
            self.tick_rivet_counters();
        }
        StepResult {
            events,
            done: self.state.done,
        }
    }

    fn tick_rivet_counters(&mut self) {
        if !matches!(
            self.state.screen,
            ScreenKind::Barrels
                | ScreenKind::Rivets
                | ScreenKind::Conveyors
                | ScreenKind::Elevators
        ) {
            return;
        }
        self.state.fire_counter = self.state.fire_counter.wrapping_add(1);
        if self.state.fire_counter == 1 {
            self.state.difficulty_counter = self.state.difficulty_counter.wrapping_add(1);
            if self.state.difficulty < 5
                && self.state.difficulty_counter == self.state.difficulty * 8 + 1
            {
                self.state.difficulty += 1;
            }
        }
    }

    fn update_playing(&mut self, action: Action, jump_pressed: bool, events: &mut Vec<Event>) {
        if !self.state.mario.alive {
            return;
        }
        let rivets = self.state.screen == ScreenKind::Rivets;
        let conveyor = self.state.screen == ScreenKind::Conveyors;
        let old_mario_x = fx_to_px(self.state.mario.x);
        let old_mario_y = fx_to_px(self.state.mario.y);
        if conveyor {
            self.conveyor_collect_item(events);
        }
        if rivets && self.rivet_before_mario(events) {
            return;
        }
        if self.state.screen == ScreenKind::Elevators {
            self.elevator_before_mario();
        }
        if self.state.mario.jumping {
            self.update_air(events);
        } else if self.state.mario.landing > 0 {
            self.state.mario.landing -= 1;
        } else if self.state.mario.on_ladder {
            self.update_ladder(action);
        } else {
            self.update_ground(action, jump_pressed, events);
        }
        if self.state.phase != Phase::Playing {
            return;
        }
        if conveyor {
            self.conveyor_belt_drift();
            self.conveyor_clamp_ground_x();
            self.conveyor_after_mario(action, events);
            return;
        }
        if self.state.screen == ScreenKind::Elevators {
            self.elevator_after_mario(action, events);
            return;
        }
        if rivets {
            self.rivet_after_mario(old_mario_x, old_mario_y, action, events);
        } else if self.scene.barrel.is_some() {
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
            self.start_screen_clear(events);
        }
    }

    fn update_ground(&mut self, action: Action, jump_pressed: bool, events: &mut Vec<Event>) {
        if jump_pressed && !self.state.mario.hammer {
            self.start_jump(action, events);
            return;
        }
        if matches!(action, Action::Up | Action::Down) {
            if self.state.mario.hammer {
                return;
            }
            self.try_start_ladder(action);
            return;
        }
        let horizontal = action.horizontal();
        if horizontal == 0 {
            return;
        }
        if self.state.mario.walk_phase == 0 {
            self.state.mario.facing = if horizontal < 0 {
                Facing::Left
            } else {
                Facing::Right
            };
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
        if self.state.screen == ScreenKind::Conveyors {
            let old_x_px = fx_to_px(self.state.mario.x);
            let old_y_px = fx_to_px(self.state.mario.y);
            if let Some(floor) = conveyor_floor_at(old_x_px, old_y_px) {
                let open_left = matches!(floor, "F2b" | "F2c" | "F3b");
                let open_right = matches!(floor, "F2a" | "F2b" | "F3a");
                let (_, _, low, high) = crate::conveyor::CONVEYOR_FLOORS
                    .iter()
                    .find(|&&(name, _, _, _)| name == floor)
                    .copied()
                    .unwrap();
                let mut nx = fx_to_px(new_x);
                if !open_left && nx < low {
                    nx = low;
                }
                if !open_right && nx > high {
                    nx = high;
                }
                if nx != fx_to_px(new_x) {
                    new_x = fx_px(nx) | (new_x & 0xFF);
                }
            }
        }
        let new_x_px = fx_to_px(new_x);
        if let Some((surface_y, _)) = self.mario_platform_below(new_x_px, old_y_px, 4) {
            let frac = self.state.mario.y & 0xFF;
            self.state.mario.x = new_x;
            self.state.mario.y = fx_px(surface_y) | frac;
        } else if self.state.screen == ScreenKind::Elevators
            && self
                .elevator_lift_support(new_x, self.state.mario.y)
                .is_some()
        {
            let lift = self
                .elevator_lift_support(new_x, self.state.mario.y)
                .unwrap();
            self.state.mario.x = new_x;
            if !self.state.mario.on_lift {
                let frac = self.state.mario.y & 0xFF;
                let ly = self.state.lifts[lift].y as i32;
                self.state.mario.y = fx_px(ly - 12) | frac;
                self.state.mario.on_lift = true;
            }
        } else {
            self.state.mario.x = new_x;
            self.state.mario.y = fx_px(old_y_px);
            self.state.mario.jumping = true;
            self.state.mario.launch = 0;
            self.state.mario.jump_frames = 0;
            self.state.mario.past_apex = true;
            self.state.mario.fell = false;
            self.state.mario.takeoff_y = self.state.mario.y;
            self.state.mario.vx = 0;
            self.state.mario.on_ladder = false;
            self.state.mario.landing = 0;
            if self.state.screen == ScreenKind::Elevators {
                self.state.mario.on_lift = false;
            }
        }
    }

    fn try_start_ladder(&mut self, action: Action) -> bool {
        if self.state.mario.hammer {
            return false;
        }
        let x_px = fx_to_px(self.state.mario.x);
        let y_px = fx_to_px(self.state.mario.y);
        let Some(ladder) = self
            .scene
            .ladders
            .iter()
            .find(|ladder| {
                let dx = x_px - ladder.x as i32;
                !ladder.broken
                    && (-3..=4).contains(&dx)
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
        let _ = (top, bottom);
        match action {
            Action::Up => {
                self.state.mario.y -= CLIMB_STEP_PX * FX_ONE;
                if fx_to_px(self.state.mario.y) <= ladder.top_y as i32 {
                    self.finish_ladder(4);
                }
            }
            Action::Down => {
                self.state.mario.y += CLIMB_STEP_PX * FX_ONE;
                if fx_to_px(self.state.mario.y) >= ladder.bottom_y as i32 {
                    self.finish_ladder(3);
                }
            }
            _ => {}
        }
        true
    }

    fn finish_ladder(&mut self, phase: u8) {
        self.state.mario.on_ladder = false;
        self.state.mario.climb_phase = 0;
        self.state.mario.walk_phase = phase;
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
        if self.state.screen == ScreenKind::Conveyors && action == Action::Up {
            let side = if ladder.x == SIDE_LADDER_X[0] as i16 {
                Some(0)
            } else if ladder.x == SIDE_LADDER_X[1] as i16 {
                Some(1)
            } else {
                None
            };
            if let Some(slot) = side {
                let y_px = fx_to_px(self.state.mario.y);
                let ready = self
                    .state
                    .side_ladders
                    .get(slot)
                    .is_some_and(|ladder| ladder.ready());
                if y_px <= 108 && !ready {
                    return;
                }
            }
        }
        match action {
            Action::Up => {
                if self.state.mario.walk_phase == 0 {
                    self.state.mario.walk_phase = 4;
                    self.state.mario.y -= CLIMB_STEP_PX * FX_ONE;
                } else {
                    self.state.mario.walk_phase -= 1;
                }
                if fx_to_px(self.state.mario.y) <= ladder.top_y as i32 {
                    self.finish_ladder(4);
                }
            }
            Action::Down => {
                if self.state.mario.walk_phase == 0 {
                    self.state.mario.walk_phase = 3;
                    self.state.mario.y += CLIMB_STEP_PX * FX_ONE;
                } else {
                    self.state.mario.walk_phase -= 1;
                }
                if fx_to_px(self.state.mario.y) >= ladder.bottom_y as i32 {
                    self.finish_ladder(3);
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
        let old_x_fx = self.state.mario.x;
        let old_x_px = fx_to_px(old_x_fx);
        let old_y_fx = self.state.mario.y;
        let old_y_px = fx_to_px(old_y_fx);
        let old_vx = self.state.mario.vx;
        let old_n = self.state.mario.jump_frames;
        let old_launch = self.state.mario.launch;

        self.air_mover_body();

        let left = fx_px(22);
        let right = fx_px(233) | 0x80;
        let bounced_left = self.state.mario.x < left;
        let bounced_right = self.state.mario.x > right;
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
                self.state.mario.launch = 16 * (old_n as i32 + 1) - old_launch;
                self.state.mario.jump_frames = 1;
                self.state.mario.y = old_y_fx;
            } else {
                let n = self.state.mario.jump_frames as i32;
                self.state.mario.y -= self.state.mario.launch;
                self.state.mario.y += (2 * n + 1) * JUMP_GRAVITY_STEP;
                self.state.mario.jump_frames += 1;
                if self.state.mario.jump_frames >= APEX_FRAMES {
                    self.state.mario.past_apex = true;
                }
            }
        }

        let new_x_px = fx_to_px(self.state.mario.x);
        let new_y_px = fx_to_px(self.state.mario.y);
        if self.state.screen == ScreenKind::Elevators && self.state.mario.y >= old_y_fx {
            if let Some(index) = self.elevator_lift_landing(self.state.mario.x, self.state.mario.y)
            {
                let frac = self.state.mario.y & 0xFF;
                let ly = self.state.lifts[index].y as i32;
                self.state.mario.y = fx_px(ly - LIFT_TOP) | frac;
                self.state.mario.jumping = false;
                self.state.mario.on_ladder = false;
                self.state.mario.past_apex = false;
                self.state.mario.landing = LANDING_PAUSE;
                self.state.mario.on_lift = true;
                if !self.state.mario.fell {
                    events.push(Event::Landed);
                }
                return;
            }
        }
        let landing = if self.state.screen == ScreenKind::Elevators {
            self.elevator_landing_platform(self.state.mario.x, old_y_px, new_y_px)
        } else {
            self.mario_landing_platform(new_x_px, old_y_px, new_y_px)
        };
        if let Some((platform_y, _)) = landing {
            let frac = self.state.mario.y & 0xFF;
            self.state.mario.y = fx_px(platform_y) | frac;
            self.state.mario.jumping = false;
            self.state.mario.on_ladder = false;
            self.state.mario.past_apex = false;
            self.state.mario.landing = LANDING_PAUSE;
            if self.state.mario.fell {
                if self.state.screen != ScreenKind::Elevators {
                    self.die(events);
                }
            } else {
                events.push(Event::Landed);
            }
            return;
        }

        let entered_floor = if self.state.screen == ScreenKind::Elevators {
            self.elevator_jump_reset(old_y_fx, self.state.mario.x, old_vx)
        } else {
            self.scene.platforms.iter().any(|platform| {
                let Some(y) = platform.y_at(new_x_px) else {
                    return false;
                };
                if new_y_px <= y || new_y_px - y > 8 || self.rivet_gap_at(new_x_px, y) {
                    return false;
                }
                let was_over = platform.y_at(old_x_px).is_some() && !self.rivet_gap_at(old_x_px, y);
                !was_over
            })
        };
        if entered_floor {
            let vx = self.state.mario.vx;
            self.state.mario.x = old_x_fx - vx;
            self.state.mario.vx = 0;
            self.state.mario.launch = 0;
            self.state.mario.jump_frames = 0;
            if self.state.screen == ScreenKind::Elevators {
                self.state.mario.past_apex = true;
            }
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
                (
                    item.id,
                    item.x,
                    item.y,
                    item.w,
                    item.h,
                    item.kind,
                    item.points,
                )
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
                    self.start_screen_clear(events);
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
        self.state.timeout_death = false;
        self.state.phase = Phase::Dying;
        self.state.death_timer = 0;
        events.push(Event::LifeLost);
    }

    pub(crate) fn die_timeout(&mut self, events: &mut Vec<Event>) {
        if !self.state.mario.alive && self.state.phase == Phase::Dying {
            return;
        }
        self.state.timeout_death = true;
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
            if self.state.timeout_death {
                self.state.mario.alive = false;
                self.state.timeout_death = false;
            }
            self.state.bonus_start = 0;
            self.state.bonus_left = 0;
            self.state.blue_bonus = 0;
            self.state.oil_lit = false;
            if self.state.screen == ScreenKind::Rivets {
                self.clear_rivet_life();
            } else if self.state.screen == ScreenKind::Conveyors {
                self.conveyor_life_clear();
            } else if self.state.screen == ScreenKind::Elevators {
                self.elevator_life_clear();
            }
        }
        if self.state.death_timer == DEATH_BARRELS_FRAME {
            self.state.throw_wanted = false;
            self.state.throwing = false;
            self.state.next_barrel = 0;
            for barrel in &mut self.state.barrels {
                *barrel = BarrelState::default();
            }
            if self.state.screen == ScreenKind::Rivets {
                self.reset_rivet_after_death();
            } else if self.state.screen == ScreenKind::Conveyors {
                self.conveyor_reset_after_death();
            } else if self.state.screen == ScreenKind::Elevators {
                self.elevator_reset_after_death();
            }
        }
        if self.state.death_timer == DEATH_BONUS_FRAME {
            if matches!(self.state.screen, ScreenKind::Conveyors | ScreenKind::Barrels) {
                self.state.difficulty = self.state.level.clamp(1, 5);
                self.state.fire_counter = 0;
                self.state.difficulty_counter = 0;
                if self.state.screen == ScreenKind::Barrels {
                    let start = bonus_start_hundreds(self.state.level);
                    self.state.bonus_start = start;
                    self.state.bonus_left = start;
                    self.state.blue_bonus = start.min(255) as u8;
                    self.state.bonus_timer = bonus_timer_reload(self.state.level);
                }
            } else if self.state.screen == ScreenKind::Elevators {
                self.elevator_start_life();
            } else if self.state.screen != ScreenKind::Rivets {
                let start = bonus_start_hundreds(self.state.level);
                self.state.bonus_start = start;
                self.state.bonus_left = start;
                self.state.blue_bonus = start.min(255) as u8;
                self.state.bonus_timer = bonus_timer_reload(self.state.level);
            }
            self.state.bonus_timeout_active = 0;
            self.state.bonus_timeout_timer = 0;
        }
        let respawn_frame = if self.state.screen == ScreenKind::Rivets {
            DEATH_RESPAWN_FRAME_RIVETS
        } else {
            DEATH_RESPAWN_FRAME
        };
        if self.state.death_timer == respawn_frame {
            self.state.mario = MarioState::at(self.scene.spawn.x, self.scene.spawn.y);
            self.state.phase = Phase::Playing;
            self.state.death_timer = 0;
            events.push(Event::Respawned);
        }
    }
}
