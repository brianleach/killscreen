use crate::barrel::BarrelState;
use crate::conveyor::{SideLadderState, SIDE_LADDER_X};
use crate::elevator::{LiftState, SpringState};
use crate::level::{bonus_start_hundreds, bonus_timer_reload, screen_order, screen_pointer};
use crate::rivet::{FireballState, HammerState, HAMMER_POS};
use crate::rules::Sim;
use crate::scene::ScreenKind;
use crate::state::{Action, Event, MarioState, Phase};

/// (frames, displayed timer start) for clear-celebration stages 1 onward.
fn clear_stages(screen: ScreenKind) -> &'static [(u16, u8)] {
    match screen {
        ScreenKind::Barrels => &[(32, 32), (32, 32), (40, 0), (64, 0), (64, 64)],
        ScreenKind::Elevators => &[(32, 32), (32, 32), (48, 0), (64, 0), (64, 64)],
        ScreenKind::Conveyors => &[(60, 0), (48, 0), (64, 0), (64, 64)],
        ScreenKind::Rivets => &[(32, 32), (128, 0), (32, 32), (96, 0), (256, 0)],
        ScreenKind::Synthetic => &[],
    }
}

fn dead_mario() -> MarioState {
    let mut mario = MarioState::at(0, 0);
    mario.alive = false;
    mario.walk_phase = 0;
    mario
}

impl Sim {
    pub(crate) fn start_screen_clear(&mut self, events: &mut Vec<Event>) {
        if self.state.phase == Phase::ScreenClear {
            return;
        }
        self.state.phase = Phase::ScreenClear;
        events.push(Event::ScreenCleared);
        if self.state.screen == ScreenKind::Synthetic {
            self.state.done = true;
        } else {
            self.state.done = false;
            self.state.transition_step = 22;
            self.state.clear_stage = 0;
            self.state.clear_timer = 0;
            self.state.clear_countdown = 0;
            self.state.transition_reset = 0;
        }
    }

    pub(crate) fn update_screen_clear(&mut self, events: &mut Vec<Event>) {
        match self.state.transition_step {
            22 => self.step_clear_celebration(events),
            8 => self.step_how_high(),
            10 => self.step_screen_load(),
            11 => self.step_ready(),
            _ => {}
        }
    }

    fn enter_clear_stage(&mut self, stage: u8) {
        let stages = clear_stages(self.state.screen);
        let Some(&(duration, timer_start)) = stages.get(stage.saturating_sub(1) as usize) else {
            return;
        };
        self.state.clear_stage = stage;
        self.state.clear_countdown = duration;
        self.state.clear_timer = timer_start;
    }

    fn step_clear_celebration(&mut self, events: &mut Vec<Event>) {
        if self.state.clear_stage == 0 {
            self.enter_clear_stage(1);
            return;
        }
        let stages = clear_stages(self.state.screen);
        let stage_index = self.state.clear_stage.saturating_sub(1) as usize;
        let timer_start = stages.get(stage_index).map(|&(_, timer)| timer).unwrap_or(0);
        if self.state.clear_countdown > 1 {
            self.state.clear_countdown -= 1;
            self.state.clear_timer = if timer_start > 0 {
                self.state.clear_countdown as u8
            } else {
                0
            };
            return;
        }
        let next = self.state.clear_stage + 1;
        if next as usize > stages.len() {
            self.begin_step8(events);
        } else {
            self.enter_clear_stage(next);
        }
    }

    fn begin_step8(&mut self, events: &mut Vec<Event>) {
        let old_level = self.state.level;
        let order_len = screen_order(old_level).len();
        let next_position = self.state.screen_position as usize + 1;
        if next_position >= order_len {
            self.state.level = old_level.wrapping_add(1);
            self.state.screen_position = 0;
        } else {
            self.state.screen_position = next_position as u8;
        }
        let level = self.state.level;
        let position = self.state.screen_position;
        self.state.screen = screen_order(level)[position as usize];
        self.state.screen_pointer = screen_pointer(level, position);
        self.state.height = position.min(5);
        let bonus = self.state.bonus_left as u32 * 100;
        self.state.score = self.state.score.saturating_add(bonus);
        if !self.state.extra_life_awarded && self.state.score >= self.scene.extra_life_score {
            self.state.extra_life_awarded = true;
            self.state.lives = self.state.lives.saturating_add(1);
            events.push(Event::ExtraLife);
        }
        self.state.transition_step = 8;
        self.state.clear_stage = 0;
        self.state.clear_timer = if level != old_level { 224 } else { 48 };
        self.state.clear_countdown = self.state.clear_timer as u16;
        self.state.transition_reset = 0;
    }

    fn step_how_high(&mut self) {
        if self.state.clear_countdown > 1 {
            self.state.clear_countdown -= 1;
            self.state.clear_timer = self.state.clear_countdown as u8;
            return;
        }
        self.state.transition_step = 10;
        self.state.height = (self.state.height + 1).min(5);
        self.state.clear_stage = 0;
        self.state.clear_countdown = 160;
        self.state.clear_timer = 160;
        self.state.transition_reset = 0;
    }

    fn step_screen_load(&mut self) {
        if self.state.transition_reset == 0 {
            if self.state.clear_countdown > 1 {
                self.state.clear_countdown -= 1;
                self.state.clear_timer = self.state.clear_countdown as u8;
                return;
            }
            if self.state.clear_countdown == 1 {
                self.state.clear_countdown = 0;
                self.state.clear_timer = 0;
                return;
            }
            self.reset_frame_one();
            self.state.transition_reset = if self.state.screen == ScreenKind::Rivets {
                2
            } else {
                1
            };
            return;
        }
        if self.state.transition_reset == 1 {
            self.reset_frame_two();
            self.state.transition_reset = 2;
            return;
        }
        self.begin_step11();
    }

    fn reset_frame_one(&mut self) {
        self.state.bonus_start = 0;
        self.state.bonus_left = 0;
        self.state.blue_bonus = 0;
        self.state.bonus_timer = 0;
        self.state.mario = dead_mario();
        if self.state.screen != ScreenKind::Barrels {
            self.state.difficulty = 0;
            self.state.difficulty_counter = 0;
            self.state.fire_counter = 0;
            self.clear_screen_objects();
        }
    }

    fn reset_frame_two(&mut self) {
        self.state.mario = dead_mario();
        self.clear_screen_objects();
        self.state.difficulty = 0;
        self.state.difficulty_counter = 0;
        self.state.fire_counter = 0;
        if self.state.screen != ScreenKind::Barrels {
            self.init_screen_objects();
        }
    }

    fn begin_step11(&mut self) {
        self.state.transition_step = 11;
        self.state.clear_stage = 0;
        self.state.clear_timer = 64;
        self.state.clear_countdown = 64;
        self.state.transition_reset = 0;
        self.state.mario = dead_mario();
        self.init_screen_objects();
        self.state.difficulty = self.state.level.clamp(1, 5);
        if self.state.screen == ScreenKind::Elevators {
            self.state.difficulty_counter = 1;
            self.state.fire_counter = 1;
        } else {
            self.state.difficulty_counter = 0;
            self.state.fire_counter = 0;
        }
    }

    fn step_ready(&mut self) {
        if self.state.clear_countdown > 1 {
            self.state.clear_countdown -= 1;
            self.state.clear_timer = self.state.clear_countdown as u8;
            return;
        }
        self.state.transition_step = 0;
        self.state.clear_stage = 0;
        self.state.clear_timer = 0;
        self.state.clear_countdown = 0;
        self.state.transition_reset = 0;
        self.state.phase = Phase::Playing;
        self.state.done = false;
        self.state.mario = MarioState::at(self.scene.spawn.x, self.scene.spawn.y);
        self.state.latched_action = Action::Noop;
    }

    fn clear_screen_objects(&mut self) {
        self.state.barrels = Vec::new();
        self.state.oil_lit = false;
        self.state.throw_wanted = false;
        self.state.throwing = false;
        self.state.next_barrel = 0;
        self.state.fireballs = Vec::new();
        self.state.hammers = Vec::new();
        self.state.rivets_left = 0;
        self.state.rivet_present = Vec::new();
        self.state.rivet_items = Vec::new();
        self.state.freeze_timer = 0;
        self.state.hammer_timer = 0;
        self.state.pending_rivet_score = 0;
        self.state.active_hammer = None;
        self.state.belt_way = 0;
        self.state.belt_count = 0;
        self.state.middle_belt_way = 0;
        self.state.middle_belt_count = 0;
        self.state.side_ladders = Vec::new();
        self.state.pies = Vec::new();
        self.state.pie_flag = 0;
        self.state.pie_timer = 0;
        self.state.conveyor_fire_count = 0;
        self.state.conveyor_item = false;
        self.state.wave_clock = 0;
        self.state.conveyor_extra_spawned = false;
        self.state.lifts = Vec::new();
        self.state.springs = Vec::new();
        self.state.lift_timer = 0;
        self.state.spring_flag = 0;
        self.state.spring_slot = 0;
        self.state.elevator_fall_pending = false;
    }

    fn init_screen_objects(&mut self) {
        self.clear_screen_objects();
        let start = bonus_start_hundreds(self.state.level);
        self.state.bonus_start = start;
        self.state.bonus_left = start;
        self.state.blue_bonus = start.min(255) as u8;
        self.state.bonus_timer = bonus_timer_reload(self.state.level);
        self.state.bonus_timeout_active = 0;
        self.state.bonus_timeout_timer = 0;
        self.state.timeout_death = false;
        match self.state.screen {
            ScreenKind::Barrels => {
                self.state.barrels = vec![BarrelState::default(); 10];
            }
            ScreenKind::Rivets => {
                let mut fireballs = vec![FireballState::default(); 5];
                for fireball in &mut fireballs {
                    *fireball = FireballState::default();
                }
                self.state.fireballs = fireballs;
                self.state.hammers = vec![
                    HammerState::new(HAMMER_POS[0].0, HAMMER_POS[0].1),
                    HammerState::new(HAMMER_POS[1].0, HAMMER_POS[1].1),
                ];
                self.state.rivets_left = 8;
                self.state.rivet_present = vec![true; 8];
                self.state.rivet_items = vec![true; 3];
            }
            ScreenKind::Conveyors => {
                self.state.belt_way = 255;
                self.state.belt_count = 255;
                self.state.middle_belt_way = 255;
                self.state.middle_belt_count = 192;
                self.state.side_ladders = vec![
                    SideLadderState::new(SIDE_LADDER_X[0], 0),
                    SideLadderState::new(SIDE_LADDER_X[1], 16),
                ];
                self.state.pies = vec![Default::default(); 6];
                self.state.fireballs = vec![FireballState::default(); 5];
            }
            ScreenKind::Elevators => {
                let mut fireballs = vec![FireballState::default(); 5];
                fireballs[0].status = 1;
                fireballs[0].x = 88;
                fireballs[0].y = 128;
                fireballs[0].base = 128;
                fireballs[1].status = 1;
                fireballs[1].x = 235;
                fireballs[1].y = 96;
                fireballs[1].base = 96;
                self.state.fireballs = fireballs;
                self.state.lifts = vec![
                    LiftState::new(1, 55, 244),
                    LiftState::new(1, 55, 192),
                    LiftState::new(1, 55, 140),
                    LiftState::new(1, 119, 112),
                    LiftState::new(1, 119, 164),
                    LiftState::new(1, 119, 216),
                ];
                self.state.springs = vec![SpringState::default(); 10];
                self.state.lift_timer = 52;
            }
            ScreenKind::Synthetic => {}
        }
    }
}
