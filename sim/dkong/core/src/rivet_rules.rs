use crate::rivet::{
    floor_at_y, floor_index, ladders, rivet_bit, update_mask, FireballState, HammerState,
    FIRE_HIT_X, FIRE_HIT_Y, FIRE_X, FLOOR_Y, GAP_LEFT, GAP_RIGHT, HAMMER_HIT_DX,
    HAMMER_HIT_DY, HAMMER_POS, HAMMER_SMASH_FREEZE, HAMMER_TICKS, KONG_X, PICK_EVERY, RIVET_X,
    SPAWN_LEFT_X, SPAWN_RIGHT_X,
};
use crate::rules::Sim;
use crate::scene::ScreenKind;
use crate::state::{fx_to_px, Action, Event, MarioState, Phase};

const SPAWN_FLOOR_FROM_RIGHT: [usize; 8] = [0, 0, 2, 2, 1, 1, 3, 3];
const SPAWN_FLOOR_FROM_LEFT: [usize; 8] = [1, 1, 2, 2, 3, 3, 0, 0];

impl Sim {
    pub(crate) fn mario_platform_below(
        &self,
        x_px: i32,
        from_y_px: i32,
        max_drop: i32,
    ) -> Option<(i32, usize)> {
        let (y, index) = self.scene.platform_below(x_px, from_y_px, max_drop)?;
        if self.rivet_gap_at(x_px, y) {
            return None;
        }
        Some((y, index))
    }

    pub(crate) fn mario_landing_platform(
        &self,
        x_px: i32,
        old_y_px: i32,
        new_y_px: i32,
    ) -> Option<(i32, usize)> {
        let mut best: Option<(i32, usize)> = None;
        for (index, platform) in self.scene.platforms.iter().enumerate() {
            let Some(y) = platform.y_at(x_px) else {
                continue;
            };
            if y < old_y_px || y >= new_y_px {
                continue;
            }
            if self.rivet_gap_at(x_px, y) {
                continue;
            }
            if best.is_none_or(|(best_y, _)| y < best_y) {
                best = Some((y, index));
            }
        }
        best
    }

    pub(crate) fn rivet_gap_at(&self, x_px: i32, floor_y: i32) -> bool {
        if self.state.screen != ScreenKind::Rivets {
            return false;
        }
        let Some(floor) = floor_index(floor_y) else {
            return false;
        };
        if !(1..=4).contains(&floor) {
            return false;
        }
        let index = if x_px == RIVET_X[0] {
            0
        } else if x_px == RIVET_X[1] {
            1
        } else {
            return false;
        };
        let bit = rivet_bit(floor, index);
        !self.state.rivet_present.get(bit).copied().unwrap_or(true)
    }

    fn rivet_active_hammer(&self) -> Option<usize> {
        self.state
            .active_hammer
            .or_else(|| self.state.hammers.iter().position(|hammer| hammer.used))
    }

    pub(crate) fn rivet_before_mario(&mut self, events: &mut Vec<Event>) -> bool {
        if self.state.pending_rivet_score > 0 {
            let points = std::mem::take(&mut self.state.pending_rivet_score);
            self.add_score(0, points, events);
        }
        if self.state.phase != Phase::Playing {
            return true;
        }
        if self.state.mario.hammer {
            if let Some(index) = self.rivet_active_hammer() {
                let hammer = self.state.hammers[index];
                let mut mut_hit = self.state.fireballs.iter_mut().find(|fireball| {
                    fireball.status == 1
                        && (fireball.x as i32 - hammer.x as i32).abs() <= HAMMER_HIT_DX
                        && (fireball.y as i32 - hammer.y as i32).abs() <= HAMMER_HIT_DY
                });
                if let Some(fireball) = mut_hit.as_mut() {
                    fireball.status = 0;
                    self.state.freeze_timer = HAMMER_SMASH_FREEZE;
                    self.state.pending_rivet_score += 300;
                    return true;
                }
            }
        }
        self.rivet_tick_bonus(events);
        self.state.phase != Phase::Playing
    }

    fn rivet_tick_bonus(&mut self, events: &mut Vec<Event>) {
        let reload = crate::level::bonus_timer_reload(self.state.level);
        if self.state.bonus_timer == 0 {
            self.state.bonus_timer = reload;
        }
        self.state.bonus_timer -= 1;
        if self.state.bonus_timer == 0 {
            self.state.bonus_timer = reload;
            self.state.bonus_left = self.state.bonus_left.saturating_sub(1);
            if self.state.bonus_left == 0 {
                self.die(events);
            }
        }
    }

    pub(crate) fn rivet_after_mario(
        &mut self,
        old_x_px: i32,
        _old_y_px: i32,
        action: Action,
        events: &mut Vec<Event>,
    ) {
        if self.state.phase != Phase::Playing || !self.state.mario.alive {
            return;
        }
        let new_x_px = fx_to_px(self.state.mario.x);
        let new_y_px = fx_to_px(self.state.mario.y);
        let floor = floor_at_y(new_y_px);
        if floor == 4 && new_x_px >= KONG_X.0 && new_x_px <= KONG_X.1 {
            self.die(events);
            return;
        }
        for (index, &(item_x, item_y)) in [(219, 200), (51, 80), (147, 240)].iter().enumerate() {
            if (new_x_px, new_y_px) == (item_x, item_y)
                && self.state.rivet_items.get(index).copied().unwrap_or(false)
            {
                self.state.rivet_items[index] = false;
                self.state.pending_rivet_score += 300;
            }
        }
        self.rivet_pickup_hammer();
        self.rivet_update_hammer();
        self.rivet_update_fireballs(action);
        if (1..=4).contains(&floor) && old_x_px != new_x_px {
            for (index, &rivet_x) in RIVET_X.iter().enumerate() {
                if old_x_px == rivet_x && new_x_px != rivet_x {
                    let bit = rivet_bit(floor, index);
                    if self
                        .state
                        .rivet_present
                        .get_mut(bit)
                        .is_some_and(|present| *present)
                    {
                        self.state.rivet_present[bit] = false;
                        self.state.rivets_left = self.state.rivets_left.saturating_sub(1);
                        self.state.pending_rivet_score += 100;
                    }
                }
            }
        }
        self.rivet_check_jump_scores(action);
        self.rivet_check_hits(events);
        if self.state.rivets_left == 0 && self.state.phase == Phase::Playing {
            self.start_screen_clear(events);
        }
    }

    fn rivet_pickup_hammer(&mut self) {
        if !self.state.mario.jumping || self.state.mario.jump_frames != 19 {
            return;
        }
        let mx = fx_to_px(self.state.mario.x);
        let my = fx_to_px(self.state.mario.y);
        if self.state.active_hammer.is_some() || self.state.mario.hammer {
            return;
        }
        for index in 0..self.state.hammers.len() {
            let hammer = self.state.hammers[index];
            if !hammer.there || hammer.used {
                continue;
            }
            let hx = hammer.x as i32;
            let hy = hammer.y as i32;
            if (-5..=6).contains(&(mx - hx)) && (my - hy).abs() <= 15 {
                self.state.hammers[index].used = true;
                self.state.hammers[index].x = mx as i16;
                self.state.hammers[index].y = (my - 16) as i16;
                self.state.active_hammer = Some(index);
                return;
            }
        }
    }

    fn rivet_update_hammer(&mut self) {
        let Some(index) = self.rivet_active_hammer() else {
            return;
        };
        let mx = fx_to_px(self.state.mario.x);
        let my = fx_to_px(self.state.mario.y);
        if !self.state.mario.hammer {
            if !self.state.mario.jumping
                && !self.state.mario.on_ladder
                && self.state.mario.landing == 0
            {
                self.state.mario.hammer = true;
                self.state.hammer_timer = 1;
                let hammer = &mut self.state.hammers[index];
                hammer.x = mx as i16;
                hammer.y = (my - 16) as i16;
                return;
            } else {
                let hammer = &mut self.state.hammers[index];
                hammer.x = mx as i16;
                hammer.y = (my - 16) as i16;
                return;
            }
        }
        if self.state.mario.hammer {
            self.state.hammer_timer = self.state.hammer_timer.saturating_add(1);
            if self.state.hammer_timer >= HAMMER_TICKS {
                self.state.mario.hammer = false;
                self.state.hammer_timer = 0;
                self.state.active_hammer = None;
                let hammer = &mut self.state.hammers[index];
                hammer.there = false;
                hammer.used = false;
                hammer.x = 0;
                return;
            }
            let timer = self.state.hammer_timer;
            let swing = (timer.saturating_sub(1) % 16) >= 8;
            let facing_right = self.state.mario.facing == crate::state::Facing::Right;
            let hammer = &mut self.state.hammers[index];
            if swing {
                hammer.x = (mx + if facing_right { 16 } else { -16 }) as i16;
                hammer.y = my as i16;
            } else {
                hammer.x = mx as i16;
                hammer.y = (my - 16) as i16;
            }
        }
    }

    fn rivet_update_fireballs(&mut self, _action: Action) {
        let frame_clock = self.state.rng.frame_clock;
        let difficulty = self.state.difficulty;
        if update_mask(difficulty, frame_clock) {
            for index in 0..self.state.fireballs.len() {
                if self.state.fireballs[index].status == 1 {
                    self.rivet_update_one_fireball(index);
                }
            }
            if self.state.spawn_pending {
                if let Some(slot) = self
                    .state
                    .fireballs
                    .iter()
                    .position(|fireball| fireball.status == 0)
                {
                    self.rivet_spawn_fireball(slot);
                }
                self.state.spawn_pending = false;
            }
        }
        if self.state.rng.frame_clock == 0 {
            self.state.spawn_pending = true;
        }
    }

    fn rivet_update_one_fireball(&mut self, index: usize) {
        let mut fireball = self.state.fireballs[index];
        fireball.bob = (fireball.bob + 17) % 18;
        let random = self.state.rng.random;
        let mario_floor = floor_at_y(fx_to_px(self.state.mario.y));
        match fireball.way {
            0 | 1 | 2 => {
                if fireball.wait == 0 {
                    fireball.way = if random & 1 == 1 { 1 } else { 0 };
                    fireball.wait = PICK_EVERY;
                } else {
                    fireball.wait -= 1;
                }
                let floor = floor_at_y(fireball.base as i32);
                let x = fireball.x as i32;
                let (mut low, mut high) = FIRE_X[floor];
                if floor >= 1 {
                    for (gap_index, &gap) in RIVET_X.iter().enumerate() {
                        let bit = rivet_bit(floor, gap_index);
                        if !self.state.rivet_present.get(bit).copied().unwrap_or(true) {
                            if x < gap {
                                high = high.min(gap - GAP_LEFT);
                            } else {
                                low = low.max(gap + GAP_RIGHT);
                            }
                        }
                    }
                }
                let would_move = match fireball.way {
                    1 | 2 => true,
                    0 => random % 4 != 0,
                    _ => false,
                };
                let mut turned = false;
                if would_move {
                    if fireball.way == 1 && x >= high {
                        fireball.way = 2;
                        turned = true;
                    } else if matches!(fireball.way, 0 | 2) && x <= low {
                        fireball.way = 1;
                        turned = true;
                    }
                }
                let mut took_ladder = false;
                if !turned && matches!(fireball.way, 1 | 2) && random % 4 == 0 {
                    let x_at = x;
                    if floor < 4 && ladders(floor).contains(&x_at) {
                        let dest = FLOOR_Y[floor + 1];
                        fireball.way = 8;
                        fireball.end = (dest + 8) as u8;
                        fireball.climb = (fireball.climb + 2) % 3;
                        if fireball.climb == 2 {
                            fireball.base -= 1;
                        }
                        took_ladder = true;
                    } else if floor > 0 && ladders(floor - 1).contains(&x_at) {
                        let dest = FLOOR_Y[floor - 1];
                        fireball.end = (dest + 8) as u8;
                        if floor > mario_floor {
                            fireball.way = 4;
                            fireball.base += 1;
                            took_ladder = true;
                        }
                    }
                }
                if !turned && !took_ladder && would_move {
                    match fireball.way {
                        1 => fireball.x += 1,
                        2 => fireball.x -= 1,
                        0 => fireball.x -= 1,
                        _ => {}
                    }
                }
            }
            8 => {
                let target = fireball.end as i32 - 8;
                if fireball.base as i32 <= target {
                    fireball.way = 0;
                    fireball.x -= 1;
                } else {
                    fireball.climb = (fireball.climb + 2) % 3;
                    if fireball.climb == 2 {
                        fireball.base -= 1;
                    }
                }
            }
            4 => {
                let target = fireball.end as i32 - 8;
                if fireball.base as i32 >= target {
                    fireball.way = 0;
                    fireball.x -= 1;
                } else {
                    fireball.base += 1;
                }
            }
            _ => {}
        }
        fireball.y = fireball.base + self.scene.tables.fireball_bob[fireball.bob as usize] as i16;
        self.state.fireballs[index] = fireball;
    }

    fn rivet_spawn_fireball(&mut self, slot: usize) {
        let mario_x = fx_to_px(self.state.mario.x);
        let idle = self.state.rng.idle_loops;
        let from_right = mario_x < 128;
        let floor = if from_right {
            SPAWN_FLOOR_FROM_RIGHT[(idle & 7) as usize]
        } else {
            SPAWN_FLOOR_FROM_LEFT[(idle & 7) as usize]
        };
        let x = if from_right {
            SPAWN_RIGHT_X[floor]
        } else {
            SPAWN_LEFT_X[floor]
        };
        let y = FLOOR_Y[floor];
        let fireball = &mut self.state.fireballs[slot];
        fireball.status = 1;
        fireball.x = x as i16;
        fireball.y = y as i16;
        fireball.way = 0;
        fireball.base = y as i16;
    }

    fn rivet_check_jump_scores(&mut self, action: Action) {
        if self.state.mario.jump_frames != 20 || self.state.mario.jump_scored {
            return;
        }
        let mx = fx_to_px(self.state.mario.x);
        let my = fx_to_px(self.state.mario.y);
        let extra = if action.horizontal() != 0 { 14 } else { 0 };
        let fire_hit = self.state.fireballs.iter().any(|fireball| {
            if fireball.status != 1 {
                return false;
            }
            let dx = fireball.x as i32 - mx;
            let dy = fireball.y as i32 - my;
            (-7 - extra..=9 + extra).contains(&dx) && (6..=20).contains(&dy)
        });
        let kong_hit = [(115, 80), (141, 80)].iter().any(|&(kx, ky)| {
            let dx = kx - mx;
            let dy = ky - my;
            (-12 - extra..=12 + extra).contains(&dx) && (0..=26).contains(&dy)
        });
        if fire_hit || kong_hit {
            self.state.mario.jump_scored = true;
            self.state.pending_rivet_score += 100;
        }
    }

    fn rivet_check_hits(&mut self, events: &mut Vec<Event>) {
        if !self.state.mario.alive {
            return;
        }
        let mx = fx_to_px(self.state.mario.x);
        let my = fx_to_px(self.state.mario.y);
        let hit = self.state.fireballs.iter().any(|fireball| {
            fireball.status == 1
                && (fireball.x as i32 - mx).abs() < FIRE_HIT_X
                && (fireball.y as i32 - my).abs() < FIRE_HIT_Y
        });
        if hit {
            self.die(events);
        }
    }

    pub(crate) fn clear_rivet_life(&mut self) {
        if self.state.screen != ScreenKind::Rivets {
            return;
        }
        for fireball in &mut self.state.fireballs {
            *fireball = FireballState::default();
        }
        self.state.rivets_left = 0;
        self.state.rivet_present = vec![false; 8];
        self.state.active_hammer = None;
        self.state.hammer_timer = 0;
        self.state.freeze_timer = 0;
        self.state.spawn_pending = false;
        self.state.pending_rivet_score = 0;
        self.state.rivet_items = vec![true; 3];
        self.state.fire_counter = 0;
        self.state.difficulty_counter = 0;
        self.state.difficulty = 0;
        self.state.bonus_timer = 0;
    }

    pub(crate) fn reset_rivet_after_death(&mut self) {
        if self.state.screen != ScreenKind::Rivets {
            return;
        }
        for fireball in &mut self.state.fireballs {
            *fireball = FireballState::default();
        }
        self.state.hammers = vec![
            HammerState::new(HAMMER_POS[0].0, HAMMER_POS[0].1),
            HammerState::new(HAMMER_POS[1].0, HAMMER_POS[1].1),
        ];
        self.state.rivets_left = 8;
        self.state.rivet_present = vec![true; 8];
        self.state.active_hammer = None;
        self.state.hammer_timer = 0;
        self.state.freeze_timer = 0;
        self.state.spawn_pending = false;
        self.state.pending_rivet_score = 0;
        self.state.rivet_items = vec![true; 3];
        self.state.fire_counter = 0;
        self.state.difficulty_counter = 0;
        self.state.difficulty = self.state.level.clamp(1, 5);
        self.state.bonus_start = self.scene.bonus_start_hundreds;
        self.state.bonus_left = self.scene.bonus_start_hundreds;
        self.state.blue_bonus = self.scene.bonus_start_hundreds.min(255) as u8;
        self.state.bonus_timer = crate::level::bonus_timer_reload(self.state.level);
    }
}

fn _unused(_: &MarioState) {}
