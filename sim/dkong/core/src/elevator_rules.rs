use crate::elevator::{
    elevator_bonus_reload, elevator_fireball_active, fire_floor_index, fire_floors,
    fire_ladder_for, SpringState, LIFT_DOWN_X, LIFT_LAND_MAX, LIFT_LAND_MIN, LIFT_TOP, LIFT_UP_X,
    LIFT_X_MAX, LIFT_X_MIN, SPRING_BOUNCE, SPRING_DROP_FROM, SPRING_END, SPRING_HIT_X,
    SPRING_HIT_Y, SPRING_TABLE_LOW, SPRING_TOP,
};
use crate::rivet::{FireballState, BOUNCE_TABLE};
use crate::rules::Sim;
use crate::scene::ScreenKind;
use crate::state::{fx_px, fx_to_px, Event, Phase};

impl Sim {
    pub(crate) fn elevator_lift_support(&self, x_fixed: i32, y_fixed: i32) -> Option<usize> {
        for (index, lift) in self.state.lifts.iter().enumerate() {
            if lift.status != 1 {
                continue;
            }
            let lx = (lift.x as i32) * 256;
            let dx = x_fixed - lx;
            if dx < LIFT_X_MIN || dx >= LIFT_X_MAX {
                continue;
            }
            let surface = ((lift.y as i32) - LIFT_TOP) * 256;
            if (y_fixed - surface).abs() <= 3 * 256 {
                return Some(index);
            }
        }
        None
    }

    pub(crate) fn elevator_lift_landing(&self, x_fixed: i32, new_y_fixed: i32) -> Option<usize> {
        for (index, lift) in self.state.lifts.iter().enumerate() {
            if lift.status != 1 {
                continue;
            }
            let lx = lift.x as i32;
            if (fx_to_px(x_fixed) - lx).abs() > 11 {
                continue;
            }
            let diff = (lift.y as i32) * 256 - new_y_fixed;
            if (LIFT_LAND_MIN..=LIFT_LAND_MAX).contains(&diff) {
                return Some(index);
            }
        }
        None
    }

    /// Landing check on the elevator screen: the fixed-point x must lie within the
    /// platform's horizontal span, not merely its floor pixel.
    pub(crate) fn elevator_landing_platform(
        &self,
        x_fixed: i32,
        old_y_px: i32,
        new_y_px: i32,
    ) -> Option<(i32, usize)> {
        let mut best: Option<(i32, usize)> = None;
        for (index, platform) in self.scene.platforms.iter().enumerate() {
            let x0 = platform.x0 as i32 * 256;
            let x1 = platform.x1 as i32 * 256;
            if x_fixed < x0 || x_fixed >= x1 {
                continue;
            }
            let y = platform.y_at(fx_to_px(x_fixed))?;
            if y < old_y_px || y >= new_y_px {
                continue;
            }
            if best.is_none_or(|(best_y, _)| y < best_y) {
                best = Some((y, index));
            }
        }
        best
    }

    /// A horizontal jump into the underside of a platform or lift bounces Mario back and
    /// stops the jump. The game checks the post-move horizontal position against integer
    /// spans, and the pre-move height against the obstacle's vertical band.
    pub(crate) fn elevator_jump_reset(&self, old_y_fixed: i32, new_x_fixed: i32, vx: i32) -> bool {
        if vx == 0 {
            return false;
        }
        let new_x_px = fx_to_px(new_x_fixed);
        for lift in &self.state.lifts {
            if lift.status != 1 {
                continue;
            }
            let lx = lift.x as i32;
            if new_x_px < lx - 11 || new_x_px > lx + 11 {
                continue;
            }
            let low = (lift.y as i32 - 9) * 256;
            let high = (lift.y as i32 + 10) * 256;
            if old_y_fixed >= low && old_y_fixed < high {
                return true;
            }
        }
        let x0 = new_x_fixed;
        for platform in &self.scene.platforms {
            let left = platform.x0 as i32 * 256;
            let right = platform.x1 as i32 * 256;
            if x0 < left || x0 >= right {
                continue;
            }
            let top = platform.y0 as i32;
            let low = top * 256;
            let high = (top + 8) * 256;
            if old_y_fixed > low && old_y_fixed < high {
                return true;
            }
        }
        false
    }

    pub(crate) fn elevator_life_clear(&mut self) {
        if self.state.screen != ScreenKind::Elevators {
            return;
        }
        self.state.mario.on_lift = false;
        self.state.mario.walk_phase = 0;
        self.state.bonus_timer = 0;
        self.state.fire_counter = 0;
        self.state.difficulty_counter = 0;
        self.state.difficulty = 0;
        self.state.lift_timer = 0;
        self.state.spring_flag = 0;
        self.state.spring_slot = 0;
        for fireball in &mut self.state.fireballs {
            *fireball = FireballState::default();
        }
    }

    pub(crate) fn elevator_reset_after_death(&mut self) {
        if self.state.screen != ScreenKind::Elevators {
            return;
        }
        self.state.bonus_start = self.scene.bonus_start_hundreds;
        self.state.bonus_left = self.scene.bonus_start_hundreds;
        self.state.blue_bonus = self.scene.bonus_start_hundreds.min(255) as u8;
        self.state.bonus_timer = elevator_bonus_reload(self.state.level);
        self.state.lift_timer = 52;
        self.state.spring_flag = 0;
        self.state.spring_slot = 0;
        for spring in &mut self.state.springs {
            *spring = SpringState::default();
        }
        for fireball in &mut self.state.fireballs {
            *fireball = FireballState::default();
        }
        for (index, lift) in self.state.lifts.iter_mut().enumerate() {
            *lift = crate::elevator::LiftState::new(if index < 3 { 1 } else { 0 }, 0, 0);
        }
    }

    pub(crate) fn elevator_start_life(&mut self) {
        if self.state.screen != ScreenKind::Elevators {
            return;
        }
        self.state.difficulty = self.state.level.clamp(1, 5);
        self.state.fire_counter = 0;
        self.state.difficulty_counter = 0;
        let initial = [
            (55, 244),
            (55, 192),
            (55, 140),
            (119, 112),
            (119, 164),
            (119, 216),
        ];
        for (index, (x, y)) in initial.into_iter().enumerate() {
            if let Some(lift) = self.state.lifts.get_mut(index) {
                *lift = crate::elevator::LiftState::new(1, x, y);
            }
        }
        for fireball in &mut self.state.fireballs {
            *fireball = FireballState::default();
        }
        if let Some(fireball) = self.state.fireballs.get_mut(0) {
            fireball.status = 1;
            fireball.x = 88;
            fireball.y = 128;
            fireball.base = 128;
        }
        if let Some(fireball) = self.state.fireballs.get_mut(1) {
            fireball.status = 1;
            fireball.x = 235;
            fireball.y = 96;
            fireball.base = 96;
        }
    }

    pub(crate) fn elevator_before_mario(&mut self) {
        if self.state.screen != ScreenKind::Elevators || self.state.phase != Phase::Playing {
            return;
        }
        self.elevator_update_fireballs();
    }

    pub(crate) fn elevator_after_mario(
        &mut self,
        _action: crate::state::Action,
        events: &mut Vec<Event>,
    ) {
        if self.state.screen != ScreenKind::Elevators || self.state.phase != Phase::Playing {
            return;
        }
        let fc = self.state.rng.frame_clock;
        if self.state.elevator_fall_pending {
            self.state.elevator_fall_pending = false;
            self.state.mario.x &= !0xFF;
            self.state.mario.y &= !0xFF;
            self.state.mario.jumping = true;
            self.state.mario.jump_frames = 0;
            self.state.mario.launch = 0;
            self.state.mario.vx = 0;
            self.state.mario.past_apex = true;
            self.state.mario.fell = false;
            self.state.mario.on_ladder = false;
            self.state.mario.on_lift = false;
            self.state.mario.takeoff_y = self.state.mario.y;
        }
        // A riding Mario's y changes on the even frame_clock frames; lifts move on odd ones.
        if self.state.mario.on_lift && !self.state.mario.jumping && !self.state.mario.on_ladder {
            if fc & 1 == 0 {
                if let Some(index) =
                    self.elevator_lift_support(self.state.mario.x, self.state.mario.y)
                {
                    if self.state.lifts[index].x as i32 == LIFT_UP_X {
                        self.state.mario.y -= fx_px(1);
                    } else {
                        self.state.mario.y += fx_px(1);
                    }
                } else {
                    self.state.mario.on_lift = false;
                    self.state.elevator_fall_pending = true;
                }
            }
        }
        if self.state.mario.fell && !self.state.mario.jumping && !self.state.mario.on_ladder {
            self.elevator_tick_bonus(events);
            if self.state.phase == Phase::Playing {
                self.die(events);
            }
            return;
        }
        self.elevator_update_springs();
        if self.state.spring_flag != 0 {
            self.state.spring_flag = 0;
            self.elevator_spawn_spring();
        }
        self.elevator_update_lifts();
        self.elevator_check_clear(events);
        if self.state.phase != Phase::Playing {
            return;
        }
        self.elevator_tick_bonus(events);
        if self.state.phase != Phase::Playing {
            return;
        }
        self.elevator_check_hits(events);
    }

    fn elevator_update_springs(&mut self) {
        for spring in &mut self.state.springs {
            if spring.status != 1 {
                continue;
            }
            let at = spring.arc.wrapping_sub(SPRING_TABLE_LOW);
            let mut falling = spring.y > (SPRING_TOP as i16) + 2
                || (at == 0 && spring.x >= SPRING_DROP_FROM as i16 && spring.x < 240);
            if falling {
                spring.y += 3;
            } else {
                spring.x = (spring.x + 2) & 0xFF;
                if (at as usize) >= SPRING_BOUNCE.len() {
                    spring.arc = SPRING_TABLE_LOW;
                    falling = spring.x >= SPRING_DROP_FROM as i16 && spring.x < 240;
                } else {
                    spring.y += SPRING_BOUNCE[at as usize] as i16;
                    spring.arc = spring.arc.wrapping_add(1);
                }
            }
            let _ = falling;
            if spring.y > SPRING_END as i16 {
                spring.status = 0;
                spring.x = 0;
                spring.y = 248;
            }
        }
    }

    fn elevator_spawn_spring(&mut self) {
        let random = self.state.rng.next_random();
        let x = (248i32 + (random & 0x0F) as i32) & 0xFF;
        let slots = if self.state.level <= 3 { 2 } else { 3 };
        let slot = (self.state.spring_slot as usize) % slots;
        self.state.spring_slot = ((slot + 1) % slots) as u8;
        if let Some(spring) = self.state.springs.get_mut(slot) {
            *spring = SpringState {
                status: 1,
                x: x as i16,
                y: SPRING_TOP as i16,
                arc: SPRING_TABLE_LOW,
            };
        }
    }

    fn elevator_update_lifts(&mut self) {
        let fc = self.state.rng.frame_clock;
        if fc & 1 != 1 {
            return;
        }
        for lift in &mut self.state.lifts {
            if lift.status != 1 {
                continue;
            }
            if lift.x as i32 == LIFT_UP_X {
                if lift.y <= 97 {
                    lift.x = LIFT_DOWN_X as i16;
                    lift.y = 96;
                } else {
                    lift.y -= 1;
                }
            } else if lift.x as i32 == LIFT_DOWN_X {
                if lift.y >= 247 {
                    lift.status = 0;
                    lift.x = LIFT_DOWN_X as i16;
                    lift.y = 248;
                } else {
                    lift.y += 1;
                }
            }
        }
        if self.state.lift_timer == 0 {
            if let Some(slot) = self.state.lifts.iter().position(|lift| lift.status == 0) {
                self.state.lifts[slot] = crate::elevator::LiftState::new(1, LIFT_UP_X, 248);
            }
            self.state.lift_timer = 51;
        } else {
            self.state.lift_timer -= 1;
        }
    }

    fn elevator_tick_bonus(&mut self, events: &mut Vec<Event>) {
        let reload = elevator_bonus_reload(self.state.level);
        if self.state.bonus_timer == 1 {
            self.state.bonus_timer = reload;
            self.state.bonus_left = self.state.bonus_left.saturating_sub(1);
            self.state.spring_flag = 3;
            if self.state.bonus_left == 0 {
                self.die(events);
            }
        } else if self.state.bonus_timer > 1 {
            self.state.bonus_timer -= 1;
        } else {
            self.state.bonus_timer = reload;
        }
    }

    fn elevator_update_fireballs(&mut self) {
        let fc = self.state.rng.frame_clock;
        let difficulty = self.state.difficulty;
        if !elevator_fireball_active(difficulty, fc) {
            return;
        }
        if fc == 1 && difficulty >= 3 && self.state.rng.random % 4 == 1 {
            for index in [1usize, 3usize] {
                if let Some(fireball) = self.state.fireballs.get_mut(index) {
                    fireball.mark = 2;
                }
            }
        }
        for index in 0..self.state.fireballs.len() {
            if self.state.fireballs[index].status == 1 {
                self.elevator_update_one_fireball(index);
            }
        }
    }

    fn elevator_update_one_fireball(&mut self, index: usize) {
        let mut fireball = self.state.fireballs[index];
        let random = self.state.rng.random;
        fireball.bob = (fireball.bob + 17) % 18;
        if fireball.ladder_top {
            fireball.ladder_top = false;
            if self.state.mario.y >= fx_px(fireball.base as i32) {
                fireball.frozen = 255;
            } else {
                fireball.mark = 0;
                if fireball.wait == 0 {
                    fireball.way = if random & 1 == 1 { 1 } else { 0 };
                    fireball.wait = 42;
                } else {
                    fireball.wait -= 1;
                }
            }
            fireball.y = fireball.base + BOUNCE_TABLE[fireball.bob as usize] as i16;
            self.state.fireballs[index] = fireball;
            return;
        }
        if fireball.frozen > 0 {
            fireball.frozen -= 1;
            if fireball.frozen == 0 {
                fireball.mark = 0;
                if fireball.wait == 0 {
                    fireball.way = if random & 1 == 1 { 1 } else { 0 };
                    fireball.wait = 42;
                } else {
                    fireball.wait -= 1;
                }
            }
            fireball.y = fireball.base + BOUNCE_TABLE[fireball.bob as usize] as i16;
            self.state.fireballs[index] = fireball;
            return;
        }
        let slot = if index == 1 { 1 } else { 0 };
        match fireball.way {
            0 | 1 | 2 => {
                if fireball.wait == 0 {
                    fireball.way = if random & 1 == 1 { 1 } else { 0 };
                    fireball.wait = 42;
                } else {
                    fireball.wait -= 1;
                }
                if !(fireball.way == 0 && fireball.mark == 2) {
                    let base_y = fireball.base as i32;
                    let floor = fire_floor_index(slot, base_y);
                    let (floor_name, _fy, low, high) = fire_floors(slot)[floor];
                    let x = fireball.x as i32;
                    let would_move = match fireball.way {
                        1 | 2 => true,
                        0 => random % 4 != 0,
                        _ => false,
                    };
                    if would_move {
                        fireball.anim = (fireball.anim + 2) % 3;
                    }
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
                    if !turned
                        && matches!(fireball.way, 1 | 2)
                        && (fireball.mark == 2 || random % 4 == 0)
                    {
                        let up = fire_ladder_for(slot, floor_name, x, true);
                        let down = fire_ladder_for(slot, floor_name, x, false);
                        if let Some((_lx, _foot, top)) = up {
                            let dest = fire_floors(slot)[fire_floor_index(
                                slot,
                                fire_floors(slot)
                                    .iter()
                                    .find(|f| f.0 == top)
                                    .map(|f| f.1)
                                    .unwrap_or(0),
                            )]
                            .1;
                            fireball.way = 8;
                            fireball.end = (dest + 8) as u8;
                            fireball.climb = (fireball.climb + 2) % 3;
                            if fireball.climb == 2 {
                                fireball.base -= 1;
                            }
                            took_ladder = true;
                        } else if let Some((_lx, foot, _top)) = down {
                            let dest = fire_floors(slot)[fire_floor_index(
                                slot,
                                fire_floors(slot)
                                    .iter()
                                    .find(|f| f.0 == foot)
                                    .map(|f| f.1)
                                    .unwrap_or(0),
                            )]
                            .1;
                            fireball.end = (dest + 8) as u8;
                            if base_y < fx_to_px(self.state.mario.y) {
                                fireball.way = 4;
                                fireball.base += 1;
                                took_ladder = true;
                            }
                        }
                    }
                    if !turned && !took_ladder && would_move {
                        match fireball.way {
                            1 => fireball.x += 1,
                            2 | 0 => fireball.x -= 1,
                            _ => {}
                        }
                    }
                }
            }
            8 => {
                fireball.anim = (fireball.anim + 2) % 3;
                let target = fireball.end as i32 - 8;
                if fireball.base as i32 <= target {
                    fireball.way = 0;
                    fireball.x -= 1;
                    if fireball.mark == 2 {
                        fireball.ladder_top = true;
                    }
                } else {
                    fireball.climb = (fireball.climb + 2) % 3;
                    if fireball.climb == 2 {
                        fireball.base -= 1;
                    }
                }
            }
            4 => {
                fireball.anim = (fireball.anim + 2) % 3;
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
        fireball.y = fireball.base + BOUNCE_TABLE[fireball.bob as usize] as i16;
        self.state.fireballs[index] = fireball;
    }

    fn elevator_check_hits(&mut self, events: &mut Vec<Event>) {
        if !self.state.mario.alive {
            return;
        }
        let mx = fx_to_px(self.state.mario.x);
        let my = fx_to_px(self.state.mario.y);
        let spring_hit = self.state.springs.iter().any(|spring| {
            spring.status == 1
                && (spring.x as i32 - mx).abs() <= SPRING_HIT_X
                && (spring.y as i32 - my).abs() <= SPRING_HIT_Y
        });
        if spring_hit {
            self.die(events);
            return;
        }
        let fire_hit = self.state.fireballs.iter().any(|fireball| {
            fireball.status == 1
                && (fireball.x as i32 - mx).abs() <= 6
                && (fireball.y as i32 - my).abs() <= 7
        });
        if fire_hit {
            self.die(events);
        }
    }

    fn elevator_check_clear(&mut self, events: &mut Vec<Event>) {
        if fx_to_px(self.state.mario.y) <= 48 {
            self.state.phase = Phase::ScreenClear;
            self.state.done = true;
            events.push(Event::ScreenCleared);
        }
    }
}
