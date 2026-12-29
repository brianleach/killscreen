use crate::barrel::BarrelScene;
use crate::rules::Sim;
use crate::scene::Ladder;
use crate::state::{Action, Event, Fix, FX_ONE, fx_px, fx_to_px};

const RIGHT_TURN: i32 = 228;
const RIGHT_DRIFT: i32 = 237;
const RIGHT_LANDING: i32 = 211;
const LEFT_TURN: i32 = 26;
const LEFT_DRIFT: i32 = 16;
const LEFT_LANDING: i32 = 42;
const BARREL_Y_OFFSET: i32 = 3;
const OIL_DRUM_X: i32 = 42;
const WILD_RELEASE_X: i32 = 59;
const WILD_RELEASE_Y: i32 = 77;
const PLAIN_RELEASE_X: i32 = 89;
const PLAIN_RELEASE_Y: i32 = 78;
const WILD_BLUE_THROW_FRAMES: u8 = 25;
const WILD_THROW_FRAMES: u8 = 48;
const PLAIN_THROW_FRAMES: u8 = 96;
const WILD_BOUNCE_MIN_FALL: i32 = 24;
const MOTION8_LAUNCH_A: Fix = -16;
const MOTION8_BOUNCE_1: Fix = 104;
const MOTION8_BOUNCE_2: Fix = 42;
const WILD_BOTTOM_BOUNCE_1: Fix = 176;
const WILD_BOTTOM_BOUNCE_2: Fix = 52;
const DRIFT_RIGHT: Fix = 96;
const DRIFT_LEFT: Fix = -96;
const ROLL_SPEED: Fix = 256;
const BARREL_SCORE_X: i32 = 6;
const BARREL_SCORE_Y_MAX: i32 = 20;
const BARREL_HIT_X: i32 = 6;
const BARREL_HIT_Y: i32 = 7;

fn air_step(y: &mut Fix, launch: Fix, air: &mut u8) {
    let n = *air as i32;
    *y -= launch;
    *y += (2 * n + 1) * 8;
    *air = air.wrapping_add(1);
}

impl Sim {
    pub(crate) fn update_barrel_screen(&mut self, action: Action, events: &mut Vec<Event>) {
        let Some(scene) = self.scene.barrel.clone() else {
            return;
        };
        let timeout_due = self.state.bonus_timeout_active == 3;
        self.update_barrel_timeout(events);
        if self.state.phase != crate::state::Phase::Playing {
            return;
        }
        let released_slot = self.update_throws(&scene, action, events);
        let count = self.state.barrels.len();
        for index in 0..count {
            if Some(index) == released_slot {
                continue;
            }
            let barrel = self.state.barrels[index].clone();
            if barrel.status != 1 {
                continue;
            }
            if barrel.wild {
                self.update_wild_barrel(index, &scene);
            } else if barrel.bounce_stage == 4 || barrel.bounce_stage == 5 {
                self.update_wild_bottom(index, &scene);
            } else if barrel.motion & 1 != 0 {
                self.update_ladder_barrel(index, &scene);
            } else if barrel.motion & 8 != 0 {
                self.update_motion8_barrel(index, &scene);
            } else if barrel.motion & 6 != 0 {
                self.update_rolling_barrel(index, &scene, action);
            }
        }
        self.check_barrel_scores();
        self.check_barrel_hits(events);
        if timeout_due && self.state.phase == crate::state::Phase::Playing {
            self.die_timeout(events);
        }
    }

    fn update_barrel_timeout(&mut self, _events: &mut Vec<Event>) {
        if self.state.bonus_timeout_active == 2 {
            self.state.bonus_timeout_timer =
                self.state.bonus_timeout_timer.wrapping_sub(1);
            if self.state.bonus_timeout_timer == 0 {
                self.state.bonus_timeout_active = 3;
            }
        }
    }

    fn free_barrel_slot(&self) -> Option<usize> {
        self.state.barrels.iter().position(|b| b.status == 0)
    }

    fn update_throws(&mut self, scene: &BarrelScene, action: Action, _events: &mut Vec<Event>) -> Option<usize> {
        let mut started = false;
        let mut released_slot = None;
        if !self.state.throwing {
            if self.state.throw_wanted {
                if let Some(slot) = self.free_barrel_slot() {
                    let wild = self.state.next_barrel & 1 != 0;
                    self.state.barrels[slot].status = 2;
                    self.state.barrels[slot].x &= 0xFF;
                    self.state.barrels[slot].throw_wild = wild;
                    self.state.barrels[slot].throw_timer = if wild {
                        if self.state.next_barrel & 0x80 != 0 {
                            WILD_BLUE_THROW_FRAMES
                        } else {
                            WILD_THROW_FRAMES
                        }
                    } else {
                        PLAIN_THROW_FRAMES
                    };
                    self.state.throwing = true;
                    let before = self.state.bonus_left;
                    self.state.bonus_left = self.state.bonus_left.saturating_sub(1);
                    if before > 0 && self.state.bonus_left == 0 {
                        self.state.bonus_timeout_active = 2;
                        self.state.bonus_timeout_timer = 0;
                    }
                    started = true;
                }
            } else {
                let throws_started = self
                    .state
                    .bonus_start
                    .saturating_sub(self.state.bonus_left);
                if throws_started < 3 {
                    if throws_started == 0 {
                        let blue = self.state.bonus_left == self.state.blue_bonus as u16;
                        if blue {
                            self.state.blue_bonus = self.state.blue_bonus.wrapping_sub(8);
                        }
                        self.state.next_barrel = if blue { 0x81 } else { 1 };
                    }
                    self.state.throw_wanted = true;
                } else if self.state.bonus_left > 0
                    && self.free_barrel_slot().is_some()
                    && self.throw_window()
                {
                    let blue = self.state.bonus_left == self.state.blue_bonus as u16;
                    if blue {
                        self.state.blue_bonus = self.state.blue_bonus.wrapping_sub(8);
                    }
                    let roll = self.state.rng.next_random();
                    let wild = (roll & 0x0F) == 0;
                    self.state.next_barrel =
                        if blue { 0x80 } else { 0 } | if wild { 1 } else { 0 };
                    self.state.throw_wanted = true;
                }
            }
        } else {
            let slot = self.state.barrels.iter().position(|b| b.status == 2);
            if let Some(index) = slot {
                if self.state.barrels[index].throw_timer > 0 {
                    self.state.barrels[index].throw_timer -= 1;
                }
                if self.state.barrels[index].throw_timer == 0 {
                    self.release_barrel(index);
                    released_slot = Some(index);
                }
            } else {
                self.state.throwing = false;
            }
        }
        let _ = (scene, action, started);
        released_slot
    }

    fn throw_window(&self) -> bool {
        let frame = self.state.rng.frame_clock & 0x1F;
        if !(1..=self.state.difficulty).contains(&frame) {
            return false;
        }
        if self.state.bonus_left <= self.state.bonus_start / 2
            && self.state.rng.idle_loops & 1 == 0
        {
            return false;
        }
        true
    }

    fn release_barrel(&mut self, index: usize) {
        let wild = self.state.barrels[index].throw_wild;
        {
            let barrel = &mut self.state.barrels[index];
            barrel.status = 1;
            barrel.throw_timer = 0;
            barrel.wild = wild;
            barrel.motion = if wild { 0 } else { 2 };
            barrel.launch = 0;
            barrel.air = 0;
            barrel.bounce_stage = 0;
            if wild {
                barrel.x = (barrel.x & 0xFF) | fx_px(WILD_RELEASE_X);
                barrel.y = (barrel.y & 0xFF) | fx_px(WILD_RELEASE_Y);
                barrel.speed = 0;
            } else {
                barrel.x = (barrel.x & 0xFF) | fx_px(PLAIN_RELEASE_X);
                barrel.y = (barrel.y & 0xFF) | fx_px(PLAIN_RELEASE_Y);
                barrel.speed = 0;
            }
        }
        self.state.throwing = false;
        let throws_started = self
            .state
            .bonus_start
            .saturating_sub(self.state.bonus_left);
        if throws_started == 1 {
            self.state.next_barrel = 2;
            self.state.throw_wanted = true;
        } else if throws_started == 2 {
            self.state.next_barrel = 0;
            self.state.throw_wanted = true;
        } else {
            self.state.throw_wanted = false;
        }
    }

    fn update_wild_barrel(&mut self, index: usize, scene: &BarrelScene) {
        let old_y_px = fx_to_px(self.state.barrels[index].y);
        let x_px;
        let new_y_px;
        {
            let barrel = &mut self.state.barrels[index];
            barrel.x += barrel.speed;
            air_step(&mut barrel.y, barrel.launch, &mut barrel.air);
            x_px = fx_to_px(barrel.x);
            new_y_px = fx_to_px(barrel.y);
        }
        if x_px < 7 || x_px > 248 {
            self.remove_offscreen(index);
            return;
        }
        let last = self.state.barrels[index].last_girder_y as i32;
        if new_y_px >= last + WILD_BOUNCE_MIN_FALL {
            let mut hit: Option<(usize, i32)> = None;
            for girder in 0..scene.girders.len() {
                let Some(surface) = scene.surface_y(girder, x_px) else {
                    continue;
                };
                let target = surface + BARREL_Y_OFFSET;
                if target < last + WILD_BOUNCE_MIN_FALL || target >= new_y_px {
                    continue;
                }
                if hit.is_none_or(|(_, best)| target < best) {
                    hit = Some((girder, target));
                }
            }
            if let Some((_, target)) = hit {
                if target >= 224 {
                    let barrel = &mut self.state.barrels[index];
                    barrel.wild = false;
                    barrel.motion = 0;
                    barrel.launch = WILD_BOTTOM_BOUNCE_1;
                    barrel.air = 0;
                    barrel.speed = -ROLL_SPEED;
                    barrel.x &= !0xFF;
                    barrel.y = fx_px(target);
                    barrel.bounce_stage = 4;
                } else {
                    let speed = self.wild_bounce_speed(x_px);
                    let barrel = &mut self.state.barrels[index];
                    barrel.last_girder_y = target as u8;
                    barrel.air = 0;
                    barrel.x &= !0xFF;
                    barrel.y = fx_px(target);
                    barrel.speed = speed;
                }
            }
        }
        let _ = old_y_px;
    }

    fn wild_bounce_speed(&self, x_px: i32) -> Fix {
        if !self.state.oil_lit {
            match self.state.level {
                1 => 1,
                2 => 177,
                _ => 233,
            }
        } else if self.state.difficulty <= 2 {
            let r = self.state.rng.random as i32;
            if r & 1 == 1 { r } else { r - 256 }
        } else if self.state.difficulty <= 4 {
            let r = self.state.rng.random as i32;
            let mario_x = fx_to_px(self.state.mario.x);
            if mario_x >= x_px {
                256 + r
            } else {
                -256 + r
            }
        } else {
            let mario_x = fx_to_px(self.state.mario.x);
            (mario_x - x_px) * 4
        }
    }

    fn update_wild_bottom(&mut self, index: usize, scene: &BarrelScene) {
        let x_px;
        let new_y_px;
        {
            let barrel = &mut self.state.barrels[index];
            barrel.x += barrel.speed;
            air_step(&mut barrel.y, barrel.launch, &mut barrel.air);
            x_px = fx_to_px(barrel.x);
            new_y_px = fx_to_px(barrel.y);
        }
        let target = scene
            .surface_y(0, x_px)
            .map(|y| y + BARREL_Y_OFFSET);
        if let Some(target) = target {
            let stage = self.state.barrels[index].bounce_stage;
            if new_y_px > target {
                if stage == 4 {
                    let barrel = &mut self.state.barrels[index];
                    barrel.y = fx_px(target);
                    barrel.launch = WILD_BOTTOM_BOUNCE_2;
                    barrel.air = 0;
                    barrel.bounce_stage = 5;
                } else if stage == 5 {
                    let frac = self.state.barrels[index].y & 0xFF;
                    let barrel = &mut self.state.barrels[index];
                    barrel.y = fx_px(target) | frac;
                    barrel.motion = 4;
                    barrel.bounce_stage = 0;
                }
            }
        }
        if x_px < OIL_DRUM_X {
            self.state.oil_lit = true;
            self.remove_at_oil(index);
        }
    }

    fn remove_at_oil(&mut self, index: usize) {
        let barrel = &mut self.state.barrels[index];
        barrel.status = 0;
        barrel.wild = false;
        barrel.x = 0;
    }

    fn remove_offscreen(&mut self, index: usize) {
        let barrel = &mut self.state.barrels[index];
        barrel.status = 0;
        barrel.wild = false;
        barrel.x &= 0xFF;
    }

    fn update_ladder_barrel(&mut self, index: usize, scene: &BarrelScene) {
        let x_px = fx_to_px(self.state.barrels[index].x);
        let foot = self.state.barrels[index].foot as i32;
        let barrel = &mut self.state.barrels[index];
        barrel.y += FX_ONE;
        if fx_to_px(barrel.y) >= foot {
            let frac = barrel.y & 0xFF;
            barrel.y = fx_px(foot) | frac;
            barrel.motion &= !1;
            let new_girder = scene
                .girder_for_surface(x_px, foot - BARREL_Y_OFFSET)
                .unwrap_or(0);
            barrel.motion = if new_girder % 2 == 1 { 2 } else { 4 };
        }
    }

    fn update_motion8_barrel(&mut self, index: usize, scene: &BarrelScene) {
        let stage = self.state.barrels[index].bounce_stage;
        if stage == 6 {
            let x_px;
            {
                let barrel = &mut self.state.barrels[index];
                barrel.x += barrel.speed;
                air_step(&mut barrel.y, barrel.launch, &mut barrel.air);
                x_px = fx_to_px(barrel.x);
            }
            if x_px <= 7 || x_px >= 248 {
                let barrel = &mut self.state.barrels[index];
                barrel.status = 0;
                barrel.x &= 0xFF;
            }
            return;
        }
        if stage == 1 {
            let old_y_px = fx_to_px(self.state.barrels[index].y);
            let side_right = self.state.barrels[index].speed > 0;
            let x_px;
            let new_y_px;
            {
                let barrel = &mut self.state.barrels[index];
                barrel.x += barrel.speed;
                air_step(&mut barrel.y, barrel.launch, &mut barrel.air);
                x_px = fx_to_px(barrel.x);
                new_y_px = fx_to_px(barrel.y);
            }
            let mut hit: Option<i32> = None;
            for girder in 0..scene.girders.len() {
                let Some(surface) = scene.surface_y(girder, x_px) else {
                    continue;
                };
                let target = surface + BARREL_Y_OFFSET;
                if target <= old_y_px || target >= new_y_px {
                    continue;
                }
                if hit.is_none_or(|best| target < best) {
                    hit = Some(target);
                }
            }
            if let Some(target) = hit {
                let end_surface = self.state.barrels[index].end_surface as i32;
                let mario_y = fx_to_px(self.state.mario.y)
                    + if self.state.mario.on_ladder { 8 } else { 0 };
                let flip = mario_y > end_surface;
                let drift = if side_right { RIGHT_DRIFT } else { LEFT_DRIFT };
                let barrel = &mut self.state.barrels[index];
                barrel.x = fx_px(drift);
                barrel.y = fx_px(target);
                barrel.launch = MOTION8_BOUNCE_1;
                barrel.air = 0;
                if flip {
                    barrel.speed = if side_right { -ROLL_SPEED } else { ROLL_SPEED };
                    barrel.bounce_stage = 2;
                } else {
                    barrel.bounce_stage = 6;
                }
            }
            return;
        }
        let side_right = self.state.barrels[index].speed < 0;
        let x_px;
        let new_y_px;
        {
            let barrel = &mut self.state.barrels[index];
            barrel.x += barrel.speed;
            air_step(&mut barrel.y, barrel.launch, &mut barrel.air);
            x_px = fx_to_px(barrel.x);
            new_y_px = fx_to_px(barrel.y);
        }
        let target = scene
            .girder_for_surface(x_px, fx_to_px(self.state.barrels[index].y) - BARREL_Y_OFFSET)
            .and_then(|g| scene.surface_y(g, x_px))
            .map(|y| y + BARREL_Y_OFFSET);
        let Some(target) = target else {
            return;
        };
        let landing_x = if side_right { RIGHT_LANDING } else { LEFT_LANDING };
        let reached = if side_right {
            x_px <= landing_x
        } else {
            x_px >= landing_x
        };
        let crossing = new_y_px > target;
        if reached {
            let frac = self.state.barrels[index].y & 0xFF;
            let barrel = &mut self.state.barrels[index];
            barrel.y = fx_px(target) | frac;
            barrel.motion = if side_right { 4 } else { 2 };
            barrel.bounce_stage = 0;
        } else if crossing {
            if stage == 2 {
                let barrel = &mut self.state.barrels[index];
                barrel.y = fx_px(target);
                barrel.launch = MOTION8_BOUNCE_2;
                barrel.air = 0;
                barrel.bounce_stage = 3;
            } else {
                let frac = self.state.barrels[index].y & 0xFF;
                let barrel = &mut self.state.barrels[index];
                barrel.y = fx_px(target) | frac;
                barrel.motion = if side_right { 4 } else { 2 };
                barrel.bounce_stage = 0;
            }
        }
    }

    fn update_rolling_barrel(&mut self, index: usize, scene: &BarrelScene, action: Action) {
        let right = self.state.barrels[index].motion & 2 != 0;
        let dir = if right { 1 } else { -1 };
        let old_x_px = fx_to_px(self.state.barrels[index].x);
        let old_tile = old_x_px.div_euclid(16);
        {
            let barrel = &mut self.state.barrels[index];
            barrel.x += dir * FX_ONE;
        }
        let x_px = fx_to_px(self.state.barrels[index].x);
        let new_tile = x_px.div_euclid(16);
        if new_tile != old_tile {
            let y_px = fx_to_px(self.state.barrels[index].y);
            if let Some(girder) = scene.girder_for_surface(x_px, y_px - BARREL_Y_OFFSET) {
                if let Some(surface) = scene.surface_y(girder, x_px) {
                    let frac = self.state.barrels[index].y & 0xFF;
                    self.state.barrels[index].y = fx_px(surface + BARREL_Y_OFFSET) | frac;
                }
            }
        }
        let y_px = fx_to_px(self.state.barrels[index].y);
        if x_px < OIL_DRUM_X
            && scene.girder_for_surface(x_px, y_px - BARREL_Y_OFFSET) == Some(0)
        {
            self.state.oil_lit = true;
            self.remove_at_oil(index);
            return;
        }
        if right && x_px >= RIGHT_TURN {
            let end_surface = (fx_to_px(self.state.barrels[index].y) - BARREL_Y_OFFSET) as i16;
            let barrel = &mut self.state.barrels[index];
            barrel.motion = 8;
            barrel.end_surface = end_surface;
            barrel.x = fx_px(RIGHT_TURN);
            barrel.y &= !0xFF;
            barrel.launch = MOTION8_LAUNCH_A;
            barrel.air = 0;
            barrel.speed = DRIFT_RIGHT;
            barrel.bounce_stage = 1;
            return;
        }
        if !right && x_px <= LEFT_TURN {
            let end_surface = (fx_to_px(self.state.barrels[index].y) - BARREL_Y_OFFSET) as i16;
            let barrel = &mut self.state.barrels[index];
            barrel.motion = 8;
            barrel.end_surface = end_surface;
            barrel.x = fx_px(LEFT_TURN);
            barrel.y &= !0xFF;
            barrel.launch = MOTION8_LAUNCH_A;
            barrel.air = 0;
            barrel.speed = DRIFT_LEFT;
            barrel.bounce_stage = 1;
            return;
        }
        if x_px.rem_euclid(8) == 3 {
            self.barrel_ladder_check(index, scene, action, x_px);
        }
    }

    fn barrel_ladder_check(
        &mut self,
        index: usize,
        scene: &BarrelScene,
        action: Action,
        x_px: i32,
    ) {
        let y_px = fx_to_px(self.state.barrels[index].y);
        let Some(girder) = scene.girder_for_surface(x_px, y_px - BARREL_Y_OFFSET) else {
            return;
        };
        let Some(surface) = scene.surface_y(girder, x_px) else {
            return;
        };
        let Some(ladder) = self
            .scene
            .ladders
            .iter()
            .find(|l| l.x as i32 == x_px && (l.top_y as i32 - surface).abs() <= 1)
            .copied()
        else {
            return;
        };
        let foot = (ladder.bottom_y as i32 + BARREL_Y_OFFSET).clamp(0, 255) as u8;
        self.state.barrels[index].foot = foot;
        let go_down = if !self.state.oil_lit {
            true
        } else if fx_to_px(self.state.mario.y) <= y_px + 9 {
            false
        } else {
            let r = self.state.rng.random;
            let window = (self.state.difficulty / 2 + 1) as u8;
            let mario_x = fx_to_px(self.state.mario.x);
            let steering = mario_x == x_px
                || (mario_x > x_px && action.horizontal() < 0)
                || (mario_x < x_px && action.horizontal() > 0);
            if (r & 3) >= window {
                false
            } else if steering {
                true
            } else {
                (r & 0x18) == 0
            }
        };
        if go_down {
            self.state.barrels[index].motion |= 1;
        }
    }

    fn check_barrel_scores(&mut self) {
        if self.state.mario.jump_frames != 21 || self.state.mario.jump_scored {
            return;
        }
        let mario_x = fx_to_px(self.state.mario.x);
        let mario_y = fx_to_px(self.state.mario.y);
        let mut scored = false;
        for barrel in &self.state.barrels {
            if barrel.status != 1 {
                continue;
            }
            let x = fx_to_px(barrel.x);
            let y = fx_to_px(barrel.y);
            let dy = y - mario_y;
            if (x - mario_x).abs() <= BARREL_SCORE_X
                && dy > 0
                && dy <= BARREL_SCORE_Y_MAX
            {
                scored = true;
                break;
            }
        }
        if scored {
            self.state.mario.jump_scored = true;
            self.state.score += 100;
        }
    }

    fn check_barrel_hits(&mut self, events: &mut Vec<Event>) {
        if !self.state.mario.alive {
            return;
        }
        let mario_x = fx_to_px(self.state.mario.x);
        let mario_y = fx_to_px(self.state.mario.y);
        let mut hit = false;
        for barrel in &self.state.barrels {
            if barrel.status != 1 {
                continue;
            }
            let x = fx_to_px(barrel.x);
            let y = fx_to_px(barrel.y);
            if (x - mario_x).abs() <= BARREL_HIT_X && (y - mario_y).abs() <= BARREL_HIT_Y {
                hit = true;
                break;
            }
        }
        if hit {
            self.die(events);
        }
    }
}

fn _unused(_: &Ladder) {}
