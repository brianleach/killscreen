use crate::conveyor::{
    conveyor_belt_at, conveyor_floor_at, fire_floor_at, fire_floor_name_index,
    fire_ladder_for_floor, fireball_active, mario_fire_floor_y, SideLadderState, EMERGE_Y,
    FIRE_FLOORS, FIRE_REACH_ABOVE, FIRE_REACH_BELOW, FIRE_REACH_X, PIE_LIMIT, PIE_REACH_ABOVE,
    PIE_REACH_BELOW, PIE_REACH_X, PIE_TIMER_RELOAD, SIDE_LADDER_X,
};
use crate::rivet::{FireballState, BOUNCE_TABLE};
use crate::rules::Sim;
use crate::scene::ScreenKind;
use crate::state::{fx_px, fx_to_px, Event, Phase};

impl Sim {
    pub(crate) fn conveyor_collect_item(&mut self, events: &mut Vec<Event>) {
        if self.state.conveyor_item || !self.state.mario.alive {
            return;
        }
        let x = fx_to_px(self.state.mario.x);
        let y = fx_to_px(self.state.mario.y);
        if x == 83 && y == 160 {
            self.state.conveyor_item = true;
            self.add_score(0, 800, events);
        }
    }

    pub(crate) fn conveyor_after_mario(
        &mut self,
        action: crate::state::Action,
        events: &mut Vec<Event>,
    ) {
        if self.state.screen != ScreenKind::Conveyors || self.state.phase != Phase::Playing {
            return;
        }
        self.state.wave_clock = self.state.wave_clock.saturating_add(1);
        self.conveyor_move_pies();
        self.conveyor_update_belts();
        self.conveyor_update_side_ladders();
        self.conveyor_update_fireballs();
        self.conveyor_update_pie_spawn();
        self.conveyor_check_clear(events);
        if self.state.phase != Phase::Playing {
            return;
        }
        self.conveyor_tick_bonus(events);
        if self.state.phase != Phase::Playing {
            return;
        }
        self.conveyor_check_jump_score(action, events);
        self.conveyor_check_hits(events);
    }

    fn conveyor_move_pies(&mut self) {
        let fc = self.state.rng.frame_clock;
        for index in 0..self.state.pies.len() {
            if self.state.pies[index].status == 0 {
                continue;
            }
            let y = self.state.pies[index].y as i32;
            let x = self.state.pies[index].x as i32;
            if y == 124 {
                if x == 128 || x <= 6 || x >= 249 {
                    self.state.pies[index].status = 0;
                    self.state.pies[index].x = 0;
                    continue;
                }
                if fc & 1 == 0 {
                    let left_belt = if self.state.middle_belt_way < 128 {
                        1
                    } else {
                        -1
                    };
                    let way = if x < 128 { -left_belt } else { left_belt };
                    self.state.pies[index].x = (x + way) as i16;
                }
            } else {
                if x <= 6 || x >= 249 {
                    self.state.pies[index].status = 0;
                    self.state.pies[index].x = 0;
                    continue;
                }
                if fc & 1 == 0 {
                    let way = if self.state.belt_way < 128 { 1 } else { -1 };
                    self.state.pies[index].x = (x + way) as i16;
                }
            }
        }
    }

    fn conveyor_update_belts(&mut self) {
        let fc = self.state.rng.frame_clock;
        if self.state.belt_way == 2 {
            self.state.belt_way = 1;
        } else if self.state.belt_way == 254 {
            self.state.belt_way = 255;
        }
        let mario_high = fx_to_px(self.state.mario.y) >= 192;
        if !mario_high {
            self.state.middle_belt_way = 255;
        } else if self.state.middle_belt_way == 2 {
            self.state.middle_belt_way = 1;
        } else if self.state.middle_belt_way == 254 {
            self.state.middle_belt_way = 255;
        }
        if fc & 1 != 0 {
            return;
        }
        // Lower belt.
        if self.state.belt_count == 1 {
            self.state.belt_count = 255;
            self.state.belt_way = if self.state.belt_way < 128 { 254 } else { 2 };
        } else {
            self.state.belt_count = self.state.belt_count.wrapping_sub(1);
        }
        // Middle belt only ticks while Mario is on the two lowest floors (or the ladder up
        // from them).
        if mario_high {
            if self.state.middle_belt_count == 1 {
                self.state.middle_belt_count = 192;
                self.state.middle_belt_way = if self.state.middle_belt_way < 128 {
                    254
                } else {
                    2
                };
            } else {
                self.state.middle_belt_count = self.state.middle_belt_count.wrapping_sub(1);
            }
        }
    }

    fn conveyor_update_side_ladders(&mut self) {
        let fc = self.state.rng.frame_clock;
        for slot in 0..self.state.side_ladders.len() {
            let tick = if slot == 0 { fc & 1 == 1 } else { fc & 1 == 0 };
            if !tick {
                continue;
            }
            let random = self.state.rng.random;
            let mut ladder = self.state.side_ladders[slot];
            match ladder.phase {
                0 => {
                    if ladder.fresh {
                        ladder.fresh = false;
                    }
                    if ladder.count == 1 {
                        ladder.count = 0;
                        ladder.phase = 1;
                        ladder.timer = 0;
                    } else {
                        ladder.count = ladder.count.wrapping_sub(1);
                    }
                }
                1 => {
                    ladder.anim = if ladder.anim <= 1 { 4 } else { ladder.anim - 1 };
                    if ladder.anim == 4 {
                        ladder.y += 1;
                    }
                    if ladder.y >= 120 {
                        ladder.y = 120;
                        ladder.phase = 2;
                        ladder.timer = 0;
                    }
                }
                2 => {
                    if random & 0x3F < 4 {
                        ladder.phase = 3;
                        ladder.timer = 0;
                    }
                }
                3 => {
                    ladder.timer = ladder.timer.wrapping_add(1);
                    match ladder.timer {
                        1 => ladder.anim = 3,
                        2 => ladder.anim = 2,
                        3 => ladder.anim = 1,
                        _ => {
                            if ladder.timer % 2 == 0 {
                                ladder.y -= 1;
                                ladder.anim = 2;
                            } else {
                                ladder.anim = 1;
                            }
                        }
                    }
                    if ladder.y <= 104 {
                        ladder.y = 104;
                        ladder.phase = 0;
                        ladder.count = 128;
                        ladder.fresh = true;
                        ladder.timer = 0;
                    }
                }
                _ => {}
            }
            self.state.side_ladders[slot] = ladder;
        }
    }

    fn conveyor_update_fireballs(&mut self) {
        let fc = self.state.rng.frame_clock;
        let difficulty = self.state.difficulty;
        if fireball_active(difficulty, fc) {
            if fc == 1
                && difficulty >= 3
                && self.state.rng.random % 4 == 1
                && self.state.wave_clock >= 64
            {
                for index in [1usize, 3usize] {
                    if let Some(fireball) = self.state.fireballs.get_mut(index) {
                        fireball.mark = 2;
                    }
                }
            }
            for index in 0..self.state.fireballs.len() {
                if self.state.fireballs[index].status == 1 {
                    self.conveyor_update_one_fireball(index);
                }
            }
        }
        // Spawn on the regular clock.
        let period = if difficulty >= 5 { 32u8 } else { 64u8 };
        let max_fire = self.state.level.min(5);
        if fc % period == period - 2 && self.state.conveyor_fire_count < max_fire {
            if let Some(slot) = self
                .state
                .fireballs
                .iter()
                .position(|fireball| fireball.status == 0)
            {
                self.conveyor_spawn_fireball(slot);
            }
        }
        if fireball_active(difficulty, fc)
            && !self.state.conveyor_extra_spawned
            && self.state.wave_clock >= 144
        {
            self.state.conveyor_extra_spawned = true;
            if self.state.conveyor_fire_count < max_fire {
                if let Some(slot) = self
                    .state
                    .fireballs
                    .iter()
                    .position(|fireball| fireball.status == 0)
                {
                    self.conveyor_spawn_fireball(slot);
                }
            }
        }
    }

    fn conveyor_spawn_fireball(&mut self, slot: usize) {
        let mark = self.state.fireballs[slot].mark;
        let fireball = &mut self.state.fireballs[slot];
        *fireball = FireballState {
            status: 1,
            x: 127,
            y: 128,
            way: 2,
            base: 0,
            wait: 0,
            frozen: 0,
            end: 0,
            bob: 0,
            climb: 0,
            anim: 0,
            emerging: true,
            emerge_step: 0,
            mark,
            ladder_top: false,
        };
        self.state.conveyor_fire_count = self.state.conveyor_fire_count.saturating_add(1);
    }

    fn conveyor_update_one_fireball(&mut self, index: usize) {
        let mut fireball = self.state.fireballs[index];
        let fc = self.state.rng.frame_clock;
        let _ = fc;
        if fireball.emerging {
            fireball.emerge_step = fireball.emerge_step.saturating_add(1);
            fireball.x -= 1;
            let step = fireball.emerge_step as usize;
            fireball.y = EMERGE_Y[step.min(EMERGE_Y.len() - 1)] as i16;
            if step >= EMERGE_Y.len() - 1 {
                fireball.emerging = false;
                fireball.base = 120;
                fireball.y = 120;
                fireball.way = 0;
                fireball.wait = 0;
                fireball.bob = 0;
                fireball.anim = 0;
            }
            self.state.fireballs[index] = fireball;
            return;
        }
        fireball.bob = (fireball.bob + 17) % 18;
        let random = self.state.rng.random;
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
                    let floor = fire_floor_at(fireball.x as i32, base_y);
                    let (_name, _fy, low, high) = FIRE_FLOORS[floor];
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
                    if would_move && fireball.way == 1 && x >= high {
                        fireball.way = 2;
                        turned = true;
                    }
                    let mut took_ladder = false;
                    if !turned
                        && matches!(fireball.way, 1 | 2)
                        && (fireball.mark == 2 || random % 4 == 0)
                    {
                        let floor_name = FIRE_FLOORS[floor].0;
                        let up = fire_ladder_for_floor(floor_name, x, true);
                        let down = fire_ladder_for_floor(floor_name, x, false);
                        if let Some((_lx, _foot, top)) = up {
                            let dest = FIRE_FLOORS[fire_floor_name_index(top)].1;
                            fireball.way = 8;
                            fireball.end = (dest + 8) as u8;
                            fireball.climb = (fireball.climb + 2) % 3;
                            if fireball.climb == 2 {
                                fireball.base -= 1;
                            }
                            took_ladder = true;
                        } else if let Some((_lx, foot, _top)) = down {
                            let dest = FIRE_FLOORS[fire_floor_name_index(foot)].1;
                            fireball.end = (dest + 8) as u8;
                            let mario_y = fx_to_px(self.state.mario.y);
                            let mario_floor_y = mario_fire_floor_y(mario_y);
                            if base_y < mario_floor_y {
                                fireball.way = 4;
                                fireball.base += 1;
                                took_ladder = true;
                            }
                        }
                    }
                    if !turned && !took_ladder && would_move {
                        match fireball.way {
                            1 => fireball.x += 1,
                            2 | 0 => {
                                let f3a = FIRE_FLOORS[floor].0 == "F3a";
                                if f3a {
                                    fireball.x -= 1;
                                    if fireball.x as i32 <= low {
                                        fireball.way = 1;
                                    }
                                } else if x <= low {
                                    fireball.way = 1;
                                } else {
                                    fireball.x -= 1;
                                }
                            }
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

    fn conveyor_update_pie_spawn(&mut self) {
        let fc = self.state.rng.frame_clock;
        if self.state.pie_timer == 0 && self.state.pie_flag == 1 {
            self.state.pie_flag = 0;
            self.state.pie_timer = PIE_TIMER_RELOAD;
            self.conveyor_spawn_pie();
        } else if self.state.pie_timer > 0 {
            self.state.pie_timer -= 1;
        }
        let flag_mask = if self.state.difficulty >= 5 {
            0x1F
        } else {
            0x3F
        };
        if fc & flag_mask == 0 {
            self.state.pie_flag = 1;
        }
    }

    fn conveyor_spawn_pie(&mut self) {
        let Some(slot) = self.state.pies.iter().position(|pie| pie.status == 0) else {
            return;
        };
        let r2 = self.state.rng.next_random();
        let upper = r2 >= PIE_LIMIT;
        let y = if upper { 124 } else { 204 };
        let right_side = if upper {
            let r3 = self.state.rng.next_random();
            r3 < PIE_LIMIT
        } else {
            self.state.belt_way >= 128
        };
        let fc = self.state.rng.frame_clock;
        let odd = fc & 1 == 1;
        let x = if right_side {
            if odd {
                248
            } else {
                247
            }
        } else if odd {
            7
        } else {
            8
        };
        self.state.pies[slot] = crate::conveyor::PieState { status: 1, x, y };
    }

    fn conveyor_tick_bonus(&mut self, events: &mut Vec<Event>) {
        let reload = if self.state.level <= 3 { 80 } else { 60 };
        if self.state.bonus_timer == 1 {
            self.state.bonus_timer = reload;
            self.state.bonus_left = self.state.bonus_left.saturating_sub(1);
            if self.state.bonus_left == 0 {
                self.die(events);
            }
        } else if self.state.bonus_timer > 1 {
            self.state.bonus_timer -= 1;
        } else {
            self.state.bonus_timer = reload;
        }
    }

    fn conveyor_check_clear(&mut self, events: &mut Vec<Event>) {
        let y = fx_to_px(self.state.mario.y);
        if y <= 80 {
            self.state.phase = Phase::ScreenClear;
            self.state.done = true;
            events.push(Event::ScreenCleared);
        }
    }

    fn conveyor_check_jump_score(&mut self, action: crate::state::Action, events: &mut Vec<Event>) {
        if !self.state.mario.alive
            || self.state.mario.jump_frames != 21
            || self.state.mario.jump_scored
        {
            return;
        }
        let mx = fx_to_px(self.state.mario.x);
        let my = fx_to_px(self.state.mario.y);
        let extra = if action.horizontal() != 0 { 14 } else { 0 };
        let hit = |x: i32, y: i32| {
            let dx = x - mx;
            let dy = y - my;
            (-7 - extra..=9 + extra).contains(&dx) && (6..=20).contains(&dy)
        };
        let pie_hit = self
            .state
            .pies
            .iter()
            .any(|pie| pie.status == 1 && hit(pie.x as i32, pie.y as i32));
        let fire_hit = self.state.fireballs.iter().any(|fireball| {
            fireball.status == 1 && !fireball.emerging && hit(fireball.x as i32, fireball.y as i32)
        });
        if pie_hit || fire_hit {
            self.state.mario.jump_scored = true;
            self.add_score(0, 100, events);
        }
    }

    fn conveyor_check_hits(&mut self, events: &mut Vec<Event>) {
        if !self.state.mario.alive {
            return;
        }
        let mx = fx_to_px(self.state.mario.x);
        let my = fx_to_px(self.state.mario.y);
        let pie_hit = self.state.pies.iter().any(|pie| {
            pie.status == 1
                && (pie.x as i32 - mx).abs() < PIE_REACH_X
                && (pie.y as i32 - my) >= -PIE_REACH_ABOVE
                && (pie.y as i32 - my) <= PIE_REACH_BELOW
        });
        if pie_hit {
            self.die(events);
            return;
        }
        let fire_hit = self.state.fireballs.iter().any(|fireball| {
            fireball.status == 1
                && !fireball.emerging
                && (fireball.x as i32 - mx).abs() < FIRE_REACH_X
                && (fireball.y as i32 - my) >= -FIRE_REACH_ABOVE
                && (fireball.y as i32 - my) <= FIRE_REACH_BELOW
        });
        if fire_hit {
            self.die(events);
        }
    }

    pub(crate) fn conveyor_belt_drift(&mut self) {
        if self.state.screen != ScreenKind::Conveyors {
            return;
        }
        if self.state.mario.on_ladder || !self.state.mario.alive {
            return;
        }
        if self.state.rng.frame_clock & 1 == 0 {
            return;
        }
        let x = fx_to_px(self.state.mario.x);
        let y = fx_to_px(self.state.mario.y);
        let way = conveyor_belt_at(x, y, self.state.belt_way);
        if way != 0 {
            self.state.mario.x += fx_px(way);
            self.conveyor_clamp_x(way);
        }
    }

    pub(crate) fn conveyor_clamp_x(&mut self, _way: i32) {
        let x = fx_to_px(self.state.mario.x);
        let y = fx_to_px(self.state.mario.y);
        if let Some(floor) = conveyor_floor_at(x, y) {
            let (_, _, low, high) = crate::conveyor::CONVEYOR_FLOORS
                .iter()
                .find(|&&(name, _, _, _)| name == floor)
                .copied()
                .unwrap();
            let open = matches!((floor, x < low || x > high), (_, true));
            if !open {
                let clamped = x.clamp(low, high);
                if clamped != x {
                    self.state.mario.x = fx_px(clamped) | (self.state.mario.x & 0xFF);
                }
            }
        }
    }

    pub(crate) fn conveyor_clamp_ground_x(&mut self) {
        let x = fx_to_px(self.state.mario.x);
        let y = fx_to_px(self.state.mario.y);
        let Some(floor) = conveyor_floor_at(x, y) else {
            return;
        };
        let open_left = matches!(floor, "F2b" | "F2c" | "F3b");
        let open_right = matches!(floor, "F2a" | "F2b" | "F3a");
        let (_, _, low, high) = crate::conveyor::CONVEYOR_FLOORS
            .iter()
            .find(|&&(name, _, _, _)| name == floor)
            .copied()
            .unwrap();
        let mut clamped = x;
        if !open_left && clamped < low {
            clamped = low;
        }
        if !open_right && clamped > high {
            clamped = high;
        }
        if clamped != x {
            self.state.mario.x = fx_px(clamped) | (self.state.mario.x & 0xFF);
        }
    }

    pub(crate) fn conveyor_life_clear(&mut self) {
        if self.state.screen != ScreenKind::Conveyors {
            return;
        }
        self.state.belt_way = 0;
        self.state.belt_count = 0;
        self.state.middle_belt_way = 0;
        self.state.middle_belt_count = 0;
        for ladder in &mut self.state.side_ladders {
            *ladder = SideLadderState::default();
        }
        for fireball in &mut self.state.fireballs {
            *fireball = FireballState::default();
        }
        self.state.conveyor_fire_count = 0;
        self.state.pie_flag = 0;
        self.state.pie_timer = 0;
        self.state.fire_counter = 0;
        self.state.difficulty_counter = 0;
        self.state.difficulty = 0;
        self.state.bonus_timer = 0;
        self.state.mario.walk_phase = 0;
        self.state.wave_clock = 0;
        self.state.conveyor_extra_spawned = false;
    }

    pub(crate) fn conveyor_reset_after_death(&mut self) {
        if self.state.screen != ScreenKind::Conveyors {
            return;
        }
        self.state.belt_way = 255;
        self.state.belt_count = 255;
        self.state.middle_belt_way = 255;
        self.state.middle_belt_count = 192;
        self.state.side_ladders = vec![
            SideLadderState::new(SIDE_LADDER_X[0], 0),
            SideLadderState::new(SIDE_LADDER_X[1], 16),
        ];
        for pie in &mut self.state.pies {
            *pie = Default::default();
        }
        for fireball in &mut self.state.fireballs {
            *fireball = FireballState::default();
        }
        self.state.conveyor_fire_count = 0;
        self.state.pie_flag = 0;
        self.state.pie_timer = 0;
        self.state.bonus_start = self.scene.bonus_start_hundreds;
        self.state.bonus_left = self.scene.bonus_start_hundreds;
        self.state.blue_bonus = self.scene.bonus_start_hundreds.min(255) as u8;
        self.state.bonus_timer = if self.state.level <= 3 { 80 } else { 60 };
        self.state.wave_clock = 0;
        self.state.conveyor_extra_spawned = false;
        self.state.conveyor_item = false;
    }
}
