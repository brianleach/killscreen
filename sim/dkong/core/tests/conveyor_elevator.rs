mod common;

use common::made_up_tables;
use killscreen_dkong_core::conveyor::{fireball_active, SideLadderState, CONVEYOR_FLOORS};
use killscreen_dkong_core::elevator::{LiftState, SpringState, SPRING_TABLE_LOW};
use killscreen_dkong_core::{
    fx_px, Action, FireballState, Item, Ladder, Phase, Platform, Point, RngState, Scene,
    ScreenKind, Sim,
};

fn conveyor_scene(level: u8) -> Scene {
    let platforms = CONVEYOR_FLOORS
        .iter()
        .map(|&(_name, y, low, high)| Platform {
            x0: low as i16,
            y0: y as i16,
            x1: high as i16,
            y1: y as i16,
        })
        .collect();
    Scene {
        name: "synthetic-conveyors".into(),
        screen: ScreenKind::Conveyors,
        level,
        screen_position: 0,
        initial_lives: 3,
        bonus_start_hundreds: if level <= 3 { 70 } else { 80 },
        world_left: 16,
        world_right: 239,
        world_top: 0,
        world_bottom: 240,
        spawn: Point { x: 63, y: 240 },
        platforms,
        ladders: Vec::<Ladder>::new(),
        items: Vec::<Item>::new(),
        difficulty: level.min(5),
        fall_death_px: 15,
        extra_life_score: 7000,
        rng: RngState::default(),
        barrel: None,
        tables: made_up_tables(),
    }
}

fn elevator_scene(level: u8) -> Scene {
    Scene {
        name: "synthetic-elevators".into(),
        screen: ScreenKind::Elevators,
        level,
        screen_position: 0,
        initial_lives: 3,
        bonus_start_hundreds: match level {
            2 => 60,
            3 => 70,
            _ => 80,
        },
        world_left: 16,
        world_right: 239,
        world_top: 0,
        world_bottom: 240,
        spawn: Point { x: 22, y: 224 },
        platforms: vec![
            Platform {
                x0: 16,
                y0: 224,
                x1: 43,
                y1: 224,
            },
            Platform {
                x0: 16,
                y0: 128,
                x1: 43,
                y1: 128,
            },
            Platform {
                x0: 172,
                y0: 160,
                x1: 195,
                y1: 160,
            },
        ],
        ladders: Vec::<Ladder>::new(),
        items: Vec::<Item>::new(),
        difficulty: level.min(5),
        fall_death_px: 15,
        extra_life_score: 7000,
        rng: RngState::default(),
        barrel: None,
        tables: made_up_tables(),
    }
}

fn sim_for(scene: Scene) -> Sim {
    Sim::new(scene).expect("valid synthetic scene")
}

#[test]
fn conveyor_fireball_masks_and_one_time_extra_spawn() {
    assert!(!fireball_active(5, 7));
    assert!(fireball_active(5, 6));
    assert!(fireball_active(4, 2));
    assert!(!fireball_active(4, 3));

    let mut sim = sim_for(conveyor_scene(3));
    sim.state.difficulty = 1;
    sim.state.rng = RngState {
        random: 0,
        frame_clock: 2,
        idle_loops: 0,
    };
    sim.state.wave_clock = 143;
    sim.state.conveyor_extra_spawned = false;
    sim.state.conveyor_fire_count = 0;
    sim.state.latched_action = Action::Noop;
    sim.step_frame(Action::Noop);
    assert!(sim.state.conveyor_extra_spawned);
    assert_eq!(sim.state.conveyor_fire_count, 1);
    assert_eq!(sim.state.fireballs[0].status, 1);
    assert!(sim.state.fireballs[0].emerging);

    sim.state.wave_clock = 143;
    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.conveyor_fire_count, 1);
}

#[test]
fn conveyor_death_clears_then_resets_the_life_state() {
    let mut sim = sim_for(conveyor_scene(4));
    sim.state.phase = Phase::Dying;
    sim.state.death_timer = 458;
    sim.state.bonus_timer = 33;
    sim.state.fire_counter = 9;
    sim.state.difficulty = 2;
    sim.state.difficulty_counter = 4;
    sim.state.wave_clock = 77;
    sim.state.conveyor_extra_spawned = true;
    sim.state.conveyor_item = true;
    sim.state.fireballs[0].status = 1;
    sim.state.pies[0].status = 1;
    sim.state.side_ladders[0].phase = 2;
    sim.state.side_ladders[0].count = 9;
    sim.state.latched_action = Action::Noop;

    sim.step_frame(Action::Noop); // death timer 459
    assert_eq!(sim.state.bonus_timer, 0);
    assert_eq!(sim.state.fire_counter, 0);
    assert_eq!(sim.state.difficulty, 0);
    assert_eq!(sim.state.difficulty_counter, 0);
    assert_eq!(sim.state.wave_clock, 0);
    assert!(!sim.state.conveyor_extra_spawned);
    assert_eq!(sim.state.fireballs[0].status, 0);
    assert_eq!(sim.state.side_ladders[0], SideLadderState::default());

    sim.step_frame(Action::Noop); // death timer 460
    assert_eq!(sim.state.bonus_start, 80);
    assert_eq!(sim.state.bonus_left, 80);
    assert_eq!(sim.state.blue_bonus, 80);
    assert_eq!(sim.state.bonus_timer, 60);
    assert_eq!(sim.state.belt_way, 255);
    assert_eq!(sim.state.belt_count, 255);
    assert_eq!(sim.state.middle_belt_way, 255);
    assert_eq!(sim.state.middle_belt_count, 192);
    assert_eq!(sim.state.side_ladders.len(), 2);
    assert_eq!(sim.state.side_ladders[0].count, 0);
    assert_eq!(sim.state.side_ladders[1].count, 16);
    assert_eq!(sim.state.fireballs[0].status, 0);
    assert_eq!(sim.state.pies[0].status, 0);
    assert_eq!(sim.state.wave_clock, 0);
    assert!(!sim.state.conveyor_extra_spawned);
    assert!(!sim.state.conveyor_item);

    sim.step_frame(Action::Noop); // death timer 461
    assert_eq!(sim.state.difficulty, 4);
    assert_eq!(sim.state.fire_counter, 1);
    assert_eq!(sim.state.difficulty_counter, 1);
}

#[test]
fn elevator_death_clears_resets_and_starts_the_life_state() {
    let mut sim = sim_for(elevator_scene(2));
    sim.state.phase = Phase::Dying;
    sim.state.death_timer = 458;
    sim.state.bonus_timer = 33;
    sim.state.fire_counter = 7;
    sim.state.difficulty = 2;
    sim.state.difficulty_counter = 4;
    sim.state.lift_timer = 22;
    sim.state.mario.on_lift = true;
    sim.state.mario.walk_phase = 2;
    sim.state.rng = RngState {
        random: 5,
        frame_clock: 10,
        idle_loops: 0,
    };
    sim.state.springs[0] = SpringState {
        status: 1,
        x: 100,
        y: 80,
        arc: SPRING_TABLE_LOW,
    };
    sim.state.fireballs[0].status = 1;
    sim.state.latched_action = Action::Noop;

    sim.step_frame(Action::Noop); // death timer 459
    assert_eq!(sim.state.fire_counter, 0);
    assert_eq!(sim.state.difficulty, 0);
    assert_eq!(sim.state.difficulty_counter, 0);
    assert_eq!(sim.state.bonus_timer, 0);
    assert_eq!(sim.state.lift_timer, 0);
    assert!(!sim.state.mario.on_lift);
    assert_eq!(sim.state.mario.walk_phase, 0);
    assert_eq!(sim.state.fireballs[0].status, 0);
    assert_eq!(sim.state.springs[0].status, 1);
    assert_eq!(sim.state.rng.frame_clock, 10);

    sim.step_frame(Action::Noop); // death timer 460
    assert_eq!(sim.state.bonus_start, 60);
    assert_eq!(sim.state.bonus_left, 60);
    assert_eq!(sim.state.blue_bonus, 60);
    assert_eq!(sim.state.bonus_timer, 100);
    assert_eq!(sim.state.lift_timer, 52);
    assert_eq!(sim.state.springs[0].status, 0);
    assert_eq!(sim.state.lifts[0], LiftState::new(1, 0, 0));
    assert_eq!(sim.state.lifts[2], LiftState::new(1, 0, 0));
    assert_eq!(sim.state.lifts[3], LiftState::new(0, 0, 0));
    assert_eq!(sim.state.rng.frame_clock, 10);

    sim.step_frame(Action::Noop); // death timer 461
    assert_eq!(sim.state.difficulty, 2);
    assert_eq!(sim.state.fire_counter, 1);
    assert_eq!(sim.state.difficulty_counter, 1);
    assert_eq!(sim.state.lifts[0], LiftState::new(1, 60, 230));
    assert_eq!(sim.state.lifts[5], LiftState::new(1, 125, 210));
    assert_eq!(sim.state.fireballs[0].status, 1);
    assert_eq!(sim.state.fireballs[0].x, 88);
    assert_eq!(sim.state.fireballs[0].base, 128);
    assert_eq!(sim.state.fireballs[1].x, 235);
    assert_eq!(sim.state.fireballs[1].base, 96);
    assert_eq!(sim.state.bonus_timer, 100);
    assert_eq!(sim.state.rng.frame_clock, 10);

    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.rng.frame_clock, 9);
}

#[test]
fn elevator_level_four_reloads_a_sixty_second_bonus() {
    let mut sim = sim_for(elevator_scene(4));
    sim.state.phase = Phase::Dying;
    sim.state.death_timer = 459;
    sim.state.latched_action = Action::Noop;
    sim.step_frame(Action::Noop); // death timer 460
    assert_eq!(sim.state.bonus_start, 80);
    assert_eq!(sim.state.bonus_left, 80);
    assert_eq!(sim.state.bonus_timer, 60);
    sim.step_frame(Action::Noop); // death timer 461
    assert_eq!(sim.state.difficulty, 4);
}

#[test]
fn elevator_spring_spawns_and_falls() {
    let mut sim = sim_for(elevator_scene(2));
    sim.state.rng = RngState {
        random: 0,
        frame_clock: 1,
        idle_loops: 0,
    };
    sim.state.spring_flag = 3;
    sim.state.spring_slot = 0;
    sim.state.latched_action = Action::Noop;
    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.spring_flag, 0);
    assert_eq!(sim.state.spring_slot, 1);
    assert_eq!(sim.state.springs[0].status, 1);
    assert_eq!(sim.state.springs[0].x, 248);
    assert_eq!(sim.state.springs[0].y, 80);
    assert_eq!(sim.state.springs[0].arc, SPRING_TABLE_LOW);

    sim.state.springs[0] = SpringState {
        status: 1,
        x: 100,
        y: 100,
        arc: SPRING_TABLE_LOW,
    };
    sim.state.mario.x = fx_px(200);
    sim.state.mario.y = fx_px(200);
    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.springs[0].x, 100);
    assert_eq!(sim.state.springs[0].y, 103);
}

#[test]
fn elevator_spring_hit_box_is_five_wide_and_seven_tall() {
    let hit = |x: i32, y: i32| {
        let mut sim = sim_for(elevator_scene(2));
        sim.state.mario.x = fx_px(x);
        sim.state.mario.y = fx_px(y);
        sim.state.mario.jumping = false;
        sim.state.mario.on_lift = false;
        sim.state.springs[0] = SpringState {
            status: 1,
            x: 100,
            y: 79,
            arc: SPRING_TABLE_LOW,
        };
        sim.state.latched_action = Action::Noop;
        sim.step_frame(Action::Noop);
        sim.state.phase == Phase::Dying
    };
    // The spring moves to (102, 77) before the hit check.
    assert!(hit(97, 84));
    assert!(!hit(96, 84));
    assert!(hit(97, 83));
    assert!(!hit(97, 85));
}

#[test]
fn elevator_fireball_hit_box_is_six_wide_and_seven_tall() {
    let hit = |x: i32, y: i32| {
        let mut sim = sim_for(elevator_scene(2));
        sim.state.difficulty = 1;
        sim.state.rng.frame_clock = 1; // ticks to 0, inactive for difficulty 1
        sim.state.mario.x = fx_px(x);
        sim.state.mario.y = fx_px(y);
        sim.state.mario.jumping = false;
        sim.state.mario.on_lift = false;
        sim.state.fireballs[0] = FireballState {
            status: 1,
            x: 90,
            y: 198,
            base: 200,
            ..FireballState::default()
        };
        sim.state.latched_action = Action::Noop;
        sim.step_frame(Action::Noop);
        sim.state.phase == Phase::Dying
    };
    assert!(hit(84, 191));
    assert!(!hit(83, 191));
    assert!(hit(84, 205));
    assert!(!hit(84, 206));
    assert!(!hit(84, 190));
}

#[test]
fn elevator_jump_bounces_off_platform_and_lift_undersides() {
    let mut platform = sim_for(elevator_scene(2));
    platform.state.mario.jumping = true;
    platform.state.mario.launch = 0;
    platform.state.mario.jump_frames = 0;
    platform.state.mario.past_apex = true;
    platform.state.mario.vx = -128;
    platform.state.mario.x = fx_px(43);
    platform.state.mario.y = fx_px(133);
    platform.state.latched_action = Action::Noop;
    platform.step_frame(Action::Noop);
    assert_eq!(platform.state.mario.x, fx_px(43) + 128);
    assert_eq!(platform.state.mario.vx, 0);
    assert_eq!(platform.state.mario.launch, 0);
    assert_eq!(platform.state.mario.jump_frames, 0);
    assert!(platform.state.mario.past_apex);

    let mut clear_of_edge = sim_for(elevator_scene(2));
    clear_of_edge.state.mario.jumping = true;
    clear_of_edge.state.mario.launch = 0;
    clear_of_edge.state.mario.jump_frames = 0;
    clear_of_edge.state.mario.past_apex = true;
    clear_of_edge.state.mario.vx = -128;
    clear_of_edge.state.mario.x = fx_px(43) + 128;
    clear_of_edge.state.mario.y = fx_px(133);
    clear_of_edge.state.latched_action = Action::Noop;
    clear_of_edge.step_frame(Action::Noop);
    assert_eq!(clear_of_edge.state.mario.vx, -128);
    assert_eq!(clear_of_edge.state.mario.jump_frames, 1);

    let mut lift = sim_for(elevator_scene(2));
    lift.state.lifts[5] = LiftState::new(1, 55, 111);
    lift.state.mario.jumping = true;
    lift.state.mario.launch = 0;
    lift.state.mario.jump_frames = 0;
    lift.state.mario.past_apex = true;
    lift.state.mario.vx = -128;
    lift.state.mario.x = fx_px(67);
    lift.state.mario.y = fx_px(115) + 128;
    lift.state.latched_action = Action::Noop;
    lift.step_frame(Action::Noop);
    assert_eq!(lift.state.mario.x, fx_px(67) + 128);
    assert_eq!(lift.state.mario.vx, 0);
    assert_eq!(lift.state.mario.jump_frames, 0);
}

#[test]
fn elevator_clear_ends_before_the_bonus_timer_ticks() {
    let mut sim = sim_for(elevator_scene(2));
    sim.state.mario.x = fx_px(147);
    sim.state.mario.y = fx_px(48) + 64;
    sim.state.bonus_timer = 23;
    sim.state.latched_action = Action::Noop;
    let result = sim.step_frame(Action::Noop);
    assert_eq!(sim.state.phase, Phase::ScreenClear);
    assert!(!sim.state.done);
    assert!(!result.done);
    assert_eq!(sim.state.transition_step, 22);
    assert_eq!(sim.state.clear_stage, 0);
    assert_eq!(sim.state.bonus_timer, 23);
}

#[test]
fn a_scene_without_tables_is_refused() {
    let mut scene: serde_json::Value =
        serde_json::from_str(&conveyor_scene(3).to_json().unwrap()).unwrap();
    assert!(Scene::from_json(&scene.to_string()).is_ok());
    scene.as_object_mut().unwrap().remove("tables");
    let error = Scene::from_json(&scene.to_string()).unwrap_err();
    assert!(error.contains("missing field `tables`"), "{error}");
}

#[test]
fn springs_follow_the_scenes_arc() {
    let mut sim = sim_for(elevator_scene(2));
    let arc = sim.scene.tables.spring_arc;
    sim.state.mario.x = fx_px(22);
    sim.state.mario.y = fx_px(224);
    sim.state.springs[0] = SpringState {
        status: 1,
        x: 60,
        y: 80,
        arc: SPRING_TABLE_LOW,
    };
    let mut y = 80;
    for change in arc {
        sim.step_frame(Action::Noop);
        y += change as i16;
        assert_eq!(sim.state.springs[0].y, y);
    }
}

#[test]
fn a_fireball_leaves_the_drum_along_the_scenes_path() {
    let mut sim = sim_for(conveyor_scene(3));
    let path = sim.scene.tables.fireball_emerge;
    sim.state.difficulty = 5;
    sim.state.fireballs[0] = FireballState {
        status: 1,
        x: 130,
        y: path[0] as i16,
        emerging: true,
        ..FireballState::default()
    };
    let mut seen = vec![path[0] as i16];
    while sim.state.fireballs[0].emerging {
        sim.step_frame(Action::Noop);
        let y = sim.state.fireballs[0].y;
        if seen.last() != Some(&y) {
            seen.push(y);
        }
    }
    let mut expected: Vec<i16> = path.iter().map(|&y| y as i16).collect();
    expected.push(120);
    assert_eq!(seen, expected);
}

#[test]
fn a_fireball_bobs_as_the_scene_says() {
    let mut sim = sim_for(conveyor_scene(3));
    sim.scene.tables.fireball_bob = [-9; 18];
    sim.state.difficulty = 5;
    sim.state.rng.frame_clock = 2;
    sim.state.fireballs[0] = FireballState {
        status: 1,
        x: 100,
        y: 240,
        base: 240,
        frozen: 9,
        ..FireballState::default()
    };
    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.fireballs[0].y, 231);
}

#[test]
fn an_elevator_screen_after_another_starts_its_lifts_from_its_own_scene() {
    let mut sim = sim_for(elevator_scene(4));
    let mut next = elevator_scene(4);
    next.tables.lift_starts = [(30, 201), (31, 202), (32, 203), (33, 204), (34, 205), (35, 206)];
    let starts = next.tables.lift_starts;
    sim.state.phase = Phase::ScreenClear;
    sim.state.transition_step = 22;
    sim.state.screen_position = 2; // level 4's next screen is its elevators
    while sim.state.transition_step == 22 {
        sim.step_frame(Action::Noop);
    }
    assert_eq!(sim.state.screen, ScreenKind::Elevators);
    sim.set_scene(next).expect("valid synthetic scene");
    while sim.state.transition_step != 11 {
        sim.step_frame(Action::Noop);
    }
    assert_eq!(sim.state.lifts, starts.map(|(x, y)| LiftState { status: 1, x, y }));
}
