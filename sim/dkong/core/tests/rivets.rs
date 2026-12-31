mod common;

use common::made_up_tables;
use killscreen_dkong_core::{
    fx_px, fx_to_px, Action, FireballState, Item, Ladder, Phase, Platform, Point, RngState, Scene,
    ScreenKind, Sim,
};

fn rivet_scene() -> Scene {
    Scene {
        name: "synthetic-rivets".into(),
        screen: ScreenKind::Rivets,
        level: 1,
        screen_position: 0,
        initial_lives: 3,
        bonus_start_hundreds: 50,
        world_left: 16,
        world_right: 239,
        world_top: 0,
        world_bottom: 240,
        spawn: Point { x: 63, y: 200 },
        platforms: vec![Platform {
            x0: 16,
            y0: 200,
            x1: 239,
            y1: 200,
        }],
        ladders: Vec::<Ladder>::new(),
        items: Vec::<Item>::new(),
        difficulty: 1,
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

fn jumping_at_jump_frame(sim: &mut Sim, frame: u16, x_px: i32, y_px: i32) {
    sim.state.mario.jumping = true;
    sim.state.mario.jump_frames = frame;
    sim.state.mario.past_apex = true;
    sim.state.mario.launch = 328;
    sim.state.mario.vx = 0;
    sim.state.mario.x = fx_px(x_px);
    sim.state.mario.y = fx_px(y_px);
}

#[test]
fn jump_over_fireball_scores_on_the_next_frame_at_jump_frame_twenty() {
    let mut sim = sim_for(rivet_scene());
    // At jump frame 19 the next air step moves y by -16 in 8.8, reaching y=186.0.
    jumping_at_jump_frame(&mut sim, 19, 145, 186);
    sim.state.mario.y += 16;
    sim.state.rng.frame_clock = 1;
    sim.state.fireballs[0] = FireballState {
        status: 1,
        x: 152,
        y: 199,
        base: 200,
        ..FireballState::default()
    };
    sim.state.latched_action = Action::Noop;
    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.mario.jump_frames, 20);
    assert_eq!(sim.state.pending_rivet_score, 100);
    assert_eq!(sim.state.score, 0);
    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.score, 100);
}

#[test]
fn horizontal_input_widens_the_jump_score_box() {
    let fireball = FireballState {
        status: 1,
        x: 160,
        y: 199,
        base: 200,
        ..FireballState::default()
    };
    let mut noop = sim_for(rivet_scene());
    jumping_at_jump_frame(&mut noop, 19, 145, 186);
    noop.state.mario.y += 16;
    noop.state.rng.frame_clock = 1;
    noop.state.fireballs[0] = fireball;
    noop.state.latched_action = Action::Noop;
    noop.step_frame(Action::Noop);
    assert_eq!(noop.state.pending_rivet_score, 0);

    let mut left = sim_for(rivet_scene());
    jumping_at_jump_frame(&mut left, 19, 145, 186);
    left.state.mario.y += 16;
    left.state.rng.frame_clock = 1;
    left.state.fireballs[0] = fireball;
    left.state.latched_action = Action::Left;
    left.step_frame(Action::Left);
    assert_eq!(left.state.pending_rivet_score, 100);
}

#[test]
fn hammer_is_picked_only_on_jump_frame_nineteen_inside_the_box() {
    let mut sim = sim_for(rivet_scene());
    // Jump frame 18 with launch 0 and vx 0 moves y by +296/256 into y=140.
    jumping_at_jump_frame(&mut sim, 18, 27, 140);
    sim.state.mario.y -= 296;
    sim.state.mario.launch = 0;
    sim.state.rng.frame_clock = 1;
    sim.state.latched_action = Action::Noop;
    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.mario.jump_frames, 19);
    assert!(sim.state.hammers[0].used);
    assert_eq!(sim.state.active_hammer, Some(0));

    let mut late = sim_for(rivet_scene());
    jumping_at_jump_frame(&mut late, 19, 27, 140);
    late.state.mario.y -= 16;
    late.state.rng.frame_clock = 1;
    late.state.latched_action = Action::Noop;
    late.step_frame(Action::Noop);
    assert_eq!(late.state.mario.jump_frames, 20);
    assert!(!late.state.hammers[0].used);

    let mut wide = sim_for(rivet_scene());
    jumping_at_jump_frame(&mut wide, 18, 34, 140);
    wide.state.mario.y -= 296;
    wide.state.mario.launch = 0;
    wide.state.rng.frame_clock = 1;
    wide.state.latched_action = Action::Noop;
    wide.step_frame(Action::Noop);
    assert_eq!(wide.state.mario.jump_frames, 19);
    assert!(!wide.state.hammers[0].used);
}

#[test]
fn hidden_items_pay_three_hundred_once_each() {
    for (index, (x, y)) in [(219, 200), (51, 80), (147, 240)].into_iter().enumerate() {
        let mut sim = sim_for(rivet_scene());
        sim.state.mario.x = fx_px(x);
        sim.state.mario.y = fx_px(y);
        sim.state.rng.frame_clock = 1;
        sim.state.latched_action = Action::Noop;
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.rivet_items[index], false, "{x},{y}");
        assert_eq!(sim.state.pending_rivet_score, 300, "{x},{y}");
        sim.step_frame(Action::Noop);
        assert_eq!(sim.state.score, 300, "{x},{y}");
        assert_eq!(fx_to_px(sim.state.mario.x), x);
    }
}

#[test]
fn rivet_death_clears_then_resets_the_life_state_on_its_own_frames() {
    let mut sim = sim_for(rivet_scene());
    sim.state.phase = Phase::Dying;
    sim.state.death_timer = 457;
    sim.state.rivets_left = 8;
    sim.state.rivet_present = vec![true; 8];
    sim.state.fireballs[0].status = 1;
    sim.state.fire_counter = 10;
    sim.state.difficulty_counter = 5;
    sim.state.difficulty = 2;
    sim.state.bonus_timer = 50;
    sim.state.latched_action = Action::Noop;

    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.death_timer, 458);
    assert_eq!(sim.state.fire_counter, 10);

    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.death_timer, 459);
    assert_eq!(sim.state.rivets_left, 0);
    assert!(sim.state.rivet_present.iter().all(|present| !present));
    assert_eq!(sim.state.fireballs[0].status, 0);
    assert_eq!(sim.state.fire_counter, 0);
    assert_eq!(sim.state.difficulty, 0);
    assert_eq!(sim.state.bonus_timer, 0);

    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.death_timer, 460);
    assert_eq!(sim.state.rivets_left, 8);
    assert!(sim.state.rivet_present.iter().all(|present| *present));
    assert_eq!(sim.state.fire_counter, 1);
    assert_eq!(sim.state.difficulty_counter, 1);
    assert_eq!(sim.state.difficulty, 1);
    assert_eq!(sim.state.bonus_left, 50);
    assert_eq!(sim.state.bonus_timer, 120);

    for _ in 0..(524 - 460) {
        sim.step_frame(Action::Noop);
    }
    assert_eq!(sim.state.phase, Phase::Playing);
    assert_eq!(sim.state.mario.alive, true);
    assert_eq!(fx_to_px(sim.state.mario.x), 63);
}
