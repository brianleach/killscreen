mod common;

use common::made_up_tables;
use killscreen_dkong_core::barrel::{BarrelGirder, BarrelScene};
use killscreen_dkong_core::{
    bonus_start_hundreds, bonus_timer_reload, fx_px, Action, Item, Ladder, Phase, Platform, Point,
    RngState, Scene, ScreenKind, Sim,
};

fn barrel_scene(level: u8) -> Scene {
    let floor = Platform {
        x0: 21,
        y0: 240,
        x1: 234,
        y1: 240,
    };
    Scene {
        name: "synthetic-barrels".into(),
        screen: ScreenKind::Barrels,
        level,
        screen_position: 0,
        initial_lives: 3,
        bonus_start_hundreds: bonus_start_hundreds(level),
        world_left: 16,
        world_right: 239,
        world_top: 0,
        world_bottom: 240,
        spawn: Point { x: 63, y: 240 },
        platforms: vec![floor],
        ladders: Vec::<Ladder>::new(),
        items: Vec::<Item>::new(),
        difficulty: level.min(5),
        fall_death_px: 15,
        extra_life_score: 7000,
        rng: RngState::default(),
        barrel: Some(BarrelScene {
            girders: vec![BarrelGirder {
                segments: vec![floor],
            }],
            goal_y: 48,
        }),
        tables: made_up_tables(),
    }
}

fn rivet_scene(level: u8) -> Scene {
    Scene {
        name: "synthetic-rivets".into(),
        screen: ScreenKind::Rivets,
        level,
        screen_position: 1,
        initial_lives: 3,
        bonus_start_hundreds: 50,
        world_left: 16,
        world_right: 239,
        world_top: 0,
        world_bottom: 240,
        spawn: Point { x: 63, y: 240 },
        platforms: vec![Platform {
            x0: 21,
            y0: 240,
            x1: 234,
            y1: 240,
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

#[test]
fn bonus_timer_reload_matches_the_bonus_start_table() {
    assert_eq!(bonus_timer_reload(1), 120);
    assert_eq!(bonus_timer_reload(2), 100);
    assert_eq!(bonus_timer_reload(3), 80);
    assert_eq!(bonus_timer_reload(4), 60);
    assert_eq!(bonus_timer_reload(21), 60);
    assert_eq!(bonus_timer_reload(22), 212);
    assert_eq!(bonus_timer_reload(23), 192);
    assert_eq!(bonus_timer_reload(24), 172);
    assert_eq!(bonus_timer_reload(25), 152);
    assert_eq!(bonus_timer_reload(32), 60);
}

#[test]
fn level_22_starts_as_the_barrel_kill_screen() {
    let sim = Sim::new(barrel_scene(22)).expect("valid scene");
    assert_eq!(sim.state.level, 22);
    assert_eq!(sim.state.screen, ScreenKind::Barrels);
    assert_eq!(sim.state.bonus_start, 4);
    assert_eq!(sim.state.bonus_left, 4);
    assert_eq!(sim.state.bonus_timer, 212);
    assert_eq!(sim.state.difficulty, 5);
}

#[test]
fn barrel_bonus_timeout_dies_after_256_frames_and_keeps_alive_until_clear() {
    let mut sim = Sim::new(barrel_scene(22)).expect("valid scene");
    sim.state.bonus_left = 1;
    sim.state.blue_bonus = 4;
    sim.state.throw_wanted = true;
    sim.state.latched_action = Action::Noop;
    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.bonus_left, 0);
    assert_eq!(sim.state.bonus_timeout_active, 2);
    assert_eq!(sim.state.bonus_timeout_timer, 0);

    sim.state.bonus_timeout_timer = 1;
    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.bonus_timeout_active, 3);
    assert_eq!(sim.state.phase, Phase::Playing);
    assert!(sim.state.mario.alive);

    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.phase, Phase::Dying);
    assert!(sim.state.timeout_death);
    assert!(sim.state.mario.alive);

    sim.state.death_timer = 458;
    sim.step_frame(Action::Noop);
    assert!(!sim.state.mario.alive);
    assert!(!sim.state.timeout_death);
}

#[test]
fn screen_clear_transitions_to_the_next_screen_with_bonus_and_extra_life() {
    let mut sim = Sim::new(barrel_scene(1)).expect("valid scene");
    sim.state.score = 4000;
    sim.state.bonus_left = 39;
    sim.state.phase = Phase::ScreenClear;
    sim.state.transition_step = 22;
    sim.state.clear_stage = 0;
    sim.state.clear_timer = 0;
    sim.state.clear_countdown = 0;
    sim.state.latched_action = Action::Noop;
    for _ in 0..600 {
        sim.step_frame(Action::Noop);
        if sim.state.screen == ScreenKind::Rivets {
            sim.set_scene(rivet_scene(1)).expect("valid rivets");
            break;
        }
    }
    assert_eq!(sim.state.screen, ScreenKind::Rivets);
    assert_eq!(sim.state.level, 1);
    assert_eq!(sim.state.screen_position, 1);
    assert_eq!(sim.state.score, 7900);
    assert_eq!(sim.state.lives, 4);
    assert!(sim.state.extra_life_awarded);
    for _ in 0..400 {
        sim.step_frame(Action::Noop);
        if sim.state.phase == Phase::Playing {
            break;
        }
    }
    assert_eq!(sim.state.phase, Phase::Playing);
    assert_eq!(sim.state.screen, ScreenKind::Rivets);
    assert_eq!(sim.state.rivets_left, 8);
    assert_eq!(sim.state.bonus_left, 50);
    assert_eq!(fx_px(63), sim.state.mario.x);
    assert_eq!(fx_px(240), sim.state.mario.y);
}
