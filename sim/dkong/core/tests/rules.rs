mod common;

use common::made_up_tables;
use killscreen_dkong_core::{
    Action, BarrelGirder, BarrelScene, Event, Facing, Item, ItemKind, Ladder, Phase, Platform,
    Point, RngState, Scene, ScreenKind, Sim, StepResult, bonus_start_hundreds, fx_px,
    fx_to_px, screen_order,
};

fn base_scene() -> Scene {
    Scene {
        name: "synthetic".into(),
        screen: ScreenKind::Synthetic,
        level: 1,
        screen_position: 0,
        initial_lives: 3,
        bonus_start_hundreds: 50,
        world_left: 16,
        world_right: 232,
        world_top: 0,
        world_bottom: 224,
        spawn: Point { x: 40, y: 100 },
        platforms: vec![
            Platform {
                x0: 16,
                y0: 100,
                x1: 232,
                y1: 100,
            },
            Platform {
                x0: 80,
                y0: 60,
                x1: 120,
                y1: 60,
            },
        ],
        ladders: vec![Ladder {
            x: 100,
            bottom_y: 100,
            top_y: 60,
            broken: false,
        }],
        items: Vec::new(),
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

/// Hold `action` as already latched for `frames` active frames.
fn hold(sim: &mut Sim, action: Action, frames: usize) -> StepResult {
    sim.state.latched_action = action;
    let mut events = Vec::new();
    let mut done = sim.state.done;
    let mut left = frames;
    while left > 0 {
        let chunk = left.min(u8::MAX as usize) as u8;
        let result = sim.step(action, chunk);
        events.extend(result.events);
        done = result.done;
        left -= chunk as usize;
        if done {
            break;
        }
    }
    StepResult { events, done }
}

fn frame(sim: &mut Sim, action: Action) -> StepResult {
    hold(sim, action, 1)
}

#[test]
fn input_is_read_one_frame_late() {
    let mut sim = sim_for(base_scene());
    sim.step_frame(Action::Right);
    assert_eq!(fx_to_px(sim.state.mario.x), 40);
    sim.step_frame(Action::Right);
    assert_eq!(fx_to_px(sim.state.mario.x), 41);
}

#[test]
fn walk_moves_two_pixels_every_three_frames() {
    let mut sim = sim_for(base_scene());
    frame(&mut sim, Action::Right);
    assert_eq!(fx_to_px(sim.state.mario.x), 41);
    frame(&mut sim, Action::Right);
    assert_eq!(fx_to_px(sim.state.mario.x), 41);
    frame(&mut sim, Action::Right);
    assert_eq!(fx_to_px(sim.state.mario.x), 42);
    hold(&mut sim, Action::Right, 3);
    assert_eq!(fx_to_px(sim.state.mario.x), 44);
    assert_eq!(sim.state.mario.facing, Facing::Right);

    hold(&mut sim, Action::Left, 3);
    assert_eq!(fx_to_px(sim.state.mario.x), 42);
    assert_eq!(sim.state.mario.facing, Facing::Left);
    assert_eq!(fx_to_px(sim.state.mario.y), 100);
}

#[test]
fn jump_arc_matches_measured_heights_and_lands_after_42_air_frames() {
    let mut sim = sim_for(base_scene());
    let takeoff = frame(&mut sim, Action::Jump);
    assert!(takeoff.events.contains(&Event::Jumped));
    assert!(sim.state.mario.jumping);
    assert_eq!(sim.state.mario.jump_frames, 0);
    assert_eq!(fx_to_px(sim.state.mario.y), 100);

    for frame_no in 1..=41 {
        let result = frame(&mut sim, Action::Noop);
        assert!(result.events.is_empty(), "frame {frame_no}");
        assert!(sim.state.mario.jumping, "frame {frame_no}");
        let expected = 100 * 256 - 328 * frame_no + 8 * frame_no * frame_no;
        assert_eq!(sim.state.mario.y, expected, "frame {frame_no}");
        if frame_no == 20 || frame_no == 21 {
            assert_eq!(fx_to_px(sim.state.mario.y), 86);
            assert_eq!(sim.state.mario.y - fx_px(86), 224);
        }
        if frame_no == 41 {
            assert_eq!(sim.state.mario.y, fx_px(100));
        }
    }
    assert!(sim.state.mario.past_apex);
    let landed = frame(&mut sim, Action::Noop);
    assert!(landed.events.contains(&Event::Landed));
    assert!(!sim.state.mario.jumping);
    assert_eq!(sim.state.mario.landing, 4);
    assert_eq!(sim.state.mario.y, fx_px(100) + 80);
    assert!(!sim.state.mario.past_apex);
    assert_eq!(sim.state.mario.jump_frames, 42);
}

#[test]
fn landing_pause_ignores_controls_for_four_frames() {
    let mut sim = sim_for(base_scene());
    frame(&mut sim, Action::Jump);
    for _ in 0..42 {
        frame(&mut sim, Action::Noop);
    }
    assert_eq!(sim.state.mario.landing, 4);
    for _ in 0..4 {
        frame(&mut sim, Action::Right);
    }
    assert_eq!(fx_to_px(sim.state.mario.x), 40);
    assert_eq!(sim.state.mario.landing, 0);
    hold(&mut sim, Action::Right, 3);
    assert_eq!(fx_to_px(sim.state.mario.x), 42);
}

#[test]
fn jump_moves_half_pixel_per_frame_with_no_air_control() {
    let mut sim = sim_for(base_scene());
    frame(&mut sim, Action::JumpRight);
    for _ in 0..42 {
        frame(&mut sim, Action::Left);
    }
    assert_eq!(sim.state.mario.x, fx_px(40) + 42 * 128);
    assert_eq!(fx_to_px(sim.state.mario.x), 61);
    assert!(!sim.state.mario.jumping);
}

#[test]
fn wall_bounce_flips_facing_and_returns_to_start() {
    let mut scene = base_scene();
    scene.world_left = 22;
    scene.platforms[0].x0 = 22;
    scene.spawn.x = 30;
    let mut sim = sim_for(scene);
    frame(&mut sim, Action::JumpLeft);
    let mut bounced = false;
    let mut air_frames = 0;
    while sim.state.mario.jumping {
        let result = frame(&mut sim, Action::Noop);
        air_frames += 1;
        if sim.state.mario.facing == Facing::Right {
            bounced = true;
            assert_eq!(sim.state.mario.vx, 128);
        }
        assert!(air_frames < 100, "did not land");
        if result.events.contains(&Event::Landed) {
            break;
        }
    }
    assert!(bounced);
    assert!(!sim.state.mario.jumping);
    assert!(sim.state.mario.x >= fx_px(22));
    assert!((32..=34).contains(&air_frames), "air frames {air_frames}");
}

#[test]
fn walk_off_edge_falls_and_dies_only_after_fifteen_pixels() {
    let mut scene = base_scene();
    scene.spawn.x = 45;
    scene.platforms = vec![
        Platform {
            x0: 30,
            y0: 100,
            x1: 50,
            y1: 100,
        },
        Platform {
            x0: 30,
            y0: 114,
            x1: 70,
            y1: 114,
        },
    ];
    scene.ladders.clear();
    let mut sim = sim_for(scene.clone());
    for _ in 0..9 {
        frame(&mut sim, Action::Right);
    }
    assert!(sim.state.mario.jumping, "should have walked off the edge");
    let mut died = false;
    for _ in 0..80 {
        let result = frame(&mut sim, Action::Noop);
        if result.events.contains(&Event::LifeLost) {
            died = true;
            break;
        }
    }
    assert!(!died, "a 14 px drop must be safe");
    assert_eq!(sim.state.lives, 3);
    assert_eq!(fx_to_px(sim.state.mario.y), 114);

    scene.platforms[1].y0 = 115;
    scene.platforms[1].y1 = 115;
    let mut sim = sim_for(scene);
    for _ in 0..9 {
        frame(&mut sim, Action::Right);
    }
    assert!(sim.state.mario.jumping, "should have walked off the edge");
    let mut died = false;
    for _ in 0..80 {
        let result = frame(&mut sim, Action::Noop);
        if result.events.contains(&Event::LifeLost) {
            died = true;
            break;
        }
    }
    assert!(died, "a 15 px drop must kill");
    assert_eq!(sim.state.phase, Phase::Dying);
    hold(&mut sim, Action::Noop, 297);
    assert_eq!(sim.state.lives, 2);
}

#[test]
fn ladder_climbs_two_pixels_every_five_up_and_every_four_down() {
    let mut scene = base_scene();
    scene.spawn = Point { x: 100, y: 100 };
    let mut sim = sim_for(scene);
    frame(&mut sim, Action::Up);
    assert!(!sim.state.mario.on_ladder);
    frame(&mut sim, Action::Up);
    assert!(sim.state.mario.on_ladder);
    assert_eq!(fx_to_px(sim.state.mario.y), 98);
    hold(&mut sim, Action::Up, 5);
    assert_eq!(fx_to_px(sim.state.mario.y), 96);
    hold(&mut sim, Action::Up, 90);
    assert_eq!(fx_to_px(sim.state.mario.y), 60);
    assert!(!sim.state.mario.on_ladder);

    sim.state.mario.walk_phase = 0;
    frame(&mut sim, Action::Down);
    assert!(sim.state.mario.on_ladder);
    assert_eq!(fx_to_px(sim.state.mario.y), 62);
    hold(&mut sim, Action::Down, 4);
    assert_eq!(fx_to_px(sim.state.mario.y), 64);
    hold(&mut sim, Action::Down, 72);
    assert_eq!(fx_to_px(sim.state.mario.y), 100);
    assert!(!sim.state.mario.on_ladder);
}

#[test]
fn broken_ladders_cannot_be_climbed() {
    let mut scene = base_scene();
    scene.spawn = Point { x: 100, y: 100 };
    scene.ladders[0].broken = true;
    let mut sim = sim_for(scene);
    frame(&mut sim, Action::Up);
    frame(&mut sim, Action::Up);
    assert!(!sim.state.mario.on_ladder);
    assert_eq!(fx_to_px(sim.state.mario.y), 100);
}

#[test]
fn collectibles_score_once_and_extra_life_fires_at_seven_thousand() {
    let mut scene = base_scene();
    scene.items = vec![
        Item {
            id: 1,
            x: 35,
            y: 95,
            w: 10,
            h: 10,
            kind: ItemKind::Collectible,
            points: 6900,
        },
        Item {
            id: 2,
            x: 35,
            y: 95,
            w: 10,
            h: 10,
            kind: ItemKind::Collectible,
            points: 200,
        },
    ];
    let mut sim = sim_for(scene);
    let result = frame(&mut sim, Action::Noop);
    assert_eq!(sim.state.score, 7100);
    assert_eq!(sim.state.lives, 4);
    assert!(sim.state.extra_life_awarded);
    assert_eq!(
        result.events,
        vec![
            Event::Scored {
                item: 1,
                points: 6900
            },
            Event::Scored {
                item: 2,
                points: 200
            },
            Event::ExtraLife,
        ]
    );
    let again = frame(&mut sim, Action::Noop);
    assert!(again.events.is_empty());
    assert_eq!(sim.state.score, 7100);
    assert_eq!(sim.state.lives, 4);
}

#[test]
fn goal_clears_the_screen_and_ends_the_episode() {
    let mut scene = base_scene();
    scene.items = vec![Item {
        id: 9,
        x: 35,
        y: 95,
        w: 10,
        h: 10,
        kind: ItemKind::Goal,
        points: 0,
    }];
    let mut sim = sim_for(scene);
    let result = frame(&mut sim, Action::Noop);
    assert_eq!(result.events, vec![Event::ScreenCleared]);
    assert!(result.done);
    assert_eq!(sim.state.phase, Phase::ScreenClear);
}

#[test]
fn hazards_cost_lives_then_end_the_game_after_the_last_life() {
    let mut scene = base_scene();
    scene.items = vec![Item {
        id: 3,
        x: 60,
        y: 95,
        w: 10,
        h: 10,
        kind: ItemKind::Hazard,
        points: 0,
    }];
    let mut sim = sim_for(scene);
    let mut events = Vec::new();
    for _ in 0..60 {
        let result = frame(&mut sim, Action::Right);
        events.extend(result.events);
        if sim.state.phase == Phase::Dying {
            break;
        }
    }
    assert!(events.contains(&Event::LifeLost));
    assert_eq!(sim.state.lives, 3);
    hold(&mut sim, Action::Noop, 297);
    assert_eq!(sim.state.lives, 2);
    let mut respawned = false;
    for _ in 0..240 {
        let result = frame(&mut sim, Action::Noop);
        if result.events.contains(&Event::Respawned) {
            respawned = true;
            break;
        }
    }
    assert!(respawned);
    assert_eq!(sim.state.phase, Phase::Playing);
    assert_eq!(fx_to_px(sim.state.mario.x), 40);

    for life in (1..=2).rev() {
        for _ in 0..60 {
            let result = frame(&mut sim, Action::Right);
            if result.events.contains(&Event::LifeLost) {
                break;
            }
        }
        hold(&mut sim, Action::Noop, 297);
        assert_eq!(sim.state.lives, life - 1);
        if life > 1 {
            let mut done = false;
            for _ in 0..240 {
                let result = frame(&mut sim, Action::Noop);
                if result.events.contains(&Event::Respawned) {
                    done = true;
                    break;
                }
            }
            assert!(done);
        }
    }
    assert_eq!(sim.state.lives, 0);
    assert_eq!(sim.state.phase, Phase::GameOver);
    assert!(sim.state.done);
}

#[test]
fn jump_does_not_retrigger_while_the_button_stays_down() {
    let mut sim = sim_for(base_scene());
    frame(&mut sim, Action::Jump);
    for _ in 0..42 {
        frame(&mut sim, Action::Jump);
    }
    assert!(!sim.state.mario.jumping);
    assert_eq!(sim.state.mario.landing, 4);
    for _ in 0..10 {
        frame(&mut sim, Action::Jump);
    }
    assert!(!sim.state.mario.jumping);
    assert_eq!(sim.state.mario.landing, 0);
    frame(&mut sim, Action::Noop);
    frame(&mut sim, Action::Jump);
    assert!(sim.state.mario.jumping);
}

#[test]
fn save_load_clone_and_chunked_stepping_replay_exactly() {
    let scene = base_scene();
    let scene_json = scene.to_json().unwrap();
    let mut a = sim_for(scene.clone());
    let mut b = sim_for(scene);
    let actions = [
        Action::Right,
        Action::Right,
        Action::JumpRight,
        Action::Noop,
        Action::Noop,
        Action::Left,
        Action::Jump,
        Action::Noop,
    ];
    for action in actions {
        a.step(action, 3);
        b.step(action, 3);
    }
    assert_eq!(a.state, b.state);

    let clone = a.clone();
    let restored = Sim::from_json(&scene_json, &a.to_state_json().unwrap()).unwrap();
    assert_eq!(clone.state, a.state);
    assert_eq!(restored.state, a.state);

    let mut clone = clone;
    let mut restored = restored;
    let mut original = a;
    for _ in 0..40 {
        original.step(Action::Right, 2);
        clone.step(Action::Right, 2);
        restored.step(Action::Right, 2);
    }
    assert_eq!(original.state, clone.state);
    assert_eq!(original.state, restored.state);
}

#[test]
fn one_frame_calls_equal_one_chunked_call() {
    let scene = base_scene();
    let mut one = sim_for(scene.clone());
    let mut chunked = sim_for(scene);
    for _ in 0..15 {
        one.step(Action::Right, 1);
    }
    chunked.step(Action::Right, 15);
    assert_eq!(one.state, chunked.state);
}

#[test]
fn rng_ticks_once_per_frame_and_is_reproducible() {
    let mut scene = base_scene();
    scene.rng = RngState {
        random: 1,
        frame_clock: 0,
        idle_loops: 2,
    };
    let mut a = sim_for(scene.clone());
    let mut b = sim_for(scene);
    a.step(Action::Noop, 1);
    b.step(Action::Noop, 1);
    assert_eq!(a.state.rng.frame_clock, 255);
    assert_eq!(a.state.rng.random, 2);
    assert_eq!(a.state, b.state);
    a.step(Action::Noop, 1);
    assert_eq!(a.state.rng.frame_clock, 254);
    assert_eq!(a.state.rng.random, 2u8.wrapping_add(254).wrapping_add(2));
}

#[test]
fn bonus_and_screen_tables_match_the_measured_rules() {
    assert_eq!(bonus_start_hundreds(1), 50);
    assert_eq!(bonus_start_hundreds(2), 60);
    assert_eq!(bonus_start_hundreds(3), 70);
    assert_eq!(bonus_start_hundreds(4), 80);
    assert_eq!(bonus_start_hundreds(5), 80);
    assert_eq!(bonus_start_hundreds(21), 80);
    assert_eq!(bonus_start_hundreds(22), 4);
    assert_eq!(bonus_start_hundreds(23), 14);

    assert_eq!(
        screen_order(1),
        &[ScreenKind::Barrels, ScreenKind::Rivets]
    );
    assert_eq!(
        screen_order(2),
        &[
            ScreenKind::Barrels,
            ScreenKind::Elevators,
            ScreenKind::Rivets
        ]
    );
    assert_eq!(screen_order(3).len(), 4);
    assert_eq!(screen_order(4).len(), 5);
    assert_eq!(screen_order(5).len(), 6);
    assert_eq!(screen_order(22), screen_order(5));
}

#[test]
fn scene_validation_rejects_bad_geometry() {
    let mut scene = base_scene();
    scene.platforms.clear();
    assert!(Sim::new(scene).is_err());

    let mut scene = base_scene();
    scene.spawn = Point { x: 40, y: 90 };
    assert!(Sim::new(scene).is_err());

    let mut scene = base_scene();
    scene.ladders[0].top_y = 101;
    assert!(Sim::new(scene).is_err());

    let mut scene = base_scene();
    scene.difficulty = 6;
    assert!(Sim::new(scene).is_err());
}

#[test]
fn slope_follows_platform_height() {
    let mut scene = base_scene();
    scene.platforms[0] = Platform {
        x0: 16,
        y0: 100,
        x1: 232,
        y1: 90,
    };
    scene.spawn = Point { x: 40, y: 99 };
    let mut sim = sim_for(scene);
    let start_y = fx_to_px(sim.state.mario.y);
    hold(&mut sim, Action::Right, 30);
    assert!(fx_to_px(sim.state.mario.x) > 50);
    assert!(fx_to_px(sim.state.mario.y) < start_y);
}

#[test]
fn synthetic_barrel_scene_throw_sequence() {
    let top = Platform {
        x0: 16,
        y0: 76,
        x1: 239,
        y1: 76,
    };
    let bottom = Platform {
        x0: 16,
        y0: 240,
        x1: 239,
        y1: 240,
    };
    let scene = Scene {
        name: "synthetic_barrel".into(),
        screen: ScreenKind::Barrels,
        level: 1,
        screen_position: 0,
        initial_lives: 3,
        bonus_start_hundreds: 50,
        world_left: 16,
        world_right: 239,
        world_top: 0,
        world_bottom: 240,
        spawn: Point { x: 200, y: 240 },
        platforms: vec![top, bottom],
        ladders: Vec::new(),
        items: Vec::new(),
        difficulty: 1,
        fall_death_px: 15,
        extra_life_score: 7000,
        rng: RngState::default(),
        barrel: Some(BarrelScene {
            girders: vec![
                BarrelGirder {
                    segments: vec![bottom],
                },
                BarrelGirder {
                    segments: vec![top],
                },
            ],
            goal_y: 48,
        }),
        tables: made_up_tables(),
    };
    let mut sim = sim_for(scene);
    frame(&mut sim, Action::Noop);
    assert_eq!(sim.state.next_barrel, 0x81);
    assert_eq!(sim.state.blue_bonus, 42);
    assert!(sim.state.throw_wanted);
    assert!(!sim.state.throwing);

    frame(&mut sim, Action::Noop);
    assert_eq!(sim.state.bonus_left, 49);
    assert!(sim.state.throwing);
    assert_eq!(sim.state.barrels[0].status, 2);
    assert_eq!(sim.state.barrels[0].throw_timer, 25);
    assert!(sim.state.barrels[0].throw_wild);

    hold(&mut sim, Action::Noop, 25);
    assert!(!sim.state.throwing);
    assert_eq!(sim.state.barrels[0].status, 1);
    assert!(sim.state.barrels[0].wild);
    assert_eq!(sim.state.barrels[0].x, fx_px(59));
    assert_eq!(sim.state.barrels[0].y, fx_px(77));
    assert_eq!(sim.state.next_barrel, 2);
    assert!(sim.state.throw_wanted);

    frame(&mut sim, Action::Noop);
    assert_eq!(sim.state.barrels[1].status, 2);
    assert_eq!(sim.state.barrels[1].throw_timer, 96);
    assert_eq!(sim.state.bonus_left, 48);
    hold(&mut sim, Action::Noop, 96);
    assert_eq!(sim.state.barrels[1].status, 1);
    assert!(!sim.state.barrels[1].wild);
    assert_eq!(sim.state.barrels[1].motion, 2);
    assert_eq!(sim.state.barrels[1].x, fx_px(89));
    assert_eq!(sim.state.barrels[1].y, fx_px(78));
    assert_eq!(sim.state.next_barrel, 0);
    assert!(sim.state.throw_wanted);

    frame(&mut sim, Action::Noop);
    assert_eq!(sim.state.barrels[2].status, 2);
    hold(&mut sim, Action::Noop, 96);
    assert_eq!(sim.state.barrels[2].status, 1);
    assert!(!sim.state.throw_wanted);
}
