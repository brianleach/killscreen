use killscreen_dkong_core::{
    Action, Event, Facing, Item, ItemKind, Ladder, Phase, Platform, Point, RngState, Scene,
    ScreenKind, Sim, bonus_start_hundreds, fx_px, fx_to_px, screen_order,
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
    }
}

fn sim_for(scene: Scene) -> Sim {
    Sim::new(scene).expect("valid synthetic scene")
}

#[test]
fn walk_moves_two_pixels_every_three_frames() {
    let mut sim = sim_for(base_scene());
    sim.step(Action::Right, 2);
    assert_eq!(fx_to_px(sim.state.mario.x), 40);
    sim.step(Action::Right, 1);
    assert_eq!(fx_to_px(sim.state.mario.x), 42);
    sim.step(Action::Right, 3);
    assert_eq!(fx_to_px(sim.state.mario.x), 44);
    assert_eq!(sim.state.mario.facing, Facing::Right);

    sim.step(Action::Left, 3);
    assert_eq!(fx_to_px(sim.state.mario.x), 42);
    assert_eq!(sim.state.mario.facing, Facing::Left);
    assert_eq!(fx_to_px(sim.state.mario.y), 100);
}

#[test]
fn jump_arc_matches_measured_heights_and_lands_after_42_air_frames() {
    let mut sim = sim_for(base_scene());
    let takeoff = sim.step_frame(Action::Jump);
    assert!(takeoff.events.contains(&Event::Jumped));
    assert!(sim.state.mario.jumping);
    assert_eq!(sim.state.mario.jump_frames, 0);
    assert_eq!(fx_to_px(sim.state.mario.y), 100);

    for frame in 1..=41 {
        let result = sim.step_frame(Action::Noop);
        assert!(result.events.is_empty(), "frame {frame}");
        assert!(sim.state.mario.jumping, "frame {frame}");
        let expected = 100 * 256 - 328 * frame + 8 * frame * frame;
        assert_eq!(sim.state.mario.y, expected, "frame {frame}");
        if frame == 20 || frame == 21 {
            assert_eq!(fx_to_px(sim.state.mario.y), 86);
            assert_eq!(sim.state.mario.y - fx_px(86), 224);
        }
        if frame == 41 {
            assert_eq!(sim.state.mario.y, fx_px(100));
        }
    }
    assert!(sim.state.mario.past_apex);
    let landed = sim.step_frame(Action::Noop);
    assert!(landed.events.contains(&Event::Landed));
    assert!(!sim.state.mario.jumping);
    assert_eq!(sim.state.mario.landing, 4);
    assert_eq!(sim.state.mario.y, fx_px(100));
    assert_eq!(sim.state.mario.jump_frames, 42);
}

#[test]
fn landing_pause_ignores_controls_for_four_frames() {
    let mut sim = sim_for(base_scene());
    sim.step_frame(Action::Jump);
    for _ in 0..42 {
        sim.step_frame(Action::Noop);
    }
    assert_eq!(sim.state.mario.landing, 4);
    for _ in 0..4 {
        sim.step_frame(Action::Right);
    }
    assert_eq!(fx_to_px(sim.state.mario.x), 40);
    assert_eq!(sim.state.mario.landing, 0);
    sim.step(Action::Right, 3);
    assert_eq!(fx_to_px(sim.state.mario.x), 42);
}

#[test]
fn jump_moves_half_pixel_per_frame_with_no_air_control() {
    let mut sim = sim_for(base_scene());
    sim.step_frame(Action::JumpRight);
    for _ in 0..42 {
        sim.step_frame(Action::Left);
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
    sim.step_frame(Action::JumpLeft);
    let mut bounced = false;
    let mut air_frames = 0;
    while sim.state.mario.jumping {
        let result = sim.step_frame(Action::Noop);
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
    // Time to the wall is 16 air frames; the measured rule gives twice that in the air.
    assert!((32..=33).contains(&air_frames), "air frames {air_frames}");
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
        sim.step_frame(Action::Right);
    }
    assert!(sim.state.mario.jumping, "should have walked off the edge");
    let mut died = false;
    for _ in 0..80 {
        let result = sim.step_frame(Action::Noop);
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
        sim.step_frame(Action::Right);
    }
    assert!(sim.state.mario.jumping, "should have walked off the edge");
    let mut died = false;
    for _ in 0..80 {
        let result = sim.step_frame(Action::Noop);
        if result.events.contains(&Event::LifeLost) {
            died = true;
            break;
        }
    }
    assert!(died, "a 15 px drop must kill");
    assert_eq!(sim.state.lives, 2);
    assert_eq!(sim.state.phase, Phase::Dying);
}

#[test]
fn ladder_climbs_two_pixels_every_five_up_and_every_four_down() {
    let mut scene = base_scene();
    scene.spawn = Point { x: 100, y: 100 };
    let mut sim = sim_for(scene);
    sim.step_frame(Action::Up);
    assert!(sim.state.mario.on_ladder);
    assert_eq!(fx_to_px(sim.state.mario.y), 100);
    sim.step(Action::Up, 5);
    assert_eq!(fx_to_px(sim.state.mario.y), 98);
    sim.step(Action::Up, 95);
    assert_eq!(fx_to_px(sim.state.mario.y), 60);
    assert!(!sim.state.mario.on_ladder);

    sim.step_frame(Action::Down);
    assert!(sim.state.mario.on_ladder);
    assert_eq!(fx_to_px(sim.state.mario.y), 60);
    sim.step(Action::Down, 4);
    assert_eq!(fx_to_px(sim.state.mario.y), 62);
    sim.step(Action::Down, 76);
    assert_eq!(fx_to_px(sim.state.mario.y), 100);
    assert!(!sim.state.mario.on_ladder);
}

#[test]
fn broken_ladders_cannot_be_climbed() {
    let mut scene = base_scene();
    scene.spawn = Point { x: 100, y: 100 };
    scene.ladders[0].broken = true;
    let mut sim = sim_for(scene);
    sim.step_frame(Action::Up);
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
    let result = sim.step_frame(Action::Noop);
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
    let again = sim.step_frame(Action::Noop);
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
    let result = sim.step_frame(Action::Noop);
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
    // Walk into the hazard at x=60.
    let mut events = Vec::new();
    for _ in 0..60 {
        let result = sim.step_frame(Action::Right);
        events.extend(result.events);
        if sim.state.phase == Phase::Dying {
            break;
        }
    }
    assert!(events.contains(&Event::LifeLost));
    assert_eq!(sim.state.lives, 2);
    // The death pause respawns at the spawn point.
    let mut respawned = false;
    for _ in 0..70 {
        let result = sim.step_frame(Action::Noop);
        if result.events.contains(&Event::Respawned) {
            respawned = true;
            break;
        }
    }
    assert!(respawned);
    assert_eq!(sim.state.phase, Phase::Playing);
    assert_eq!(fx_to_px(sim.state.mario.x), 40);

    // Two more deaths end the game.
    for life in (1..=2).rev() {
        for _ in 0..60 {
            let result = sim.step_frame(Action::Right);
            if result.events.contains(&Event::LifeLost) {
                break;
            }
        }
        assert_eq!(sim.state.lives, life - 1);
        let mut done = false;
        for _ in 0..70 {
            let result = sim.step_frame(Action::Noop);
            if result.events.contains(&Event::Respawned) || result.done {
                done = true;
                break;
            }
        }
        assert!(done);
    }
    assert_eq!(sim.state.lives, 0);
    assert_eq!(sim.state.phase, Phase::GameOver);
    assert!(sim.state.done);
}

#[test]
fn jump_does_not_retrigger_while_the_button_stays_down() {
    let mut sim = sim_for(base_scene());
    sim.step_frame(Action::Jump);
    for _ in 0..42 {
        sim.step_frame(Action::Jump);
    }
    assert!(!sim.state.mario.jumping);
    assert_eq!(sim.state.mario.landing, 4);
    for _ in 0..10 {
        sim.step_frame(Action::Jump);
    }
    assert!(!sim.state.mario.jumping);
    assert_eq!(sim.state.mario.landing, 0);
    sim.step_frame(Action::Noop);
    sim.step_frame(Action::Jump);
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
    sim.step(Action::Right, 30);
    assert!(fx_to_px(sim.state.mario.x) > 50);
    assert!(fx_to_px(sim.state.mario.y) < start_y);
}
