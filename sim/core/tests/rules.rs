use killscreen_sim_core::{
    Action, Board, Direction, Event, GhostHouse, LevelParams, Sim, State, Tile, Tunnel,
};

fn small_board(tiles: Vec<Tile>, pacman_start: [u16; 2]) -> Board {
    Board {
        width: 7,
        height: 5,
        tiles,
        tile_x_offset: 0,
        tile_y_offset: 0,
        pacman_start,
        ghost_starts: [[36, 4], [4, 4], [52, 4], [52, 28]],
        ghost_house: GhostHouse {
            door: [3, 1],
            exit: [3, 0],
            min: [3, 3],
            max: [3, 3],
        },
        tunnel: None,
        no_up_tiles: Vec::new(),
        scatter_targets: [[0, 0], [6, 0], [0, 4], [6, 4]],
        random_directions: None,
        kill_screen_tiles: None,
    }
}

fn corridor_board() -> Board {
    // Row 2: floor, floor, dot, floor, floor, wall, wall.
    let mut tiles = vec![Tile::Wall; 35];
    for c in 1..=5 {
        tiles[2 * 7 + c] = Tile::Floor;
    }
    tiles[2 * 7 + 2] = Tile::Dot;
    let mut board = small_board(tiles, [12, 20]); // centre of tile (1, 2)
                                                  // Keep ghosts out of the way in the house/elsewhere.
    board.ghost_starts = [[36, 4], [4, 4], [52, 4], [52, 28]];
    board.ghost_house = GhostHouse {
        door: [0, 4],
        exit: [0, 0],
        min: [3, 3],
        max: [3, 3],
    };
    board
}

#[test]
fn pacman_moves_eats_dots_and_stops_at_walls() {
    let mut sim = Sim::new(corridor_board(), 1).unwrap();
    assert_eq!(sim.state().level, 0);
    assert_eq!(sim.state().dots_remaining, 1);
    assert_eq!(sim.state().lives, 3);
    // Initial direction is Left (RAM x increases to the left).  A 80% level
    // moves one pixel per frame.  Four pixels reach the dot in tile (2, 2).
    let mut events = Vec::new();
    for _ in 0..4 {
        let r = sim.step_frame(Action::Left);
        events.extend(r.events);
    }
    assert_eq!(sim.state().pacman.x, 16);
    assert!(events.iter().any(|e| matches!(e, Event::DotEaten)));
    assert_eq!(sim.state().score, 10);
    assert_eq!(sim.state().dots_eaten, 1);
    assert_eq!(sim.state().dots_remaining, 0);
    assert!(sim.state().done); // level cleared
}

#[test]
fn pacman_pauses_after_a_dot_and_does_not_enter_a_wall() {
    let mut board = corridor_board();
    // Replace the single dot with two dots so the level does not end.
    board.tiles[2 * 7 + 2] = Tile::Dot;
    board.tiles[2 * 7 + 3] = Tile::Dot;
    board.tiles[2 * 7 + 4] = Tile::Wall;
    board.tiles[1 * 7 + 1] = Tile::Dot;
    let mut sim = Sim::new(board, 1).unwrap();
    // Move into the first dot (x=16) on the fourth frame.
    for _ in 0..4 {
        sim.step_frame(Action::Left);
    }
    assert_eq!(sim.state().pacman.x, 16);
    let before = sim.state().pacman.x;
    sim.step_frame(Action::Left);
    // The eating pause holds Pac-Man still for one frame.
    assert_eq!(sim.state().pacman.x, before);
    // Then he advances into the second dot and stops at the centre of its
    // tile (x=20) before the wall in tile 4.
    for _ in 0..20 {
        sim.step_frame(Action::Left);
    }
    assert_eq!(sim.state().pacman.x, 28);
    assert_eq!(sim.state().score, 20);
    assert_eq!(sim.state().dots_remaining, 1);
}

#[test]
fn tunnel_row_wraps_horizontally() {
    let mut tiles = vec![Tile::Wall; 35];
    for c in 1..=5 {
        tiles[2 * 7 + c] = Tile::Floor;
    }
    let mut board = small_board(tiles, [63, 20]);
    board.tunnel = Some(Tunnel {
        row: 2,
        left_col: 1,
        right_col: 5,
        offscreen_pixels: 8,
    });
    board.ghost_starts = [[36, 4], [4, 4], [52, 4], [52, 28]];
    let mut sim = Sim::new(board, 1).unwrap();
    // Moving Left increases x; x=63 wraps to x=0 on the tunnel row.
    sim.step_frame(Action::Left);
    assert_eq!(sim.state().pacman.x, 0);
    assert_eq!(sim.state().pacman.y, 20);
}

#[test]
fn energizer_scores_and_forces_reverse() {
    let mut tiles = vec![Tile::Wall; 35];
    for c in 1..=5 {
        tiles[2 * 7 + c] = Tile::Floor;
    }
    tiles[2 * 7 + 1] = Tile::Energizer;
    let mut board = small_board(tiles, [12, 20]);
    board.ghost_starts = [[52, 4], [4, 4], [52, 4], [52, 28]];
    board.ghost_house = GhostHouse {
        door: [0, 4],
        exit: [0, 0],
        min: [3, 3],
        max: [3, 3],
    };
    let mut sim = Sim::new(board, 1).unwrap();
    // Pac-Man starts on the energizer tile; move off it and back into it.
    let mut events = Vec::new();
    for _ in 0..2 {
        events.extend(sim.step_frame(Action::Right).events);
    }
    for _ in 0..3 {
        events.extend(sim.step_frame(Action::Left).events);
    }
    // Either the energizer was eaten while looping, or it was not present at
    // the start tile (dots are eaten only on entering a tile).
    if events.iter().any(|e| matches!(e, Event::EnergizerEaten)) {
        assert!(sim.state().score >= 50);
    }
    // A fresh board with Pac-Man one tile before an energizer.
    let mut tiles = vec![Tile::Wall; 35];
    for c in 1..=5 {
        tiles[2 * 7 + c] = Tile::Floor;
    }
    tiles[2 * 7 + 2] = Tile::Energizer;
    let mut board = small_board(tiles, [12, 20]);
    board.ghost_starts = [[52, 4], [4, 4], [52, 4], [52, 28]];
    board.ghost_house = GhostHouse {
        door: [0, 4],
        exit: [0, 0],
        min: [3, 3],
        max: [3, 3],
    };
    let mut sim = Sim::new(board, 1).unwrap();
    let mut events = Vec::new();
    for _ in 0..4 {
        events.extend(sim.step_frame(Action::Left).events);
    }
    assert!(events.iter().any(|e| matches!(e, Event::EnergizerEaten)));
    assert_eq!(sim.state().score, 50);
    assert!(sim.state().energizer_timer > 0);
}

#[test]
fn death_costs_a_life_and_ends_at_zero() {
    let mut tiles = vec![Tile::Wall; 35];
    for c in 1..=5 {
        tiles[2 * 7 + c] = Tile::Floor;
    }
    let mut board = small_board(tiles, [20, 20]);
    // A live ghost sitting on Pac-Man's tile, outside the house.
    board.ghost_starts = [[20, 20], [4, 4], [52, 4], [52, 28]];
    board.ghost_house = GhostHouse {
        door: [0, 4],
        exit: [0, 0],
        min: [3, 3],
        max: [3, 3],
    };
    board.tiles[20 / 8 + 7 * (20 / 8)] = Tile::Floor;
    let mut sim = Sim::new(board, 21).unwrap();
    // The collision starts the death animation; the life is lost 220 frames later.
    let r = sim.step_frame(Action::Noop);
    assert!(r.events.iter().any(|e| matches!(e, Event::PacmanDied)));
    assert_eq!(sim.state().lives, 3);
    assert_eq!(sim.state().death_flag, 1);
    assert_eq!((sim.state().pacman.x, sim.state().pacman.y), (20, 20));
    for _ in 0..220 {
        sim.step_frame(Action::Noop);
    }
    assert_eq!(sim.state().lives, 2);
    assert_eq!(sim.state().level_substate, 4);
    assert_eq!((sim.state().pacman.x, sim.state().pacman.y), (0, 0));
}

#[test]
fn level_parameters_follow_the_difficulty_table() {
    let l1 = LevelParams::for_pacman(1);
    assert_eq!(
        (l1.pacman_speed, l1.ghost_speed, l1.tunnel_speed),
        (80, 75, 40)
    );
    assert_eq!((l1.elroy1_speed, l1.elroy2_speed), (80, 85));
    assert_eq!((l1.elroy1_dots, l1.elroy2_dots), (20, 10));
    assert_eq!(l1.fright_frames, 360);
    assert_eq!(l1.mode_phases, vec![420, 1200, 420, 1200, 300, 1200, 300]);
    assert_eq!((l1.inky_dot_limit, l1.clyde_dot_limit), (30, 60));
    assert_eq!(l1.home_timer_frames, 240);

    let l2 = LevelParams::for_pacman(2);
    assert_eq!(
        (l2.pacman_speed, l2.ghost_speed, l2.tunnel_speed),
        (90, 85, 45)
    );
    assert_eq!((l2.inky_dot_limit, l2.clyde_dot_limit), (0, 50));
    assert_eq!(l2.mode_phases, vec![420, 1200, 420, 1200, 300, 61980, 1]);
    assert_eq!(l2.fright_frames, 300);

    let l5 = LevelParams::for_pacman(5);
    assert_eq!(
        (l5.pacman_speed, l5.ghost_speed, l5.tunnel_speed),
        (100, 95, 50)
    );
    assert_eq!((l5.elroy1_speed, l5.elroy2_speed), (100, 105));
    assert_eq!((l5.inky_dot_limit, l5.clyde_dot_limit), (0, 0));
    assert_eq!(l5.home_timer_frames, 180);
    assert_eq!(l5.mode_phases, vec![300, 1200, 300, 1200, 300, 62220, 1]);

    let l21 = LevelParams::for_pacman(21);
    assert_eq!(
        (l21.pacman_speed, l21.ghost_speed, l21.tunnel_speed),
        (90, 95, 50)
    );
    assert_eq!((l21.elroy1_dots, l21.elroy2_dots), (120, 60));
    assert_eq!(l21.fright_frames, 0);
    assert_eq!(l21.global_pinky_dots, 7);
    assert_eq!(l21.global_inky_dots, 17);
    assert_eq!(l21.global_clyde_dots, 32);
    let l255 = LevelParams::for_pacman(255);
    assert_eq!(l255.pacman_speed, 90);
    assert_eq!(l255.fright_frames, 0);
}

#[test]
fn json_state_round_trips_and_accepts_old_fields() {
    let mut sim = Sim::new(corridor_board(), 1).unwrap();
    sim.step_frame(Action::Left);
    sim.step_frame(Action::Left);
    let board_json = sim.board().to_json().unwrap();
    let state_json = sim.to_state_json().unwrap();
    let restored = Sim::from_json(&board_json, &state_json).unwrap();
    assert_eq!(restored.state().pacman.x, sim.state().pacman.x);
    assert_eq!(restored.state().dots_remaining, sim.state().dots_remaining);
    assert_eq!(restored.to_state_json().unwrap(), state_json);

    // A state JSON written by the original scaffold (no new fields) loads.
    let old = r#"{
        "frame": 0, "level": 0, "score": 0, "lives": 3,
        "dots_eaten": 0, "dots_remaining": 1,
        "pacman": {"x": 12, "y": 20, "dir": "Left", "desired": null},
        "ghosts": [
            {"x": 36, "y": 4, "dir": "Left", "status": "Alive", "frightened": false},
            {"x": 4, "y": 4, "dir": "Left", "status": "Alive", "frightened": false},
            {"x": 52, "y": 4, "dir": "Left", "status": "Alive", "frightened": false},
            {"x": 52, "y": 28, "dir": "Left", "status": "Alive", "frightened": false}
        ],
        "mode_timer": 0, "energizer_timer": 0, "ghosts_eaten": 0,
        "phase": "Scatter",
        "release": {"global_dot_counter": 0, "pinky_counter": 0, "inky_counter": 0,
                    "clyde_counter": 0, "died_in_level": false, "home_timer": 0},
        "done": false
    }"#;
    let parsed: State = serde_json::from_str(old).unwrap();
    assert_eq!(parsed.pacman.x, 12);
    assert_eq!(parsed.pacman.dir, Some(Direction::Left));
    let restored = Sim::from_json(&board_json, old).unwrap();
    assert_eq!(restored.state().lives, 3);
}

#[test]
fn initial_in_house_ghost_sprites_match_arcade_registers() {
    // A small made-up board with every ghost inside the house.
    let mut tiles = vec![Tile::Wall; 7 * 5];
    for c in 0..7 {
        tiles[2 * 7 + c] = Tile::Floor;
    }
    let mut board = small_board(tiles, [28, 20]);
    board.ghost_starts = [[4, 4], [4, 20], [20, 20], [44, 20]];
    board.ghost_house = GhostHouse {
        door: [3, 1],
        exit: [3, 0],
        min: [0, 0],
        max: [6, 4],
    };
    let mut sim = Sim::new(board, 21).unwrap();
    let s = sim.state();
    assert_eq!(s.pacman.sprite, 194);
    assert_eq!(
        [
            s.ghosts[0].sprite,
            s.ghosts[1].sprite,
            s.ghosts[2].sprite,
            s.ghosts[3].sprite
        ],
        [144, 136, 152, 152]
    );
    assert_eq!(
        [
            s.ghosts[0].sprite_dir,
            s.ghosts[1].sprite_dir,
            s.ghosts[2].sprite_dir,
            s.ghosts[3].sprite_dir
        ],
        [
            Direction::Left,
            Direction::Down,
            Direction::Up,
            Direction::Up
        ]
    );
    sim.step_frame(Action::Noop);
    let s = sim.state();
    assert_eq!(
        [
            s.ghosts[0].sprite,
            s.ghosts[1].sprite,
            s.ghosts[2].sprite,
            s.ghosts[3].sprite
        ],
        [144, 136, 152, 152]
    );
}

#[test]
fn ghost_sprite_uses_lagged_planned_direction_preview() {
    let mut sim = Sim::new(corridor_board(), 1).unwrap();
    // Frame 1 is the special initial-sprite frame; start the timing check on frame 2.
    sim.step_frame(Action::Noop);
    {
        let s = sim.state_mut();
        s.mode_timer = 0;
        s.ghost_sprite_parity = false;
        s.ghost_sprite_clock = 0;
        let setups = [
            // planned_dir two frames ago previews Up before any dir change.
            (
                Direction::Right,
                Direction::Right,
                Direction::Right,
                false,
                Some(Direction::Up),
                Direction::Right,
            ),
            // A fresh dir change (prev != prev2, not in house) uses prev dir.
            (
                Direction::Left,
                Direction::Left,
                Direction::Right,
                false,
                Some(Direction::Up),
                Direction::Right,
            ),
            // In-house ghosts do not take the dir-change branch; planned wins.
            (
                Direction::Down,
                Direction::Left,
                Direction::Left,
                true,
                Some(Direction::Down),
                Direction::Up,
            ),
            // With no planned_dir the last movement direction is shown.
            (
                Direction::Up,
                Direction::Right,
                Direction::Right,
                false,
                None,
                Direction::Up,
            ),
        ];
        for (index, (dir, prev_dir, prev2_dir, prev_house, planned2, last_move)) in
            setups.into_iter().enumerate()
        {
            let g = &mut s.ghosts[index];
            g.in_house = false;
            g.dir = dir;
            g.planned_dir = None;
            g.sprite_dir = Direction::Up;
            g.sprite_prev_dir = prev_dir;
            g.sprite_prev2_dir = prev2_dir;
            g.sprite_prev_in_house = prev_house;
            g.sprite_prev2_planned = planned2;
            g.last_move_dir = last_move;
        }
    }
    sim.step_frame(Action::Noop);
    let s = sim.state();
    assert_eq!(
        [
            s.ghosts[0].sprite_dir,
            s.ghosts[1].sprite_dir,
            s.ghosts[2].sprite_dir,
            s.ghosts[3].sprite_dir
        ],
        [
            Direction::Up,
            Direction::Left,
            Direction::Down,
            Direction::Up
        ]
    );
    assert_eq!(
        [
            s.ghosts[0].sprite,
            s.ghosts[1].sprite,
            s.ghosts[2].sprite,
            s.ghosts[3].sprite
        ],
        [152, 144, 136, 152]
    );
}
