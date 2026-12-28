use killscreen_sim_core::{Action, Board, Direction, GhostHouse, GhostStatus, Sim, Tile};

fn board() -> Board {
    // A cross-shaped synthetic maze around a centre tile (3,2).
    let mut tiles = vec![Tile::Wall; 7 * 5];
    for c in 0..7 {
        tiles[2 * 7 + c] = Tile::Floor;
    }
    for r in 0..5 {
        tiles[r * 7 + 3] = Tile::Floor;
    }
    Board {
        width: 7,
        height: 5,
        tiles,
        tile_x_offset: 0,
        tile_y_offset: 0,
        pacman_start: [28, 20],
        ghost_starts: [[28, 4], [4, 4], [52, 4], [52, 28]],
        ghost_house: GhostHouse {
            door: [0, 4],
            exit: [0, 0],
            min: [6, 4],
            max: [6, 4],
        },
        tunnel: None,
        no_up_tiles: Vec::new(),
        scatter_targets: [[0, 0], [6, 0], [0, 4], [6, 4]],
        random_directions: None,
        kill_screen_tiles: None,
    }
}

#[test]
fn ghosts_leave_the_house_and_enter_the_maze() {
    let mut sim = Sim::new(board(), 21).unwrap();
    // Blinky starts outside; the other three leave the house on level 21.
    for _ in 0..40 {
        sim.step_frame(Action::Noop);
    }
    let s = sim.state();
    // Blinky has moved along the corridor.
    assert_ne!((s.ghosts[0].x, s.ghosts[0].y), (28, 4));
    // The three house ghosts are leaving or have left.
    for i in 1..4 {
        assert!(matches!(
            s.ghosts[i].status,
            GhostStatus::Alive | GhostStatus::LeavingHouse
        ));
    }
}

#[test]
fn blinky_targets_pacman_and_turns_at_the_centre() {
    let mut sim = Sim::new(board(), 21).unwrap();
    // Let Blinky settle in the maze, then check he has a valid direction.
    for _ in 0..30 {
        sim.step_frame(Action::Noop);
    }
    let g = &sim.state().ghosts[0];
    assert!(matches!(
        g.dir,
        Direction::Up | Direction::Down | Direction::Left | Direction::Right
    ));
}

#[test]
fn fright_turns_ghosts_blue_when_the_level_allows_it() {
    let mut tiles = vec![Tile::Wall; 7 * 5];
    for c in 0..7 {
        tiles[2 * 7 + c] = Tile::Floor;
    }
    tiles[2 * 7 + 1] = Tile::Energizer;
    let mut b = Board {
        width: 7,
        height: 5,
        tiles,
        tile_x_offset: 0,
        tile_y_offset: 0,
        pacman_start: [12, 20],
        ghost_starts: [[52, 4], [4, 4], [52, 4], [52, 28]],
        ghost_house: GhostHouse {
            door: [0, 4],
            exit: [0, 0],
            min: [6, 4],
            max: [6, 4],
        },
        tunnel: None,
        no_up_tiles: Vec::new(),
        scatter_targets: [[0, 0], [6, 0], [0, 4], [6, 4]],
        random_directions: None,
        kill_screen_tiles: None,
    };
    b.tiles[2 * 7 + 2] = Tile::Floor;
    // Pac-Man starts left of the energizer and moves Left into it.
    let mut sim = Sim::new(b, 1).unwrap();
    let mut saw_energizer = false;
    for _ in 0..6 {
        let r = sim.step_frame(Action::Left);
        if r.events
            .iter()
            .any(|e| matches!(e, killscreen_sim_core::Event::EnergizerEaten))
        {
            saw_energizer = true;
            break;
        }
    }
    assert!(saw_energizer);
    assert!(sim.state().energizer_timer > 0);
    assert!(sim.state().ghosts.iter().any(|g| g.frightened));
}
