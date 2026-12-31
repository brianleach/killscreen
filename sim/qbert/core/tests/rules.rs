use killscreen_qbert_core::{Action, Phase, Scene, Sim};

fn scene() -> Scene {
    Scene::from_json(include_str!("../../validation/synthetic_scene.json")).unwrap()
}

#[test]
fn a_hop_takes_its_measured_fixed_point_path_and_scores_a_cube() {
    let mut sim = Sim::new(scene()).unwrap();
    sim.step_frame(Action::DownLeft); // latched
    assert_eq!((sim.state.qbert.row, sim.state.qbert.col, sim.state.qbert.timer), (1, 1, 16));
    sim.step_frame(Action::Noop); // hop starts
    assert_eq!((sim.state.qbert.row, sim.state.qbert.col, sim.state.qbert.timer), (2, 2, 0));
    assert_eq!(sim.state.qbert.x_fp, 32255);
    assert_eq!(sim.state.qbert.y_fp, 51967);
    for _ in 0..25 { sim.step_frame(Action::Noop); }
    assert_eq!(sim.state.qbert.timer, 0);
    assert_eq!((sim.state.qbert.x_fp >> 8, sim.state.qbert.y_fp >> 8), (110, 179));
    sim.step_frame(Action::Noop); // landing
    assert_eq!(sim.state.qbert.timer, 24);
    assert_eq!(sim.state.score, 25);
    assert_eq!(sim.state.cubes[2], sim.state.color_target);
}

#[test]
fn a_round_clear_pays_bonus_and_unused_discs_then_starts_the_next_round() {
    let mut sc = scene();
    sc.rounds.push(sc.rounds[0].clone());
    sc.rounds[1].color_start = 1;
    sc.rounds[1].color_target = 2;
    sc.rounds[1].color_other = 0;
    let mut sim = Sim::new(sc).unwrap();
    sim.state.cubes = [sim.state.color_target; 28];
    sim.state.cubes[1] = sim.state.color_start;
    sim.state.qbert.row = 2;
    sim.state.qbert.col = 1;
    sim.state.qbert.timer = 0;
    sim.state.qbert.hop = Some(killscreen_qbert_core::Hop { mv: Some(killscreen_qbert_core::CubeMove::UpRight), moves: 25 });
    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.phase, Phase::RoundClear);
    assert_eq!(sim.state.score, 25);
    for _ in 0..124 { sim.step_frame(Action::Noop); }
    assert_eq!(sim.state.score, 25);
    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.score, 1025);
    for _ in 0..89 { sim.step_frame(Action::Noop); }
    assert_eq!(sim.state.score, 1025);
    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.score, 1075);
    for _ in 0..24 { sim.step_frame(Action::Noop); }
    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.score, 1125);
    for _ in 0..24 { sim.step_frame(Action::Noop); }
    sim.step_frame(Action::Noop);
    assert_eq!(sim.state.level, 1);
    for _ in 0..3 { sim.step_frame(Action::Noop); }
    assert_eq!((sim.state.qbert.row, sim.state.qbert.col, sim.state.qbert.timer), (1, 1, 16));
    assert_eq!(sim.state.phase, Phase::Playing);
}
