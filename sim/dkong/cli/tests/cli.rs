use std::fs;
use std::process::Command;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_killscreen-dkong-sim"))
}

fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "killscreen_dkong_cli_{}_{}_{}",
        std::process::id(),
        name,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

const SCENE: &str = r#"{
  "name": "cli_synthetic",
  "screen": "synthetic",
  "level": 1,
  "screen_position": 0,
  "initial_lives": 3,
  "bonus_start_hundreds": 50,
  "world_left": 16,
  "world_right": 232,
  "world_top": 0,
  "world_bottom": 224,
  "spawn": {"x": 40, "y": 100},
  "platforms": [{"x0": 16, "y0": 100, "x1": 232, "y1": 100}],
  "ladders": [],
  "items": [],
  "difficulty": 1
}"#;

#[test]
fn version_prints_json() {
    let out = bin().arg("version").output().unwrap();
    assert!(out.status.success());
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["version"], env!("CARGO_PKG_VERSION"));
}

#[test]
fn init_and_step_round_trip() {
    let scene_path = temp_path("scene.json");
    let state_path = temp_path("state.json");
    fs::write(&scene_path, SCENE).unwrap();

    let init = bin()
        .args(["init", "--scene", scene_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(init.status.success(), "{init:?}");
    let state: serde_json::Value = serde_json::from_slice(&init.stdout).unwrap();
    assert_eq!(state["frame"], 0);
    assert_eq!(state["mario"]["x"], 40 * 256);
    fs::write(&state_path, serde_json::to_string(&state).unwrap()).unwrap();

    let step = bin()
        .args([
            "step",
            "--scene",
            scene_path.to_str().unwrap(),
            "--state",
            state_path.to_str().unwrap(),
            "--action",
            "2",
            "--frames",
            "4",
        ])
        .output()
        .unwrap();
    assert!(step.status.success(), "{step:?}");
    let value: serde_json::Value = serde_json::from_slice(&step.stdout).unwrap();
    assert_eq!(value["state"]["frame"], 4);
    assert_eq!(value["state"]["mario"]["x"], 42 * 256);
    assert_eq!(value["result"]["done"], false);

    let _ = fs::remove_file(scene_path);
    let _ = fs::remove_file(state_path);
}

#[test]
fn bad_action_fails() {
    let scene_path = temp_path("bad_scene.json");
    let state_path = temp_path("bad_state.json");
    fs::write(&scene_path, SCENE).unwrap();
    let init = bin()
        .args(["init", "--scene", scene_path.to_str().unwrap()])
        .output()
        .unwrap();
    fs::write(&state_path, &init.stdout).unwrap();
    let step = bin()
        .args([
            "step",
            "--scene",
            scene_path.to_str().unwrap(),
            "--state",
            state_path.to_str().unwrap(),
            "--action",
            "8",
        ])
        .output()
        .unwrap();
    assert!(!step.status.success());
    let _ = fs::remove_file(scene_path);
    let _ = fs::remove_file(state_path);
}
