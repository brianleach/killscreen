use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

use serde_json::Value;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_killscreen-sim"))
}

fn board() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/synthetic_board.json")
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "killscreen-sim-cli-test-{}-{name}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn write(&self, name: &str, contents: &str) -> PathBuf {
        let path = self.path.join(name);
        fs::write(&path, contents).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run(args: &[&str]) -> Output {
    bin().args(args).output().unwrap()
}

fn run_ok(args: &[&str]) -> String {
    let output = run(args);
    assert!(
        output.status.success(),
        "command failed: {:?}\nstderr: {}",
        args,
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn run_json(args: &[&str]) -> Value {
    serde_json::from_str(&run_ok(args)).unwrap()
}

#[test]
fn help_lists_commands() {
    let stdout = run_ok(&["--help"]);
    for command in ["version", "init", "step", "plan"] {
        assert!(stdout.contains(command), "help missing {command}: {stdout}");
    }
}

#[test]
fn version_prints_json() {
    let value = run_json(&["version"]);
    assert_eq!(value["version"], env!("CARGO_PKG_VERSION"));
}

#[test]
fn init_prints_initial_state() {
    let board = board().to_string_lossy().into_owned();
    let state = run_json(&["init", "--board", &board, "--level", "3"]);

    assert_eq!(state["frame"], 0);
    assert_eq!(state["level"], 2);
    assert_eq!(state["score"], 0);
    assert_eq!(state["lives"], 3);
    assert_eq!(state["dots_eaten"], 0);
    assert_eq!(state["dots_remaining"], 2);
    assert_eq!(state["done"], false);
    assert_eq!(state["pacman"]["x"], 12);
    assert_eq!(state["pacman"]["y"], 12);
    assert_eq!(state["ghosts"].as_array().unwrap().len(), 4);
    assert_eq!(state["ghosts"][0]["x"], 28);
    assert_eq!(state["ghosts"][0]["y"], 12);
}

#[test]
fn init_defaults_to_level_one() {
    let board = board().to_string_lossy().into_owned();
    let state = run_json(&["init", "--board", &board]);
    assert_eq!(state["level"], 0);
}

#[test]
fn step_prints_result_and_state() {
    let dir = TempDir::new("step");
    let board = board().to_string_lossy().into_owned();
    let initial = run_ok(&["init", "--board", &board, "--level", "2"]);
    let state_path = dir.write("state.json", &initial);
    let state_path = state_path.to_string_lossy().into_owned();

    let output = run_json(&[
        "step",
        "--board",
        &board,
        "--state",
        &state_path,
        "--action",
        "4",
        "--frames",
        "3",
    ]);

    assert_eq!(output["result"]["done"], false);
    assert_eq!(output["result"]["events"], serde_json::json!(["DotEaten"]));
    assert_eq!(output["state"]["frame"], 3);
    assert_eq!(output["state"]["level"], 1);
    assert_eq!(output["state"]["dots_remaining"], 1);
    assert_eq!(output["state"]["score"], 10);
}

#[test]
fn step_rejects_invalid_action() {
    let dir = TempDir::new("bad-action");
    let board = board().to_string_lossy().into_owned();
    let initial = run_ok(&["init", "--board", &board]);
    let state_path = dir.write("state.json", &initial);
    let state_path = state_path.to_string_lossy().into_owned();

    let output = run(&[
        "step",
        "--board",
        &board,
        "--state",
        &state_path,
        "--action",
        "9",
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("action must be 0..=4"));
}

#[test]
fn plan_prints_action_array() {
    let dir = TempDir::new("plan");
    let board = board().to_string_lossy().into_owned();
    let initial = run_ok(&["init", "--board", &board]);
    let state_path = dir.write("state.json", &initial);
    let state_path = state_path.to_string_lossy().into_owned();

    let actions = run_json(&[
        "plan",
        "--board",
        &board,
        "--state",
        &state_path,
        "--horizon-frames",
        "16",
        "--beam-width",
        "4",
        "--action-frames",
        "2",
    ]);
    assert!(actions.is_array());
}
