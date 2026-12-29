use std::fs;

use clap::{Parser, Subcommand};
use killscreen_dkong_core::{Action, Scene, Sim};

#[derive(Parser)]
#[command(
    name = "killscreen-dkong-sim",
    version,
    about = "Clean-room Donkey Kong rules engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Print the CLI version as JSON.
    Version,
    /// Build the initial state for a runtime scene JSON.
    Init {
        #[arg(long)]
        scene: String,
    },
    /// Advance a state by one action held for a number of frames.
    Step {
        #[arg(long)]
        scene: String,
        #[arg(long)]
        state: String,
        #[arg(long)]
        action: u8,
        #[arg(long, default_value_t = 1)]
        frames: u8,
    },
}

fn read(path: &str) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

fn parse_state(sim: &Sim) -> Result<serde_json::Value, String> {
    let state_json = sim.to_state_json()?;
    serde_json::from_str(&state_json).map_err(|e| e.to_string())
}

fn to_pretty(value: &serde_json::Value) -> Result<String, String> {
    serde_json::to_string_pretty(value).map_err(|e| e.to_string())
}

fn main() {
    let cli = Cli::parse();
    let result = match cli.command {
        Commands::Version => to_pretty(&serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
        })),
        Commands::Init { scene } => (|| {
            let scene = Scene::from_json(&read(&scene)?)?;
            let sim = Sim::new(scene)?;
            to_pretty(&parse_state(&sim)?)
        })(),
        Commands::Step {
            scene,
            state,
            action,
            frames,
        } => (|| {
            let action = Action::from_u8(action).ok_or("action must be 0..=7")?;
            let mut sim = Sim::from_json(&read(&scene)?, &read(&state)?)?;
            let result = sim.step(action, frames);
            let state = parse_state(&sim)?;
            to_pretty(&serde_json::json!({
                "result": result,
                "state": state,
            }))
        })(),
    };
    match result {
        Ok(text) => println!("{text}"),
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
    }
}
