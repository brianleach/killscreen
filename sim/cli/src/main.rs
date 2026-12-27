use std::fs;

use clap::{Parser, Subcommand};
use killscreen_sim_core::{Action, Sim};
use killscreen_sim_search::{plan, SearchConfig};

#[derive(Parser)]
#[command(name = "killscreen-sim", version, about = "Clean-room Pac-Man rules engine")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Version,
    Step {
        #[arg(long)]
        board: String,
        #[arg(long)]
        state: String,
        #[arg(long)]
        action: u8,
        #[arg(long, default_value_t = 1)]
        frames: u8,
    },
    Plan {
        #[arg(long)]
        board: String,
        #[arg(long)]
        state: String,
        #[arg(long, default_value_t = 120)]
        horizon_frames: u32,
        #[arg(long, default_value_t = 32)]
        beam_width: usize,
        #[arg(long, default_value_t = 4)]
        action_frames: u8,
    },
}

fn read(path: &str) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

fn main() {
    let cli = Cli::parse();
    let result = match cli.command {
        Commands::Version => Ok(serde_json::json!({"version": env!("CARGO_PKG_VERSION")}).to_string()),
        Commands::Step {
            board,
            state,
            action,
            frames,
        } => (|| {
            let action = Action::from_u8(action).ok_or("action must be 0..=4")?;
            let mut sim = Sim::from_json(&read(&board)?, &read(&state)?)?;
            let result = sim.step(action, frames);
            let state_json = sim.to_state_json()?;
            Ok::<String, String>(
                serde_json::json!({"result": result, "state": serde_json::from_str::<serde_json::Value>(&state_json).map_err(|e| e.to_string())?}).to_string(),
            )
        })(),
        Commands::Plan {
            board,
            state,
            horizon_frames,
            beam_width,
            action_frames,
        } => (|| {
            let sim = Sim::from_json(&read(&board)?, &read(&state)?)?;
            let config = SearchConfig {
                horizon_frames,
                beam_width,
                action_frames,
                ..SearchConfig::default()
            };
            let actions: Vec<u8> = plan(sim.board(), sim.state(), &config)
                .into_iter()
                .map(Action::as_u8)
                .collect();
            serde_json::to_string(&actions).map_err(|e| e.to_string())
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
