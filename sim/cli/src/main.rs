use std::fs;

use clap::{Parser, Subcommand};
use killscreen_sim_core::{Action, Board, Sim};
use killscreen_sim_search::{plan, SearchConfig};

#[derive(Parser)]
#[command(
    name = "killscreen-sim",
    version,
    about = "Clean-room Pac-Man rules engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Print the CLI version as JSON.
    Version,
    /// Build the initial state for a board and display level.
    Init {
        #[arg(long)]
        board: String,
        #[arg(long, default_value_t = 1)]
        level: u8,
    },
    /// Advance a state by one action held for a number of frames.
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
    /// Plan an action sequence from a state.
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
        Commands::Init { board, level } => (|| {
            let board = Board::from_json(&read(&board)?)?;
            let sim = Sim::new(board, level)?;
            to_pretty(&parse_state(&sim)?)
        })(),
        Commands::Step {
            board,
            state,
            action,
            frames,
        } => (|| {
            let action = Action::from_u8(action).ok_or("action must be 0..=4")?;
            let mut sim = Sim::from_json(&read(&board)?, &read(&state)?)?;
            let result = sim.step(action, frames);
            let state = parse_state(&sim)?;
            to_pretty(&serde_json::json!({
                "result": result,
                "state": state,
            }))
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
            to_pretty(&serde_json::json!(actions))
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
