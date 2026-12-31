use clap::{Parser, Subcommand};
use killscreen_qbert_core::{Action, Scene, Sim};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    Step {
        scene: String,
        #[arg(long, default_value_t = 0)]
        action: u8,
        #[arg(long, default_value_t = 1)]
        frames: u8,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Cmd::Step { scene, action, frames } => {
            let text = std::fs::read_to_string(scene)?;
            let scene = Scene::from_json(&text)?;
            let mut sim = Sim::new(scene)?;
            let a = Action::from_u8(action).ok_or("action must be 0..=4")?;
            println!("{}", serde_json::to_string(&sim.step(a, frames))?);
        }
    }
    Ok(())
}
