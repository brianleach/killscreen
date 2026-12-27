use crate::board::{Board, Tile};
use crate::level::LevelParams;
use crate::state::{Action, Direction, GhostState, GhostStatus, PacmanState, State, StepResult};

/// The engine. A state is plain data, so cloning a `Sim` is a save state.
#[derive(Clone, Debug)]
pub struct Sim {
    pub board: Board,
    pub params: LevelParams,
    pub state: State,
}

impl Sim {
    /// `display_level` is 1..=256. The state keeps the raw 0-based game level.
    pub fn new(board: Board, display_level: u8) -> Result<Self, String> {
        if board.tiles.len() != board.width as usize * board.height as usize {
            return Err("board tiles length does not match width * height".into());
        }
        let dots = board
            .tiles
            .iter()
            .filter(|tile| matches!(tile, Tile::Dot | Tile::Energizer))
            .count() as u16;
        let ghosts = std::array::from_fn(|index| GhostState {
            x: board.ghost_starts[index][0],
            y: board.ghost_starts[index][1],
            dir: Direction::Left,
            status: GhostStatus::Alive,
            frightened: false,
        });
        let state = State {
            level: display_level.saturating_sub(1),
            lives: 3,
            dots_remaining: dots,
            dots_eaten: 0,
            pacman: PacmanState {
                x: board.pacman_start[0],
                y: board.pacman_start[1],
                dir: Some(Direction::Left),
                desired: None,
            },
            ghosts,
            ..State::default()
        };
        Ok(Self {
            params: LevelParams::for_pacman(display_level),
            board,
            state,
        })
    }

    pub fn from_state(board: Board, state: State) -> Result<Self, String> {
        let display_level = state.level.saturating_add(1);
        Ok(Self {
            params: LevelParams::for_pacman(display_level),
            board,
            state,
        })
    }

    pub fn board(&self) -> &Board {
        &self.board
    }

    pub fn state(&self) -> &State {
        &self.state
    }

    pub fn state_mut(&mut self) -> &mut State {
        &mut self.state
    }

    /// Advance one frame. The core agent replaces this stub with the game rules.
    pub fn step_frame(&mut self, _action: Action) -> StepResult {
        self.state.frame += 1;
        StepResult::empty(self.state.done)
    }

    /// Hold one action for `frames` frames, matching the env's frame_skip step.
    pub fn step(&mut self, action: Action, frames: u8) -> StepResult {
        let mut events = Vec::new();
        let mut done = self.state.done;
        for _ in 0..frames {
            let result = self.step_frame(action);
            events.extend(result.events);
            done = result.done;
            if done {
                break;
            }
        }
        StepResult { events, done }
    }

    pub fn to_state_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.state).map_err(|e| e.to_string())
    }

    pub fn from_json(board_json: &str, state_json: &str) -> Result<Self, String> {
        let board = Board::from_json(board_json)?;
        let state: State = serde_json::from_str(state_json).map_err(|e| e.to_string())?;
        Self::from_state(board, state)
    }
}
