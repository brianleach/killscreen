import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from killscreen.env import MAZE_VIEWS, SIM_MAZE_VIEWS, KillscreenEnv, resolve_game
from killscreen.maze import Maze
from killscreen.planner import Planner, follow

GAME = resolve_game("pacman")
TEXT = GAME.text
WALL = 0xD0


def _maze(rows):
    vram = bytearray([WALL] * TEXT.vram_bytes)
    tiles = {".": TEXT.dot_tile, "o": TEXT.energizer_tile, " ": TEXT.empty_tile, "#": WALL}
    for r, line in enumerate(rows):
        for c, glyph in enumerate(line):
            vram[c * TEXT.grid_stride + r + TEXT.grid_row_offset] = tiles[glyph]
    return Maze(GAME, bytes(vram))


def test_maze_joins_floor_tiles_and_counts_the_way_to_dots():
    maze = _maze(["   ", " # ", " #."])
    assert maze.next[0, 0] == {"down": (0, 1), "left": (1, 0)}
    assert maze.dots == {(2, 2)}
    assert maze.distances(maze.dots)[0, 2] == 6


def test_the_tunnel_joins_the_edges():
    maze = _maze([" " * TEXT.grid_width])
    assert maze.next[0, 0]["right"] == (TEXT.grid_width - 1, 0)


def test_follow_holds_the_next_turn_and_steps_back_onto_the_path():
    maze = _maze(["   ", " # ", " # "])
    path = [(0, 1), (0, 0), (1, 0), (2, 0)]
    assert follow(maze, path, (0, 0), 0) == (1, "left")
    assert follow(maze, path, (0, 2), 0) == (0, "up")
    assert follow(maze, path, (2, 0), 1) == (3, None)
    assert follow(maze, path, (2, 2), 0) == (0, None)
    loop = [(0, 2), (0, 1), (0, 0), (1, 0), (2, 0), (2, 1), (2, 2)]
    assert follow(maze, loop, (2, 1), 0) == (0, None)


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_planning_leaves_the_game_where_it_was_and_eats_dots():
    env = KillscreenEnv("pacman", obs_mode="pixels+ram", include_vram=True)
    try:
        env.reset(seed=1)
        planner = Planner(env, seed=1, paths=8, retries=1)
        before = env.last_state
        action = planner.choose(0)
        values, _, _ = env._bridge_step("noop", 1)
        after = env.game.decode_state(values)
        assert after["dots_eaten"] - before["dots_eaten"] <= 1
        for name in ("pacman_x", "pacman_y", "blinky_x", "blinky_y"):
            assert abs(after[name] - before[name]) <= 4
        for _ in range(40):
            env.step(action)
            action = planner.choose(env._last_action)
        assert env.last_state["dots_eaten"] >= 10
        assert env.last_state["lives"] == 3
    finally:
        env.close()


def _standing_on(rows, col, row):
    maze = _maze(rows)
    vram = bytearray([WALL] * TEXT.vram_bytes)
    for c, r in maze.next:
        vram[c * TEXT.grid_stride + r + TEXT.grid_row_offset] = TEXT.empty_tile
    for c, r in maze.dots:
        vram[c * TEXT.grid_stride + r + TEXT.grid_row_offset] = TEXT.dot_tile
    state = {
        "pacman_x": (col - TEXT.tile_x_offset) << 3,
        "pacman_y": (row - TEXT.tile_y_offset) << 3,
    }
    return SimpleNamespace(game=GAME, last_state=state, last_vram=bytes(vram))


def test_off_the_maze_or_on_an_empty_board_it_keeps_its_last_move():
    for rows, col, row in ([" . ", " # "], 1, 1), (["   "], 1, 0):
        planner = Planner(_standing_on(rows, col, row), seed=0)
        planner.held = "left"
        assert planner.choose(0) == GAME.action_names().index("left")


class _Scripted:
    """An env whose bridge returns the given states, already decoded."""

    frame_skip, sticky_action_prob, _reads = 4, 0.0, None

    def __init__(self, states=()):
        self.game = SimpleNamespace(
            actions=GAME.actions,
            ghosts=GAME.ghosts,
            text=TEXT,
            action_input_string=GAME.action_input_string,
            decode_state=lambda state: state,
        )
        states = iter(states)
        self._bridge = SimpleNamespace(
            step=lambda *args, **kw: (next(states, None), None, None),
            save_state=lambda name: None,
            load_state=lambda name: None,
        )


@pytest.mark.parametrize(
    ("change", "value"),
    [
        ({"death_flag": 1}, -120),
        ({"lives": 2}, -120),
        ({"level": 1}, 40),
        ({"dots_remaining": 0}, 40),
    ],
)
def test_a_try_ends_when_pacman_dies_or_the_level_is_cleared(change, value):
    before = {"death_flag": 0, "lives": 3, "level": 0, "dots_remaining": 9, "dots_eaten": 0}
    planner = Planner(_Scripted([None, before | change]), seed=0)
    planner.maze = _maze(["..."])
    assert planner._play([(0, 0), (1, 0), (2, 0)], "noop", before) == value


def test_the_plan_being_followed_is_always_tried_again():
    planner = Planner(_Scripted(), seed=0, paths=8, retries=1)
    planner.maze = _maze(["." * TEXT.grid_width])
    planner.path = [(0, 0), (1, 0), (2, 0)]
    played = []

    def play(path, last, state):
        played.append(path)
        if path is not played[0]:
            return 0
        return -100 if len(played) == 1 else 1000

    planner._play = play
    assert planner._plan({}, (0, 0), "left") is played[0]
    assert played[0][:3] == planner.path


def test_every_open_move_gets_a_score_and_the_best_one_is_taken():
    planner = Planner(_Scripted(), seed=0, retries=1)
    planner.maze = _maze(["# .", "   ", "# ."])
    worth = {(1, 0): 1, (1, 2): 2, (0, 1): 3, (2, 1): 4}
    planner._play = lambda path, last, state: worth[path[1]]
    path = planner._plan({}, (1, 1), "left")
    assert planner.scores == {"up": 1, "down": 2, "right": 3, "left": 4}
    assert path[1] == (2, 1)


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_every_load_runs_its_frame_holding_the_live_action():
    env = KillscreenEnv("pacman", obs_mode="pixels+ram", include_vram=True, sticky_action_prob=0.0)
    try:
        env.reset(seed=2)
        planner = Planner(env, seed=2, paths=4, retries=1)
        env.step(planner.choose(0))
        held = env.game.action_input_string(env.game.actions[env._last_action].name)
        assert held != "noop"
        calls = []
        bridge, step, load = env._bridge, env._bridge.step, env._bridge.load_state
        bridge.step = lambda action, frames, **kw: (
            calls.append((action, frames)) or step(action, frames, **kw)
        )
        bridge.load_state = lambda name: calls.append("load") or load(name)
        planner.forget()
        planner.choose(env._last_action)
        loads = [i for i, call in enumerate(calls) if call == "load"]
        assert len(loads) > 4
        assert all(calls[i - 1] == (held, 1) for i in loads)
    finally:
        env.close()


def test_the_live_game_refuses_the_view_only_the_simulator_can_fill():
    (view,) = set(SIM_MAZE_VIEWS) - set(MAZE_VIEWS)
    with pytest.raises(ValueError, match="obs_mode must be one of"):
        KillscreenEnv("pacman", obs_mode=view)


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
@pytest.mark.parametrize(
    ("view", "values"),
    [(view, count(GAME)) for view, (_, count, _) in MAZE_VIEWS.items()],
)
def test_plan_games_writes_rows_pretrain_can_read(tmp_path, view, values):
    import importlib.util

    import numpy as np

    path = Path(__file__).resolve().parents[1] / "scripts" / "plan_games.py"
    spec = importlib.util.spec_from_file_location("plan_games", path)
    plan_games = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plan_games)
    settings = {"policy": None, "policy_share": 0.0, "hide_luck": False}
    settings |= {
        "barrel_level": None,
        "elevator_level": None,
        "conveyor_level": None,
        "maze_view": view,
        "keep_lives": False,
        "stop_after_level": 4,
    }
    plan_games.play(3, game="pacman", out=tmp_path, max_steps=12, **settings)
    rows = {p.stem: np.load(p) for p in (tmp_path / "3").glob("*.npy")}
    assert rows[view].shape == (12, values)
    assert len(rows["actions"]) == 12
    assert len(rows["states"]) == 13
    assert rows["actions"].any()
    planned = np.isfinite(rows["scores"]).any(axis=1)
    assert planned[0] and not planned.all()
    assert rows["scores"].shape == (12, 5)


@pytest.mark.parametrize("view", ["maze", "dkong"])
def test_plan_games_refuses_a_policy_that_does_not_play_from_the_planned_view(tmp_path, view):
    import importlib.util

    pytest.importorskip("torch")
    from killscreen.ppo import ActorCritic, PPOConfig, _space_from_meta, save_checkpoint

    path = Path(__file__).resolve().parents[1] / "scripts" / "plan_games.py"
    spec = importlib.util.spec_from_file_location("plan_games", path)
    plan_games = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plan_games)
    meta = {"obs_mode": "pixels", "obs_shape": [4, 84, 84], "n_actions": 5, "downscale": "area"}
    model = ActorCritic(_space_from_meta(meta), 5)
    save_checkpoint(str(tmp_path / "pixels.pt"), model, PPOConfig(), meta=meta)
    with pytest.raises(ValueError, match=f"not the {view} view"):
        plan_games.load_policy(tmp_path / "pixels.pt", (view,))
