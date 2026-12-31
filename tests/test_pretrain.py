import importlib.util
from pathlib import Path

import numpy as np
import pytest
from frogger_board import GAME as FROGGER
from frogger_board import board

torch = pytest.importorskip("torch")

from killscreen.dkong_conveyor_view import (  # noqa: E402
    ConveyorView,
    conveyor_feature_count,
)
from killscreen.dkong_elevator_view import (  # noqa: E402
    ElevatorView,
    elevator_feature_count,
)
from killscreen.dkong_rivet_route import MOVES  # noqa: E402
from killscreen.dkong_rivet_view import RivetView, rivet_feature_count  # noqa: E402
from killscreen.env import resolve_game  # noqa: E402
from killscreen.features import (  # noqa: E402
    BARREL_VIEWS,
    QBERT_HOPS,
    QBERT_LIVES_ON,
    DkongView,
    QbertView,
    barrel_feature_count,
    dkong_feature_count,
    qbert_feature_count,
)
from killscreen.frogger_view import FroggerView, frogger_feature_count  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "pretrain", Path(__file__).resolve().parents[1] / "scripts" / "pretrain.py"
)
pretrain = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pretrain)


def _save_states(folder, game, changes):
    """One state per entry: the last state with that entry's fields changed."""
    keys = game.state_keys()
    state = dict.fromkeys(keys, 0) | {"level_substate": 3, "lives": 3}
    states = []
    for change in changes:
        state = state | change
        states.append([state[k] for k in keys])
    np.save(folder / "keys.npy", np.array(keys))
    np.save(folder / "states.npy", np.array(states, dtype=np.int64))


def test_returns_follow_the_game_reward_and_dying_rows_are_not_live(tmp_path):
    game = resolve_game("pacman")
    _save_states(
        tmp_path,
        game,
        [
            {},
            {"score": 10},
            {"death_flag": 1},
            {"death_flag": 0, "lives": 2, "level_substate": 2},
            {"level_substate": 3},
            {"level": 1, "score": 60},
            {},
        ],
    )
    rows = pretrain.load_game_rows(
        tmp_path,
        game,
        gamma=0.5,
        rivet_screen=False,
        elevator_screen=False,
        conveyor_screen=False,
        jr_screen=None,
        barrel_view="dkong",
        frogger_view="frogger",
    )
    reward = game.reward
    rewards = [
        10 * reward.score_scale,
        0,
        reward.death_penalty,
        0,
        50 * reward.score_scale + reward.level_clear_bonus,
        0,
    ]
    expected = [sum(r * 0.5**k for k, r in enumerate(rewards[i:])) for i in range(6)]
    assert np.allclose(rows["returns"], expected)
    assert rows["live"].tolist() == [True, True, False, False, True, True]
    assert rows["level"].tolist() == [0, 0, 0, 0, 0, 1]


def test_buffer_level_view_is_derived_from_saved_buffer_rows(tmp_path):
    game = resolve_game("pacman")
    folder = tmp_path / "g"
    folder.mkdir()
    _save_states(
        folder,
        game,
        [
            {"level": 0, "dots_remaining": 244},
            {"level": 20, "dots_remaining": 121},
            {"level": 4, "dots_remaining": 10, "level_substate": 0},
        ],
    )
    base = np.arange(2 * 300, dtype=np.float32).reshape(2, 300)
    np.save(folder / "maze_turns_actions_history_buffer.npy", base)
    np.save(folder / "actions.npy", np.array([0, 1]))
    np.save(folder / "scores.npy", np.full((2, 5), np.nan, dtype=np.float32))
    rows = pretrain.load_game_rows(
        folder,
        game,
        gamma=0.5,
        rivet_screen=False,
        elevator_screen=False,
        conveyor_screen=False,
        jr_screen=None,
        barrel_view="dkong",
        frogger_view="frogger",
    )
    view = rows["maze_turns_actions_history_buffer_level"]
    assert view.shape == (2, 322)
    assert np.array_equal(view[:, :300], base)
    assert view[0, 300] == 1.0 and view[0, 321] == 1.0
    assert view[1, 320] == 1.0 and view[1, 321] == pytest.approx(121 / 244)
    ablated = pretrain.load_game_rows(
        folder,
        game,
        gamma=0.5,
        rivet_screen=False,
        elevator_screen=False,
        conveyor_screen=False,
        jr_screen=None,
        barrel_view="dkong",
        frogger_view="frogger",
        buffer_ablation="zero",
    )
    assert ablated["maze_turns_actions_history_buffer_zero"].shape == (2, 300)
    assert np.all(ablated["maze_turns_actions_history_buffer_zero"][:, 150:155] == 0.0)


def test_explicit_live_and_level_masks_override_state_columns(tmp_path):
    game = resolve_game("pacman")
    folder = tmp_path / "g"
    folder.mkdir()
    _save_states(folder, game, [{}, {"score": 10}])
    np.save(folder / "live.npy", np.array([False]))
    np.save(folder / "levels.npy", np.array([7]))
    rows = pretrain.load_game_rows(
        folder,
        game,
        gamma=0.5,
        rivet_screen=False,
        elevator_screen=False,
        conveyor_screen=False,
        jr_screen=None,
        barrel_view="dkong",
        frogger_view="frogger",
    )
    assert rows["live"].tolist() == [False]
    assert rows["level"].tolist() == [7]


def test_stack_repeats_a_game_first_frame_and_never_reaches_the_game_before():
    first = torch.tensor([0, 0, 0, 0, 0, 5, 5, 5, 5, 5])
    stack = pretrain.stack_index(torch.tensor([0, 2, 4, 5, 6, 9]), first)
    assert stack.tolist() == [
        [0, 0, 0, 0],
        [0, 0, 1, 2],
        [1, 2, 3, 4],
        [5, 5, 5, 5],
        [5, 5, 5, 6],
        [6, 7, 8, 9],
    ]


def test_examples_made_with_different_downscale_settings_are_refused():
    area, nearest = {"downscale": np.array("area")}, {"downscale": np.array("nearest")}
    assert pretrain.examples_downscale([area, area]) == "area"
    with pytest.raises(SystemExit, match="different downscale"):
        pretrain.examples_downscale([area, nearest])


def _examples(folder, game, downscale):
    for name in ("a", "b"):
        (folder / name).mkdir(parents=True)
        _save_states(folder / name, game, [{}, {"score": 10}, {"score": 20}])
        np.save(folder / name / "frames.npy", np.zeros((2, 84, 84), dtype=np.uint8))
        np.save(folder / name / "ram.npy", np.zeros((2, 3), dtype=np.float32))
        np.save(folder / name / "actions.npy", np.array([1, 2]))
        np.save(folder / name / "downscale.npy", np.array(downscale))


def _maze_examples(folder, game):
    """The layout plan_games.py writes: the maze view and move scores, no frames."""
    for name in ("a", "b"):
        (folder / name).mkdir(parents=True)
        _save_states(folder / name, game, [{}, {"score": 10}, {"score": 20}])
        np.save(folder / name / "maze.npy", np.array([[0.5] * 6, [-0.5] * 6], dtype=np.float32))
        np.save(folder / name / "actions.npy", np.array([3, 2]))
        scores = np.full((2, 5), np.nan, dtype=np.float32)
        scores[0, [1, 3]] = 1.0, 3.0
        np.save(folder / name / "scores.npy", scores)


PIXELS = {"obs_mode": "pixels+ram", "obs_shape": [4, 84, 84], "ram_dim": 3}
MAZE = {"obs_mode": "maze", "obs_shape": [6], "ram_dim": 0}


def _checkpoint(path, downscale, kind=PIXELS, n_actions=5):
    from killscreen.ppo import ActorCritic, PPOConfig, _space_from_meta, save_checkpoint

    meta = {"frame_skip": 4} | kind | {"n_actions": n_actions, "downscale": downscale}
    model = ActorCritic(_space_from_meta(meta), n_actions)
    save_checkpoint(str(path), model, PPOConfig(), meta=meta)
    return model


def _pretrain(monkeypatch, tmp_path, start, updates=0, extra=()):
    argv = ["pretrain.py", "--examples", str(tmp_path / "games"), "--holdout", "b", *extra]
    argv += ["--out", str(tmp_path / "out.pt"), "--updates", str(updates), "--batch", "4"]
    if start:
        argv += ["--resume", str(start)]
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(pretrain, "auto_device", lambda: "cpu")
    pretrain.main()


def test_resume_starts_from_the_checkpoint_weights(tmp_path, monkeypatch):
    from killscreen.ppo import load_checkpoint

    _examples(tmp_path / "games", resolve_game("pacman"), "area")
    start = _checkpoint(tmp_path / "start.pt", "area")
    _pretrain(monkeypatch, tmp_path, tmp_path / "start.pt")
    saved, _ = load_checkpoint(str(tmp_path / "out.pt"))
    for name, weights in start.state_dict().items():
        assert torch.equal(saved.state_dict()[name], weights)


def test_resume_refuses_a_checkpoint_trained_on_another_downscale(tmp_path, monkeypatch):
    _examples(tmp_path / "games", resolve_game("pacman"), "area")
    _checkpoint(tmp_path / "start.pt", "nearest")
    with pytest.raises(SystemExit, match="downscale=nearest, examples area"):
        _pretrain(monkeypatch, tmp_path, tmp_path / "start.pt")


def test_targets_follow_the_scores_and_fall_back_to_the_action():
    nan = float("nan")
    scores = torch.tensor([[nan, 2.0, nan, 2.0, 0.0], [nan] * 5])
    targets = pretrain.action_targets(torch.tensor([1, 2]), scores, temperature=1.0)
    assert targets[0, 1] == targets[0, 3] > targets[0, 4] > 0
    assert targets[0, 0] == targets[0, 2] == 0
    assert targets[1].tolist() == [0, 0, 1, 0, 0]


def test_recorded_frames_still_train_a_pixel_policy(tmp_path, monkeypatch, capsys):
    from killscreen.ppo import load_checkpoint

    _examples(tmp_path / "games", resolve_game("pacman"), "area")
    _pretrain(monkeypatch, tmp_path, None, updates=10)
    out = capsys.readouterr().out
    assert "2 games, 2 training steps, 2 test steps" in out and '"update": 10' in out
    _, meta = load_checkpoint(str(tmp_path / "out.pt"))
    assert (meta["obs_mode"], meta["obs_shape"], meta["ram_dim"]) == ("pixels+ram", [4, 84, 84], 3)
    assert meta["downscale"] == "area"


@pytest.mark.parametrize("view", ["maze", "maze_ahead", "maze_turns"])
def test_maze_examples_train_a_maze_policy(tmp_path, monkeypatch, capsys, view):
    from killscreen.ppo import greedy_action, load_checkpoint

    _maze_examples(tmp_path / "games", resolve_game("pacman"))
    for name in ("a", "b"):
        (tmp_path / "games" / name / "maze.npy").rename(tmp_path / "games" / name / f"{view}.npy")
    _pretrain(monkeypatch, tmp_path, None, updates=300)
    assert "2 games, 2 training steps, 2 test steps" in capsys.readouterr().out
    model, meta = load_checkpoint(str(tmp_path / "out.pt"))
    assert (meta["obs_mode"], meta["obs_shape"], meta["ram_dim"]) == (view, [6], 0)
    assert greedy_action(model, np.full(6, 0.5, dtype=np.float32)) == 3
    assert greedy_action(model, np.full(6, -0.5, dtype=np.float32)) == 2


def test_maze_turns_actions_examples_are_recognized_and_widen_a_prefix_resume(
    tmp_path, monkeypatch
):
    from killscreen.ppo import load_checkpoint

    _maze_examples(tmp_path / "games", resolve_game("pacman"))
    for name in ("a", "b"):
        path = tmp_path / "games" / name / "maze_turns_actions.npy"
        (tmp_path / "games" / name / "maze.npy").rename(path)
        np.save(path, np.full((2, 10), 0.5, dtype=np.float32))
    start = _checkpoint(
        tmp_path / "start.pt",
        "area",
        kind={"obs_mode": "maze_turns", "obs_shape": [6], "ram_dim": 0},
    )
    _pretrain(monkeypatch, tmp_path, tmp_path / "start.pt", updates=0)
    saved, meta = load_checkpoint(str(tmp_path / "out.pt"))
    assert (meta["obs_mode"], meta["obs_shape"], meta["ram_dim"]) == (
        "maze_turns_actions",
        [10],
        0,
    )
    assert saved.actor[0].fc[0].weight.shape == (start.actor[0].fc[0].weight.shape[0], 10)


DKONG = resolve_game("dkong")


def _dkong_game(folder, changes, actions):
    """A recorded barrel screen: the last state with each entry's fields changed."""
    folder.mkdir(parents=True)
    keys = DKONG.state_keys()
    state = dict.fromkeys(keys, 0)
    state |= {"step": 0x0C, "mario_alive": 1, "mario_x": 100, "mario_y": 240}
    state |= {"lives": 3, "level": 1, "screen": 1}
    states = []
    for change in changes:
        state = state | change
        states.append(state)
    np.save(folder / "keys.npy", np.array(keys))
    np.save(folder / "states.npy", np.array([[s[k] for k in keys] for s in states]))
    np.save(folder / "actions.npy", np.array(actions))
    # Recordings made before the view changed hold another one.
    np.save(folder / "dkong.npy", np.zeros((len(actions), 160), dtype=np.float32))
    return states


GAME = [
    {},
    {"mario_x": 112},
    {"mario_x": 124, "mario_jumping": 1},
    {"step": 0x0D, "mario_alive": 0, "mario_jumping": 0},
    {"step": 0x0C, "mario_alive": 1, "mario_x": 63, "lives": 2},
    {"mario_x": 75},
    {"screen": 4},
    {"mario_x": 99},
]


def test_dkong_rows_hold_the_view_and_the_barrel_screen_reward(tmp_path):
    states = _dkong_game(tmp_path / "a", GAME, [2] * 7)
    rows = pretrain.load_game_rows(
        tmp_path / "a",
        DKONG,
        gamma=0.5,
        rivet_screen=False,
        elevator_screen=False,
        conveyor_screen=False,
        jr_screen=None,
        barrel_view="dkong",
        frogger_view="frogger",
    )
    view = DkongView()
    assert np.array_equal(rows["dkong"], [view.observe(s) for s in states[:-1]])
    first_life = [0.2 + 0.5 * (0.2 + 0.25 * -5), 0.2 + 0.25 * -5, 0.5 * -5, -5]
    # Nothing earned after the clear counts, nor anything of the second life in the first.
    assert np.allclose(rows["returns"][:6], [*first_life, 0.2 + 0.5 * 10, 10])
    assert rows["live"].tolist() == [True, True, True, False, True, True, False]
    assert rows["weight"].tolist() == pytest.approx([1, 1, 0.1, 1, 1, 1, 1])


@pytest.mark.parametrize("mode", ["dkong_wide", "dkong_levels"])
def test_a_wider_barrel_view_is_worked_out_with_the_held_actions(tmp_path, mode):
    states = _dkong_game(tmp_path / "a", GAME, [2] * 7)
    np.save(tmp_path / "a" / "dkong.npy", np.zeros((7, 160), dtype=np.float32))
    options = {
        "gamma": 0.5,
        "rivet_screen": False,
        "elevator_screen": False,
        "conveyor_screen": False,
        "jr_screen": None,
    }
    with pytest.raises(SystemExit, match="without the held actions"):
        pretrain.load_game_rows(
            tmp_path / "a", DKONG, **options, barrel_view=mode, frogger_view="frogger"
        )
    held = [0, 0, 7, 0, 0, 2, 2]
    np.save(tmp_path / "a" / "held.npy", np.array(held))
    rows = pretrain.load_game_rows(
        tmp_path / "a", DKONG, **options, barrel_view=mode, frogger_view="frogger"
    )
    view = BARREL_VIEWS[mode](8)
    seen = [view.observe(s, a) for s, a in zip(states[:-1], held, strict=True)]
    assert np.array_equal(rows[mode], seen)
    assert "dkong" not in rows


def test_a_narrower_barrel_net_is_the_start_for_a_wider_view(tmp_path, monkeypatch):
    from killscreen.ppo import load_checkpoint

    for name in ("a", "b"):
        _dkong_game(tmp_path / "games" / name, GAME, [2] * 7)
        np.save(tmp_path / "games" / name / "held.npy", np.zeros(7, dtype=np.int64))
    few, many = (barrel_feature_count(mode, 8) for mode in ("dkong_wide", "dkong_levels"))
    kind = {"obs_mode": "dkong_wide", "obs_shape": [few], "ram_dim": 0}
    start = _checkpoint(tmp_path / "start.pt", "area", kind, n_actions=8)
    extra = ["--game", "dkong", "--barrel-view", "dkong_levels"]
    _pretrain(monkeypatch, tmp_path, tmp_path / "start.pt", extra=extra)
    saved, meta = load_checkpoint(str(tmp_path / "out.pt"))
    assert (meta["obs_mode"], meta["obs_shape"]) == ("dkong_levels", [many])
    seen = torch.randn(5, many)
    torch.testing.assert_close(saved.actor(seen), start.actor(seen[:, :few]))


def test_dkong_recordings_with_frames_keep_the_game_reward(tmp_path):
    _dkong_game(tmp_path / "a", [{"mode": 3}, {"score": 100}], [2])
    np.save(tmp_path / "a" / "frames.npy", np.zeros((1, 84, 84), dtype=np.uint8))
    rows = pretrain.load_game_rows(
        tmp_path / "a",
        DKONG,
        gamma=0.5,
        rivet_screen=False,
        elevator_screen=False,
        conveyor_screen=False,
        jr_screen=None,
        barrel_view="dkong",
        frogger_view="frogger",
    )
    assert rows["returns"].tolist() == [100 * DKONG.reward.score_scale]


def test_dkong_examples_from_several_folders_train_a_dkong_policy(tmp_path, monkeypatch, capsys):
    from killscreen.ppo import load_checkpoint

    _dkong_game(tmp_path / "games" / "b", GAME, [2] * 7)
    _dkong_game(tmp_path / "more" / "a", GAME, [2] * 7)
    extra = ["--game", "dkong", "--examples", str(tmp_path / "games"), str(tmp_path / "more")]
    _pretrain(monkeypatch, tmp_path, None, updates=10, extra=extra)
    assert "2 games, 5 training steps, 5 test steps" in capsys.readouterr().out
    _, meta = load_checkpoint(str(tmp_path / "out.pt"))
    assert (meta["obs_mode"], meta["obs_shape"]) == ("dkong", [dkong_feature_count()])
    assert (meta["n_actions"], meta["ram_dim"]) == (8, 0)


ONE_RIVET = {"screen": 4, "rivets_left": 1, "rivet_7_present": 1, "mario_y": 200}
RIVETS = [
    {},
    ONE_RIVET | {"mario_x": 100},
    {"mario_x": 110, "mario_jumping": 1},
    {"step": 0x0D, "mario_alive": 0, "mario_jumping": 0},
    {"step": 0x0C, "mario_alive": 1, "mario_x": 100, "lives": 2},
    {"mario_x": 110},
    {"rivets_left": 0, "rivet_7_present": 0},
    {"level": 2, "screen": 1},
]


def test_rivet_rows_hold_the_view_and_the_rivet_screen_reward(tmp_path):
    states = _dkong_game(tmp_path / "a", RIVETS, [2] * 7)
    held = [0, 0, 7, 0, 0, 2, 2]
    np.save(tmp_path / "a" / "held.npy", np.array(held))
    rows = pretrain.load_game_rows(
        tmp_path / "a",
        DKONG,
        gamma=0.5,
        rivet_screen=True,
        elevator_screen=False,
        conveyor_screen=False,
        jr_screen=None,
        barrel_view="dkong",
        frogger_view="frogger",
    )
    view = RivetView()
    seen = [view.observe(s, MOVES[a]) for s, a in zip(states[:-1], held, strict=True)]
    assert np.array_equal(rows["rivets"], seen)
    assert rows["live"].tolist() == [False, True, True, False, True, True, False]
    clear = 10 + 10 * 70 * 1.5 / 1500
    assert np.allclose(rows["returns"], [0, 0.1 + 0.5 * -5, -5, 0, 0.1 + 0.5 * clear, clear, 0])
    assert rows["weight"].tolist() == pytest.approx([1, 1, 0.1, 1, 1, 1, 1])


ELEVATORS = [
    {},
    {"screen": 3, "mario_x": 100, "mario_y": 128},
    {"mario_x": 110, "mario_jumping": 1},
    {"step": 0x0D, "mario_alive": 0, "mario_jumping": 0},
    {"step": 0x0C, "mario_alive": 1, "lives": 2},
    {"mario_x": 103},
    {"step": 0x16},
    {"screen": 4},
]


def test_elevator_rows_hold_the_view_and_pay_only_the_clear_and_lost_lives(tmp_path):
    states = _dkong_game(tmp_path / "a", ELEVATORS, [2] * 7)
    options = {
        "gamma": 0.5,
        "rivet_screen": False,
        "elevator_screen": True,
        "conveyor_screen": False,
        "jr_screen": None,
    }
    with pytest.raises(SystemExit, match="without the held actions the elevator view"):
        pretrain.load_game_rows(
            tmp_path / "a", DKONG, **options, barrel_view="dkong", frogger_view="frogger"
        )
    held = [0, 0, 7, 0, 0, 2, 2]
    np.save(tmp_path / "a" / "held.npy", np.array(held))
    rows = pretrain.load_game_rows(
        tmp_path / "a", DKONG, **options, barrel_view="dkong", frogger_view="frogger"
    )
    view = ElevatorView()
    seen = [view.observe(s, MOVES[a]) for s, a in zip(states[:-1], held, strict=True)]
    assert np.array_equal(rows["elevators"], seen)
    assert rows["live"].tolist() == [False, True, True, False, True, True, False]
    assert rows["returns"].tolist() == [0, -2.5, -5, 0, 5, 10, 0]
    # A step in the air counts in full, unlike on the other screens.
    assert rows["weight"].tolist() == [1] * 7


def test_conveyor_rows_hold_the_view_and_pay_only_the_clear_and_lost_lives(tmp_path):
    game = [change | ({"screen": 2} if "screen" in change else {}) for change in ELEVATORS[:7]]
    states = _dkong_game(tmp_path / "a", game, [2] * 6)
    held = [0, 0, 7, 0, 0, 2]
    np.save(tmp_path / "a" / "held.npy", np.array(held))
    options = {"gamma": 0.5, "rivet_screen": False, "elevator_screen": False}
    rows = pretrain.load_game_rows(
        tmp_path / "a",
        DKONG,
        **options,
        conveyor_screen=True,
        jr_screen=None,
        barrel_view="dkong",
        frogger_view="frogger",
    )
    view = ConveyorView()
    seen = [view.observe(s, MOVES[a]) for s, a in zip(states[:-1], held, strict=True)]
    assert np.array_equal(rows["conveyors"], seen)
    assert rows["actions"].tolist() == [2] * 6
    assert rows["live"].tolist() == [False, True, True, False, True, True]
    assert rows["returns"].tolist() == [0, -2.5, -5, 0, 5, 10]
    assert rows["weight"].tolist() == pytest.approx([1, 1, 0.1, 1, 1, 1])


def test_moves_that_do_nothing_on_a_ladder_are_one_label(tmp_path):
    climbing = {"screen": 2, "mario_x": 43, "mario_y": 140, "mario_on_ladder": 1}
    _dkong_game(tmp_path / "a", [climbing] * 9, range(8))
    np.save(tmp_path / "a" / "held.npy", np.zeros(8, dtype=np.int64))
    options = {"gamma": 0.5, "rivet_screen": False, "elevator_screen": False}
    rows = pretrain.load_game_rows(
        tmp_path / "a",
        DKONG,
        **options,
        conveyor_screen=True,
        jr_screen=None,
        barrel_view="dkong",
        frogger_view="frogger",
    )
    assert [MOVES[a] for a in rows["actions"]] == ["noop"] * 3 + ["up", "down"] + ["noop"] * 3


def test_games_recorded_without_the_held_actions_cannot_train_the_rivets(tmp_path):
    _dkong_game(tmp_path / "a", RIVETS, [2] * 7)
    with pytest.raises(SystemExit, match="without the held actions"):
        pretrain.load_game_rows(
            tmp_path / "a",
            DKONG,
            gamma=0.5,
            rivet_screen=True,
            elevator_screen=False,
            conveyor_screen=False,
            jr_screen=None,
            barrel_view="dkong",
            frogger_view="frogger",
        )


def test_the_same_games_train_a_policy_for_either_screen(tmp_path, monkeypatch, capsys):
    from killscreen.ppo import load_checkpoint

    for name in ("a", "b"):
        pies = {"step": 0x0C, "screen": 2, "mario_x": 60, "mario_y": 240}
        game = [*RIVETS[:7], *ELEVATORS[1:7], pies, {"mario_x": 63}, {}]
        _dkong_game(tmp_path / "games" / name, game, [2] * 15)
        np.save(tmp_path / "games" / name / "held.npy", np.zeros(15, dtype=np.int64))
    for extra, steps, view, values in (
        ([], 1, "dkong", dkong_feature_count()),
        (["--rivet-screen"], 4, "rivets", rivet_feature_count()),
        (["--elevator-screen"], 4, "elevators", elevator_feature_count()),
        (["--conveyor-screen"], 2, "conveyors", conveyor_feature_count()),
    ):
        _pretrain(monkeypatch, tmp_path, None, updates=10, extra=["--game", "dkong", *extra])
        out = capsys.readouterr().out
        assert f"2 games, {steps} training steps, {steps} test steps" in out
        assert "best actor so far" in out and "best critic so far" in out
        _, meta = load_checkpoint(str(tmp_path / "out.pt"))
        assert (meta["obs_mode"], meta["obs_shape"]) == (view, [values])


def _train_dkong(monkeypatch, tmp_path, updates=200):
    """Trains on game a from a saved start; returns the starting and the saved weights."""
    from killscreen.ppo import load_checkpoint

    kind = {"obs_mode": "dkong", "obs_shape": [dkong_feature_count()], "ram_dim": 0}
    start = _checkpoint(tmp_path / "start.pt", "area", kind, n_actions=8).state_dict()
    extra = ["--game", "dkong"]
    _pretrain(monkeypatch, tmp_path, tmp_path / "start.pt", updates=updates, extra=extra)
    saved, _ = load_checkpoint(str(tmp_path / "out.pt"))
    return start, saved


def test_the_actor_and_critic_kept_are_each_the_best_on_the_held_out_games(tmp_path, monkeypatch):
    # The games earn the same, but the held-out player always moved the other way, so
    # training helps the critic there and only hurts the actor.
    _dkong_game(tmp_path / "games" / "a", GAME, [2] * 7)
    _dkong_game(tmp_path / "games" / "b", GAME, [1] * 7)
    start, saved = _train_dkong(monkeypatch, tmp_path)
    for name, weights in saved.state_dict().items():
        assert torch.equal(weights, start[name]) == name.startswith("actor")


def test_the_dkong_actor_copies_the_action_and_counts_jumping_rows_less(tmp_path, monkeypatch):
    from killscreen.ppo import greedy_action

    # Two rows Mario spends in the air against one on the ground, all looking alike.
    still = [{"mario_jumping": 1, "bonus_left": 0}, {}, {"mario_jumping": 0}, {}]
    for name in ("a", "b"):
        _dkong_game(tmp_path / "games" / name, still, [1, 1, 2])
        # The planner thought more of another move than of the one it settled on.
        scores = np.full((3, 8), np.nan, dtype=np.float32)
        scores[:, [2, 3]] = 0.0, 50.0
        np.save(tmp_path / "games" / name / "scores.npy", scores)
    monkeypatch.setattr(DkongView, "observe", lambda self, state: np.ones(111, np.float32))
    _, saved = _train_dkong(monkeypatch, tmp_path)
    assert greedy_action(saved, np.ones(111, dtype=np.float32)) == 2


def test_maze_training_saves_the_last_weights_however_the_held_out_games_did(tmp_path, monkeypatch):
    from killscreen.ppo import load_checkpoint

    _maze_examples(tmp_path / "games", resolve_game("pacman"))
    # The held-out player moved as the other one never did, so training only hurts there.
    np.save(tmp_path / "games" / "b" / "actions.npy", np.array([0, 0]))
    np.save(tmp_path / "games" / "b" / "scores.npy", np.full((2, 5), np.nan, dtype=np.float32))
    _checkpoint(tmp_path / "start.pt", "area", MAZE)
    step, after_update = torch.optim.AdamW.step, []

    def spy(self):
        step(self)
        after_update[:] = [weights.detach().clone() for weights in self.param_groups[0]["params"]]

    monkeypatch.setattr(torch.optim.AdamW, "step", spy)
    _pretrain(monkeypatch, tmp_path, tmp_path / "start.pt", updates=200)
    saved, _ = load_checkpoint(str(tmp_path / "out.pt"))
    for kept, last in zip(saved.parameters(), after_update, strict=True):
        assert torch.equal(kept, last)


def test_scored_only_leaves_out_the_steps_the_planner_did_not_score(tmp_path, monkeypatch, capsys):
    _maze_examples(tmp_path / "games", resolve_game("pacman"))
    _pretrain(monkeypatch, tmp_path, None, extra=["--scored-only"])
    assert "2 games, 1 training steps, 2 test steps" in capsys.readouterr().out


def test_resume_works_for_maze_examples_and_refuses_a_pixel_checkpoint(tmp_path, monkeypatch):
    from killscreen.ppo import load_checkpoint

    _maze_examples(tmp_path / "games", resolve_game("pacman"))
    start = _checkpoint(tmp_path / "start.pt", "area", MAZE)
    _pretrain(monkeypatch, tmp_path, tmp_path / "start.pt")
    saved, _ = load_checkpoint(str(tmp_path / "out.pt"))
    for name, weights in start.state_dict().items():
        assert torch.equal(saved.state_dict()[name], weights)
    _checkpoint(tmp_path / "pixels.pt", "area")
    with pytest.raises(SystemExit, match="obs_mode=pixels"):
        _pretrain(monkeypatch, tmp_path, tmp_path / "pixels.pt")


def test_an_elevator_net_of_fewer_values_is_widened_and_then_plays_the_same(tmp_path, monkeypatch):
    from killscreen.ppo import load_checkpoint

    for name in ("a", "b"):
        _dkong_game(tmp_path / "games" / name, ELEVATORS, [2] * 7)
        np.save(tmp_path / "games" / name / "held.npy", np.zeros(7, dtype=np.int64))
    extra = ["--game", "dkong", "--elevator-screen"]
    kind = {"obs_mode": "elevators", "ram_dim": 0}
    start = _checkpoint(tmp_path / "start.pt", "area", kind | {"obs_shape": [208]}, n_actions=8)
    _pretrain(monkeypatch, tmp_path, tmp_path / "start.pt", updates=0, extra=extra)
    saved, meta = load_checkpoint(str(tmp_path / "out.pt"))
    assert meta["obs_shape"] == [elevator_feature_count()]
    seen = torch.rand(3, elevator_feature_count())
    assert torch.allclose(saved.actor(seen), start.actor(seen[:, :208]), atol=1e-6)
    _checkpoint(tmp_path / "odd.pt", "area", kind | {"obs_shape": [200]}, n_actions=8)
    with pytest.raises(SystemExit, match="obs_shape"):
        _pretrain(monkeypatch, tmp_path, tmp_path / "odd.pt", updates=0, extra=extra)


def test_maze_and_frame_games_cannot_be_mixed(tmp_path, monkeypatch):
    game = resolve_game("pacman")
    _maze_examples(tmp_path / "games", game)
    _examples(tmp_path / "frames", game, "area")
    (tmp_path / "frames" / "a").rename(tmp_path / "games" / "c")
    with pytest.raises(SystemExit, match="mix maze-view games and frame games"):
        _pretrain(monkeypatch, tmp_path, None)


def _frogger_game(folder):
    """A frog hops up twice and dies; the last step has no frog in play."""
    folder.mkdir(parents=True)
    states = [board((128, 13)), board((128, 12), score=10), board((128, 12), score=10, dying=1)]
    states.append(board((128, 14), score=10, lives=2))
    keys = FROGGER.state_keys()
    np.save(folder / "keys.npy", np.array(keys))
    np.save(folder / "states.npy", np.array([[s[k] for k in keys] for s in states]))
    np.save(folder / "actions.npy", np.array([1, 3, 0]))
    np.save(folder / "held.npy", np.array([0, 1, 0]))
    nan = float("nan")
    scores = [[0.9, 0.91, 0.9, 0.9, 0.9], [0.2, 0.2, 0.2, 0.9, 0.2], [nan] * 5]
    np.save(folder / "scores.npy", np.array(scores, dtype=np.float32))
    return states


def test_frogger_rows_hold_the_view_with_the_held_action_and_the_game_reward(tmp_path):
    states = _frogger_game(tmp_path / "a")
    options = {
        "gamma": 0.5,
        "rivet_screen": False,
        "elevator_screen": False,
        "conveyor_screen": False,
        "jr_screen": None,
    }
    rows = pretrain.load_game_rows(
        tmp_path / "a", FROGGER, **options, barrel_view="dkong", frogger_view="frogger"
    )
    view = FroggerView()
    seen = [view.observe(s, h) for s, h in zip(states[:-1], ("noop", "up", "noop"), strict=True)]
    assert np.array_equal(rows["frogger"], seen)
    assert rows["live"].tolist() == [True, True, False]
    lost = FROGGER.reward.death_penalty
    assert rows["returns"].tolist() == [10 + 0.25 * lost, 0.5 * lost, lost]


def test_frogger_examples_train_a_frogger_policy_with_its_steps(tmp_path, monkeypatch, capsys):
    from killscreen.ppo import load_checkpoint

    states = [_frogger_game(tmp_path / "games" / name) for name in ("a", "b")][0]
    _pretrain(monkeypatch, tmp_path, None, updates=200, extra=["--game", "frogger"])
    out = capsys.readouterr().out
    assert "2 games, 2 training steps, 2 test steps" in out
    assert "update 200: best actor so far" in out
    model, meta = load_checkpoint(str(tmp_path / "out.pt"))
    assert (meta["obs_mode"], meta["obs_shape"]) == ("frogger", [frogger_feature_count()])
    assert (meta["frame_skip"], meta["until_ready"]) == (5, True)
    # A hundredth of a chance counts, so the best move is all but the only one copied.
    for state, held, best in ((states[0], "noop", 1), (states[1], "up", 3)):
        seen = torch.tensor(FroggerView().observe(state, held))
        assert model.actor(seen[None]).softmax(1)[0, best] > 0.9


QBERT = resolve_game("qbert")


def _qbert_game(folder, rounds=(0, 0, 0)):
    """Q*bert between two cubes: down-left finishes one, then down-right, then he waits out a
    death with no score to copy."""
    folder.mkdir(parents=True)
    keys = QBERT.state_keys()
    blank = dict.fromkeys(keys, 0) | {"qbert_col": 1, "qbert_timer": 16, "color_target": 2}
    blank["spawn_timer"] = 500
    done = {f"cube_{i}_color": 2 for i in range(28)}
    left, right = ({f"cube_{i}_color": 0} for i in (2, 1))
    states = [blank | done | {"qbert_row": 1, "lives": 3} | todo for todo in (left, right, right)]
    states = [s | {"level": n} for s, n in zip(states, rounds, strict=True)]
    states.append(states[-1] | {"lives": 2})
    np.save(folder / "keys.npy", np.array(keys))
    np.save(folder / "states.npy", np.array([[s[k] for k in keys] for s in states]))
    np.save(folder / "actions.npy", np.array([3, 2, 0]))
    nan = float("nan")
    scores = [[-20, nan, -22, -12, nan], [-20, nan, -12, -22, nan], [nan] * 5]
    np.save(folder / "scores.npy", np.array(scores, dtype=np.float32))
    return states


def test_qbert_hops_that_look_deadly_are_not_copied_however_they_were_scored():
    seen = np.zeros((2, qbert_feature_count()), dtype=np.float32)
    seen[:, QBERT_HOPS[:3, 0]] = 1  # there is nothing to land on up-left
    seen[:, QBERT_LIVES_ON] = [1, 0.5, 1, 1, 0]
    nan = float("nan")
    scores = np.array([[0, 10, nan, 5, nan], [nan] * 5], dtype=np.float32)
    judged = pretrain.judged_by_sight(scores, seen)
    assert judged[0][:4].tolist() == [0, 10 - 150, -20, 5]
    assert np.isnan(judged[0][4]) and np.isnan(judged[1]).all()


def test_qbert_rows_skip_steps_without_scores_and_count_a_long_round_for_less(
    tmp_path, monkeypatch
):
    states = _qbert_game(tmp_path / "a", rounds=(0, 0, 1))
    monkeypatch.setattr(pretrain, "QBERT_ROUND", 1)
    rows = pretrain.load_game_rows(
        tmp_path / "a",
        QBERT,
        gamma=0.5,
        rivet_screen=False,
        elevator_screen=False,
        conveyor_screen=False,
        jr_screen=None,
        barrel_view="dkong",
        frogger_view="frogger",
    )
    assert np.array_equal(rows["qbert"], [QbertView().observe(s) for s in states[:-1]])
    assert rows["live"].tolist() == [True, True, False]
    assert rows["weight"].tolist() == [0.5, 0.5, 1.0]
    lost = QBERT.reward.death_penalty
    assert rows["returns"][-1] == lost


def test_qbert_examples_train_a_qbert_policy_with_its_steps(tmp_path, monkeypatch, capsys):
    from killscreen.ppo import greedy_action, load_checkpoint

    states = [_qbert_game(tmp_path / "games" / name) for name in ("a", "b")][0]
    _pretrain(monkeypatch, tmp_path, None, updates=200, extra=["--game", "qbert"])
    assert "2 games, 2 training steps, 2 test steps" in capsys.readouterr().out
    model, meta = load_checkpoint(str(tmp_path / "out.pt"))
    assert (meta["obs_mode"], meta["obs_shape"]) == ("qbert", [qbert_feature_count()])
    assert (meta["frame_skip"], meta["until_ready"]) == (4, True)
    assert [greedy_action(model, QbertView().observe(s)) for s in states[:2]] == [3, 2]


def test_resume_refuses_a_checkpoint_trained_on_other_steps(tmp_path, monkeypatch):
    _frogger_game(tmp_path / "games" / "a")
    _frogger_game(tmp_path / "games" / "b")
    kind = {"obs_mode": "frogger", "obs_shape": [frogger_feature_count()]}
    _checkpoint(tmp_path / "start.pt", "area", kind | {"frame_skip": 4, "until_ready": True})
    with pytest.raises(SystemExit, match="frame_skip=4, examples 5"):
        _pretrain(monkeypatch, tmp_path, tmp_path / "start.pt", extra=["--game", "frogger"])


def test_scored_only_needs_scored_steps(tmp_path, monkeypatch):
    _examples(tmp_path / "games", resolve_game("pacman"), "area")
    with pytest.raises(SystemExit, match="no steps to train on"):
        _pretrain(monkeypatch, tmp_path, None, extra=["--scored-only"])


def test_a_part_of_a_game_teaches_the_actor_its_marked_rows_and_the_critic_nothing(
    tmp_path, monkeypatch, capsys
):
    from killscreen.ppo import load_checkpoint

    _maze_examples(tmp_path / "games", resolve_game("pacman"))
    np.save(tmp_path / "games" / "a" / "learn.npy", np.array([False, True]))
    start = _checkpoint(tmp_path / "start.pt", "area", MAZE)
    _pretrain(monkeypatch, tmp_path, tmp_path / "start.pt", updates=20)
    assert "2 games, 1 training steps, 2 test steps" in capsys.readouterr().out
    saved, _ = load_checkpoint(str(tmp_path / "out.pt"))
    for before, after in zip(start.critic.parameters(), saved.critic.parameters(), strict=True):
        assert torch.equal(before, after)
    changed = zip(start.actor.parameters(), saved.actor.parameters(), strict=True)
    assert any(not torch.equal(before, after) for before, after in changed)


def test_a_held_out_part_of_a_game_is_tested_on_its_marked_rows_alone(
    tmp_path, monkeypatch, capsys
):
    _maze_examples(tmp_path / "games", resolve_game("pacman"))
    np.save(tmp_path / "games" / "b" / "learn.npy", np.array([False, True]))
    _pretrain(monkeypatch, tmp_path, None)
    assert "2 games, 2 training steps, 1 test steps" in capsys.readouterr().out


def _hard_synthetic_rows():
    def state(sub=3, death=0, dots=100, lives=3):
        return {
            "level_substate": sub,
            "death_flag": death,
            "dots_remaining": dots,
            "lives": lives,
        }

    states = [
        state(),
        state(),
        state(),
        state(),
        state(dots=50),
        state(),
        state(sub=4, death=16, lives=3),
        state(sub=4, death=16, lives=2),
    ]
    scores = np.full((7, 5), np.nan, dtype=np.float32)
    scores[0, 1], scores[0, 2] = 10.0, 1.0
    scores[1, 1], scores[1, 2] = 30.0, 0.0
    scores[2, 1], scores[2, 2] = 10.0, 8.0
    scores[3, 1], scores[3, 2] = -120.0, -125.0
    scores[4, 1], scores[4, 2] = 10.0, 0.0
    scores[5, 1], scores[5, 2] = 10.0, 0.0
    scores[6, 1], scores[6, 2] = 10.0, 0.0
    actions = np.ones(7, dtype=np.int64)
    policy_actions = np.array([1, 2, 1, 2, 1, 1, 1], dtype=np.int64)
    return scores, actions, policy_actions, states


def test_hard_row_weights_mark_and_boost_hard_doomed_endgame_and_near_death():
    scores, actions, policy_actions, states = _hard_synthetic_rows()
    part = pretrain.hard_row_weights(scores, actions, policy_actions, states, near_death_steps=1)
    assert part["hard"].tolist() == [False, True, True, False, False, False, False]
    assert part["doomed"].tolist() == [False, False, False, True, False, False, False]
    assert part["endgame"].tolist() == [False, False, False, False, True, False, False]
    assert part["near_death"].tolist() == [False, False, False, False, False, True, False]
    expected = [
        1.0,
        pretrain.HARD_BOOST,
        pretrain.HARD_BOOST,
        0.0,
        pretrain.ENDGAME_BOOST,
        pretrain.NEAR_DEATH_BOOST,
        0.0,
    ]
    assert np.allclose(part["weight"], expected)

    both = pretrain.hard_row_weights(scores, actions, policy_actions, states, near_death_steps=2)
    assert both["near_death"][4] and both["endgame"][4]
    assert both["weight"][4] == pytest.approx(pretrain.ENDGAME_BOOST * pretrain.NEAR_DEATH_BOOST)


def test_hard_row_weights_respect_thresholds_doomed_weight_and_explicit_live():
    scores, actions, policy_actions, states = _hard_synthetic_rows()
    down = pretrain.hard_row_weights(
        scores,
        actions,
        policy_actions,
        states,
        near_death_steps=1,
        doomed_weight=0.25,
    )
    assert down["doomed"][3] and down["weight"][3] == pytest.approx(0.25)

    relaxed = pretrain.hard_row_weights(
        scores,
        actions,
        policy_actions,
        states,
        near_death_steps=1,
        doomed_score=-130.0,
    )
    assert not relaxed["doomed"][3] and relaxed["weight"][3] == pytest.approx(1.0)

    live = np.ones(7, dtype=bool)
    live[0] = False
    masked = pretrain.hard_row_weights(
        scores, actions, policy_actions, states, live, near_death_steps=1
    )
    assert masked["weight"][0] == 0.0
    assert not masked["hard"][0]


def test_hard_row_weights_treat_unscored_policy_move_as_hard():
    scores = np.array([[np.nan, 10.0, np.nan, np.nan, np.nan]], dtype=np.float32)
    states = [
        {"level_substate": 3, "death_flag": 0, "dots_remaining": 100, "lives": 3},
        {"level_substate": 3, "death_flag": 0, "dots_remaining": 100, "lives": 3},
    ]
    part = pretrain.hard_row_weights(scores, np.array([1]), np.array([2]), states)
    assert part["hard"].tolist() == [True]
    assert part["weight"][0] == pytest.approx(pretrain.HARD_BOOST)


def test_hard_share_sampling_is_deterministic_and_draws_hard_rows():
    pool = torch.arange(100)
    hard_pool = torch.arange(1000, 1010)
    first = pretrain.sample_batch(
        [pool],
        [20],
        hard_pool=hard_pool,
        hard_share=0.5,
        generator=torch.Generator().manual_seed(7),
    )
    second = pretrain.sample_batch(
        [pool],
        [20],
        hard_pool=hard_pool,
        hard_share=0.5,
        generator=torch.Generator().manual_seed(7),
    )
    other = pretrain.sample_batch(
        [pool],
        [20],
        hard_pool=hard_pool,
        hard_share=0.5,
        generator=torch.Generator().manual_seed(8),
    )
    assert torch.equal(first, second)
    assert not torch.equal(first, other)
    assert len(first) == 20
    assert int((first >= 1000).sum()) == 10
    off = pretrain.sample_batch(
        [pool],
        [20],
        hard_pool=hard_pool,
        hard_share=0.0,
        generator=torch.Generator().manual_seed(7),
    )
    assert bool((off < 1000).all())


def _hard_maze_examples(folder, game):
    """Maze games with one hard, one doomed and one endgame/near-death row each."""
    for name in ("a", "b"):
        (folder / name).mkdir(parents=True)
        _save_states(
            folder / name,
            game,
            [
                {"dots_remaining": 100},
                {"dots_remaining": 100},
                {"dots_remaining": 100},
                {"dots_remaining": 50},
                {"lives": 2, "level_substate": 4, "death_flag": 16},
            ],
        )
        np.save(folder / name / "maze.npy", np.full((4, 6), 0.5, dtype=np.float32))
        np.save(folder / name / "actions.npy", np.ones(4, dtype=np.int64))
        scores = np.full((4, 5), np.nan, dtype=np.float32)
        scores[0] = [10.0, 0.0, 0.0, 0.0, 0.0]
        scores[1] = [10.0, 8.0, 0.0, 0.0, 0.0]
        scores[2] = [-120.0, -120.0, -120.0, -120.0, -120.0]
        scores[3] = [10.0, 0.0, 0.0, 0.0, 0.0]
        np.save(folder / name / "scores.npy", scores)


def test_hard_weighting_drops_doomed_boosts_rows_and_reports_counts(tmp_path, monkeypatch, capsys):
    from killscreen.ppo import load_checkpoint

    _hard_maze_examples(tmp_path / "games", resolve_game("pacman"))
    extra = ["--hard-share", "0.5", "--near-death-steps", "1"]
    _pretrain(monkeypatch, tmp_path, None, updates=2, extra=extra)
    out = capsys.readouterr().out
    assert "2 games, 3 training steps, 3 test steps" in out
    assert "hard weighting: hard rows 1" in out
    assert "doomed rows dropped 1" in out
    assert "endgame rows 1, near-death rows 1, hard share 0.500" in out
    first = {
        k: v.clone() for k, v in load_checkpoint(str(tmp_path / "out.pt"))[0].state_dict().items()
    }
    _pretrain(monkeypatch, tmp_path, None, updates=2, extra=extra)
    second = load_checkpoint(str(tmp_path / "out.pt"))[0].state_dict()
    for name, weights in first.items():
        assert torch.equal(weights, second[name])


def test_hard_weighting_off_keeps_old_behavior(tmp_path, monkeypatch, capsys):
    from killscreen.ppo import load_checkpoint

    _hard_maze_examples(tmp_path / "games", resolve_game("pacman"))
    _pretrain(monkeypatch, tmp_path, None, updates=2)
    plain = capsys.readouterr().out
    assert "2 games, 4 training steps, 4 test steps" in plain
    assert "hard weighting:" not in plain
    plain_weights = {
        k: v.clone() for k, v in load_checkpoint(str(tmp_path / "out.pt"))[0].state_dict().items()
    }
    _pretrain(monkeypatch, tmp_path, None, updates=2, extra=["--hard-share", "0"])
    zero = capsys.readouterr().out
    assert "hard weighting:" not in zero
    zero_weights = load_checkpoint(str(tmp_path / "out.pt"))[0].state_dict()
    for name, weights in plain_weights.items():
        assert torch.equal(weights, zero_weights[name])


def test_kl_anchor_needs_the_resumed_checkpoint(tmp_path, monkeypatch):
    _maze_examples(tmp_path / "games", resolve_game("pacman"))
    _checkpoint(tmp_path / "start.pt", "area", MAZE)
    with pytest.raises(SystemExit, match="--kl-coef needs --resume"):
        _pretrain(monkeypatch, tmp_path, None, updates=1, extra=["--kl-coef", "1.0"])
    _pretrain(monkeypatch, tmp_path, tmp_path / "start.pt", updates=1, extra=["--kl-coef", "1.0"])


def test_batches_are_split_by_shares():
    assert pretrain.batch_parts([0.7, 0.3], 1024) == [717, 307]
    assert sum(pretrain.batch_parts([1, 1, 1], 1024)) == 1024


@pytest.mark.parametrize(("shares", "picked"), [(["1", "3"], 2), (["3", "1"], 3)])
def test_shares_decide_which_folder_is_copied(tmp_path, monkeypatch, shares, picked):
    from killscreen.ppo import greedy_action, load_checkpoint

    game = resolve_game("pacman")
    for name, action in (("games", 3), ("more", 2)):
        _maze_examples(tmp_path / name, game)
        for part in ("a", "b"):
            np.save(tmp_path / name / part / "actions.npy", np.array([action, action]))
            np.save(tmp_path / name / part / "scores.npy", np.full((2, 5), np.nan, np.float32))
    extra = ["--examples", str(tmp_path / "games"), str(tmp_path / "more"), "--shares", *shares]
    _pretrain(monkeypatch, tmp_path, None, updates=200, extra=extra)
    model, _ = load_checkpoint(str(tmp_path / "out.pt"))
    assert greedy_action(model, np.full(6, 0.5, dtype=np.float32)) == picked


def test_shares_need_one_number_for_each_folder(tmp_path, monkeypatch):
    _maze_examples(tmp_path / "games", resolve_game("pacman"))
    with pytest.raises(SystemExit, match="one number for each"):
        _pretrain(monkeypatch, tmp_path, None, extra=["--shares", "1", "2"])


def test_a_screen_of_donkey_kong_jr_trains_from_states_and_held_actions(
    tmp_path, monkeypatch, capsys
):
    from test_dkongjr_chains_route import state_at

    from killscreen.dkongjr_chains_view import ChainsView, chains_feature_count
    from killscreen.ppo import load_checkpoint

    game, start = resolve_game("dkongjr"), state_at(103, 230)
    changes = [
        {},
        {"junior_y": 227},
        {"junior_jumping": 1},
        {"junior_alive": 0},
        {"junior_alive": 1, "lives": 2, "junior_jumping": 0},
        {"keys_left": 0},
    ]
    states, state = [], dict.fromkeys(game.state_keys(), 0) | start
    for change in changes:
        state = state | change
        states.append(state)
    held = np.array([0, 3, 3, 0, 4])
    for name in ("a", "b"):
        folder = tmp_path / "games" / name
        folder.mkdir(parents=True)
        np.save(folder / "keys.npy", np.array(list(state)))
        np.save(folder / "states.npy", np.array([list(s.values()) for s in states]))
        np.save(folder / "actions.npy", np.array([3, 3, 0, 0, 3]))
        np.save(folder / "held.npy", held)
    rows = pretrain.load_game_rows(
        tmp_path / "games" / "a",
        game,
        gamma=0.5,
        rivet_screen=False,
        elevator_screen=False,
        conveyor_screen=False,
        jr_screen="jr_chains",
        barrel_view="dkong",
        frogger_view="frogger",
    )
    names, view = game.action_names(), ChainsView()
    shown = [view.observe(s, names[h]) for s, h in zip(states[:-1], held, strict=True)]
    assert np.array_equal(rows["jr_chains"], shown)
    assert rows["live"].tolist() == [True, True, True, False, True]
    assert rows["weight"].tolist() == pytest.approx([1, 1, 0.1, 0.1, 1])
    # Three pixels with two hands, then the life, and the next one's clear.
    assert rows["returns"].tolist() == pytest.approx([0.05 - 1.25, -2.5, -5, 0, 10])
    extra = ["--game", "dkongjr", "--jr-screen", "jr_chains"]
    _pretrain(monkeypatch, tmp_path, None, updates=2, extra=extra)
    assert "2 games, 4 training steps, 4 test steps" in capsys.readouterr().out
    _, meta = load_checkpoint(str(tmp_path / "out.pt"))
    assert (meta["obs_mode"], meta["obs_shape"]) == ("jr_chains", [chains_feature_count()])


def test_an_ablation_of_grid_recordings_is_what_the_net_trains_on(tmp_path, monkeypatch):
    from killscreen.ppo import load_checkpoint

    _hard_maze_examples(tmp_path / "games", resolve_game("pacman"))
    for name in ("a", "b"):
        grid = np.full((4, 310), 0.5, dtype=np.float32)
        np.save(tmp_path / "games" / name / "maze_turns_actions_history_buffer_grid.npy", grid)
    _pretrain(monkeypatch, tmp_path, None, extra=["--buffer-ablation", "zero"])
    _, meta = load_checkpoint(str(tmp_path / "out.pt"))
    assert meta["obs_mode"] == "maze_turns_actions_history_buffer_zero"
    assert meta["obs_shape"] == [300]
