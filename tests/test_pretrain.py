import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from killscreen.env import resolve_game  # noqa: E402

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
    rows = pretrain.load_game_rows(tmp_path, game, gamma=0.5)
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
