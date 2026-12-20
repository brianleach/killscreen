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


def _examples(folder, game, downscale):
    for name in ("a", "b"):
        (folder / name).mkdir(parents=True)
        _save_states(folder / name, game, [{}, {"score": 10}, {"score": 20}])
        np.save(folder / name / "frames.npy", np.zeros((2, 84, 84), dtype=np.uint8))
        np.save(folder / name / "ram.npy", np.zeros((2, 3), dtype=np.float32))
        np.save(folder / name / "actions.npy", np.array([1, 2]))
        np.save(folder / name / "downscale.npy", np.array(downscale))


def _checkpoint(path, downscale):
    from killscreen.ppo import ActorCritic, PPOConfig, _space_from_meta, save_checkpoint

    meta = {
        "obs_mode": "pixels+ram",
        "obs_shape": [4, 84, 84],
        "ram_dim": 3,
        "n_actions": 5,
        "downscale": downscale,
    }
    model = ActorCritic(_space_from_meta(meta), 5)
    save_checkpoint(str(path), model, PPOConfig(), meta=meta)
    return model


def _pretrain(monkeypatch, tmp_path, start):
    argv = ["pretrain.py", "--examples", str(tmp_path / "games"), "--holdout", "b"]
    argv += ["--out", str(tmp_path / "out.pt"), "--resume", str(start), "--updates", "0"]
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
    with pytest.raises(SystemExit, match="different downscale"):
        _pretrain(monkeypatch, tmp_path, tmp_path / "start.pt")


def test_targets_follow_the_scores_and_fall_back_to_the_action():
    nan = float("nan")
    scores = torch.tensor([[nan, 2.0, nan, 2.0, 0.0], [nan] * 5])
    targets = pretrain.action_targets(torch.tensor([1, 2]), scores, temperature=1.0)
    assert targets[0, 1] == targets[0, 3] > targets[0, 4] > 0
    assert targets[0, 0] == targets[0, 2] == 0
    assert targets[1].tolist() == [0, 0, 1, 0, 0]


def test_mirror_swaps_sides_everywhere():
    pixels = torch.arange(8.0).reshape(1, 1, 2, 4)
    ram = torch.tensor([[96 / 255, 0.5]])
    targets = torch.tensor([[0.0, 0.0, 0.0, 0.75, 0.25]])
    pixels, ram, targets = pretrain.mirror(pixels, ram, targets, [0], [0, 1, 2, 4, 3])
    assert pixels[0, 0, 0].tolist() == [3, 2, 1, 0]
    assert torch.allclose(ram, torch.tensor([[160 / 255, 0.5]]))
    assert targets.tolist() == [[0, 0, 0, 0.25, 0.75]]


def test_shift_moves_whole_stacks_and_repeats_the_edge():
    stack = torch.arange(25.0).reshape(1, 1, 5, 5).repeat(64, 4, 1, 1)
    moved = pretrain.shift(stack, 1)
    assert moved.shape == stack.shape
    assert (moved == moved[:, :1]).all()
    assert set(moved[:, 0, 2, 2].tolist()) == {6, 7, 8, 11, 12, 13, 16, 17, 18}
