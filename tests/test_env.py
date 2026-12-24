import os
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from killscreen.env import KillscreenEnv, _area_weights

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)


@pytest.fixture(scope="module")
def env():
    e = KillscreenEnv("pacman", start_delay_max_frames=0, max_episode_steps=20)
    yield e
    e.close()


def test_passes_gymnasium_env_checker():
    e = KillscreenEnv("pacman", start_delay_max_frames=0, max_episode_steps=5)
    try:
        check_env(e, skip_render_check=True)
    finally:
        e.close()


def test_reset_observation_and_state(env):
    obs, info = env.reset(seed=0)
    assert obs.shape == (4, 84, 84)
    assert obs.dtype == np.uint8
    assert env.observation_space.contains(obs)
    assert info["game_state"] == 3
    assert info["level_substate"] == 3
    assert info["lives"] == 3
    assert info["dots_remaining"] == 244
    assert env.last_state["game_state"] == 3
    # The initial stack is four copies of the same frame.
    for i in range(1, 4):
        assert np.array_equal(obs[0], obs[i])


def test_step_returns_five_tuple_and_truncates(env):
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert terminated is False
    assert truncated is False
    for _ in range(19):
        _, _, _, truncated, _ = env.step(0)
    assert truncated is True


def test_seeded_rollout_is_deterministic(env):
    def rollout(seed):
        obs, _ = env.reset(seed=seed)
        out = [obs.copy()]
        for action in [1, 2, 0, 3, 4, 1, 1, 2]:
            obs, reward, terminated, truncated, info = env.step(action)
            out.append((obs.copy(), reward, terminated, truncated, env.last_state))
        return out

    a = rollout(123)
    b = rollout(123)
    assert np.array_equal(a[0], b[0])
    for x, y in zip(a[1:], b[1:], strict=True):
        assert np.array_equal(x[0], y[0])
        assert x[1:] == y[1:]


def test_pixels_plus_ram_observation():
    e = KillscreenEnv(
        "pacman", obs_mode="pixels+ram", start_delay_max_frames=0, render_mode="rgb_array"
    )
    try:
        obs, _ = e.reset(seed=0)
        assert set(obs) == {"pixels", "ram"}
        assert obs["pixels"].shape == (4, 84, 84)
        assert obs["ram"].dtype == np.float32
        assert obs["ram"].shape == (len(e.game.feature_fields()),)
        assert np.all((obs["ram"] >= 0.0) & (obs["ram"] <= 1.0))
        assert e.observation_space.contains(obs)
        frame = e.render()
        assert frame.shape == (288, 224, 3)
        assert frame.dtype == np.uint8
    finally:
        e.close()


def test_sticky_actions_suppress_new_action():
    sticky = KillscreenEnv(
        "pacman", frame_skip=10, sticky_action_prob=1.0, start_delay_max_frames=0
    )
    clean = KillscreenEnv(
        "pacman", frame_skip=10, sticky_action_prob=0.0, start_delay_max_frames=0
    )
    try:
        # Pac-Man auto-moves left at start, so compare against a noop rollout.
        sticky.reset(seed=0)
        clean.reset(seed=0)
        clean.step(0)
        noop_x = clean.last_state["pacman_x"]
        sticky.step(4)  # right, suppressed -> noop
        sticky_x = sticky.last_state["pacman_x"]
        clean.reset(seed=0)
        clean.step(4)
        right_x = clean.last_state["pacman_x"]
        assert sticky_x == noop_x
        assert right_x != noop_x
    finally:
        sticky.close()
        clean.close()


def test_every_dot_is_visible_to_the_agent():
    e = KillscreenEnv(
        "pacman", start_delay_max_frames=0, include_vram=True, render_mode="rgb_array"
    )
    try:
        obs, _ = e.reset(seed=0)
        text, vram, screen = e.game.text, e.last_vram, e.render().max(axis=2)
    finally:
        e.close()
    dots = 0
    for row in range(text.grid_height):
        for col in range(text.grid_width):
            tile = vram[col * text.grid_stride + row + text.grid_row_offset]
            if tile not in (text.dot_tile, text.energizer_tile):
                continue
            dots += 1
            top, left = (row + 3) * 8, col * 8  # the maze starts three tiles down
            lit_rows, lit_cols = np.nonzero(screen[top : top + 8, left : left + 8])
            assert len(lit_rows) > 0
            seen = obs[0][
                (top + lit_rows) * 84 // screen.shape[0], (left + lit_cols) * 84 // screen.shape[1]
            ]
            assert seen.max() >= 16, f"dot at row {row}, column {col}"
    assert dots == 244


def test_unknown_downscale_is_rejected():
    with pytest.raises(ValueError, match="downscale"):
        KillscreenEnv("pacman", downscale="bilinear")


def test_area_downscale_keeps_the_mean():
    idx, weights = _area_weights(288, 84)
    line = np.random.default_rng(0).random(288)
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert np.isclose((line[idx] * weights).sum(axis=1).mean(), line.mean())


@pytest.fixture
def practice_env(tmp_path):
    text = (ROOT / "games" / "pacman.toml").read_text()
    path = tmp_path / "pacman.toml"
    path.write_text(text.replace("save_at = [80, 50, 30, 20, 10]", "save_at = [240, 235]"))
    e = KillscreenEnv(path, sticky_action_prob=0.0, start_delay_max_frames=0, practice_prob=1.0)
    yield e
    e.close()


def _eat_down_to(env, dots_remaining):
    left = env.game.action_names().index("left")
    for _ in range(200):
        _, _, _, _, info = env.step(left)
        if info["dots_remaining"] <= dots_remaining:
            return info
    raise AssertionError("Pac-Man did not eat enough dots")


def test_practice_start_resumes_a_saved_board(practice_env):
    _, info = practice_env.reset(seed=0)
    assert (info["practice_start"], info["dots_remaining"]) == (0, 244)
    _eat_down_to(practice_env, 238)
    obs, info = practice_env.reset()
    assert info["practice_start"] == 1
    assert 238 <= info["dots_remaining"] <= 240
    assert info["game_state"] == 3
    assert np.array_equal(obs[0], obs[3])
    _eat_down_to(practice_env, info["dots_remaining"] - 1)


def test_reset_keeps_a_save_made_on_the_last_step(practice_env):
    practice_env.reset(seed=0)
    _eat_down_to(practice_env, 240)
    _, info = practice_env.reset()
    assert (info["practice_start"], info["dots_remaining"]) == (1, 240)


def test_mame_draws_only_for_a_picture_or_a_text():
    drawn = {}
    for mode, render in (("pixels", None), ("maze", None), ("maze", "rgb_array"), ("text", None)):
        e = KillscreenEnv("pacman", obs_mode=mode, render_mode=render)
        drawn[mode, render] = e._bridge.draw
        e.close()
    assert [key for key, draws in drawn.items() if not draws] == [("maze", None)]


def test_a_game_that_is_not_drawn_is_the_same_game():
    envs = [KillscreenEnv("pacman", obs_mode="maze", render_mode=r) for r in ("rgb_array", None)]
    try:
        for seed in (0, 1):  # the second one starts with a soft reset of a game in play
            drawn, plain = [e.reset(seed=seed)[0] for e in envs]
            for action in np.random.default_rng(seed).integers(envs[0].action_space.n, size=150):
                assert np.array_equal(drawn, plain)
                assert envs[0].last_state == envs[1].last_state
                assert envs[0].last_vram == envs[1].last_vram
                drawn, plain = [e.step(int(action))[0] for e in envs]
    finally:
        for e in envs:
            e.close()
