import numpy as np
import pytest
from test_pacman_turns import GAME, RING, RINGS, _state, _vram

from killscreen.env import MAZE_VIEWS, maze_view_extends
from killscreen.pacman_turns_actions_history import (
    TurnsActionsHistoryView,
    turns_actions_history_feature_count,
)
from killscreen.pacman_turns_buffer import (
    BLOCK,
    BLOCKED,
    CHANCE,
    DISTANCE,
    FOUND,
    MAX_DISTANCE,
    REACH_ALIVE,
    TurnsActionsHistoryBufferGridView,
    TurnsActionsHistoryBufferLevelView,
    TurnsActionsHistoryBufferMameView,
    TurnsActionsHistoryBufferView,
    TurnsActionsHistoryBufferZeroView,
    ablate_action_hidden_rows,
    grid_feature_count,
    grid_shape,
    turns_actions_history_buffer_feature_count,
    turns_actions_history_buffer_grid_feature_count,
    turns_actions_history_buffer_level_feature_count,
)


def _extra(view, *states, vram):
    for state in states:
        seen = view.observe(state, vram)
    assert len(seen) == turns_actions_history_buffer_feature_count(GAME)
    start = turns_actions_history_feature_count(GAME)
    return seen[start:].reshape(4, BLOCK)


def test_buffer_feature_count_and_layout():
    assert BLOCK == 5
    assert turns_actions_history_buffer_feature_count(GAME) == (
        turns_actions_history_feature_count(GAME) + 4 * BLOCK
    )
    assert turns_actions_history_buffer_feature_count(GAME) == 300
    assert MAZE_VIEWS["maze_turns_actions_history_buffer"][1](GAME) == 300
    assert maze_view_extends("maze_turns_actions_history", "maze_turns_actions_history_buffer")
    assert maze_view_extends("maze_turns_actions", "maze_turns_actions_history_buffer")
    assert not maze_view_extends("maze_turns_plus", "maze_turns_actions_history_buffer")


def test_buffer_view_keeps_the_history_prefix_and_reports_blocked_ways():
    vram = _vram(RINGS)
    # Moving right along the top lane from column 3 to column 2.
    first = _state(pacman=(3, 0))
    state = _state(pacman=(2, 0)) | {
        "pacman_desired": 4,
        "pacman_pause_frames": 2,
        "pacman_corner_from": 1,
    }
    base = TurnsActionsHistoryView(GAME, vram)
    base.last_action = 3
    base.last_requested_action = 4
    base.sticky_override = True
    base.history = ()
    base.observe(first, vram)
    expected = base.observe(state, vram)

    view = TurnsActionsHistoryBufferView(GAME, vram)
    view.last_action = 3
    view.last_requested_action = 4
    view.sticky_override = True
    view.observe(first, vram)
    seen = view.observe(state, vram)
    base_size = turns_actions_history_feature_count(GAME)
    assert seen.dtype == np.float32
    assert np.array_equal(seen[:base_size], expected)
    extra = seen[base_size:].reshape(4, BLOCK)
    # Up, down are blocked; left, right are open and stay zero.
    assert extra[:, BLOCKED].tolist() == [1.0, 1.0, 0.0, 0.0]
    # Down opens at column 0, two tiles ahead; up never opens along this lane.
    assert extra[1, FOUND] == 1.0
    assert extra[1, DISTANCE] == 2 / MAX_DISTANCE
    assert extra[1, REACH_ALIVE] == 1.0
    assert extra[1, CHANCE] == 1.0
    assert extra[0, FOUND] == 0.0 and extra[0, DISTANCE] == 0.0
    assert extra[0, REACH_ALIVE] == 0.0 and extra[0, CHANCE] == 0.0
    assert np.all(extra[2:] == 0.0)


def test_a_ghost_on_the_straight_path_blocks_the_buffer_forecast():
    vram = _vram(RINGS)
    first = _state(pacman=(3, 0))
    state = _state({"blinky": None}, pacman=(2, 0), blinky=(1, 0))
    extra = _extra(
        TurnsActionsHistoryBufferView(GAME, vram),
        first,
        state,
        vram=vram,
    )
    # Down opens two tiles ahead, but Blinky sits on the first tile of the path.
    assert extra[1, BLOCKED] == 1.0 and extra[1, FOUND] == 1.0
    assert extra[1, REACH_ALIVE] == 0.0 and extra[1, CHANCE] == 0.0


def test_a_ghost_after_the_opening_makes_the_turn_chance_die():
    vram = _vram(RINGS)
    first = _state(pacman=(3, 0))
    state = _state({"blinky": None}, pacman=(2, 0), blinky=(0, 3))
    extra = _extra(
        TurnsActionsHistoryBufferView(GAME, vram),
        first,
        state,
        vram=vram,
    )
    assert extra[1, FOUND] == 1.0 and extra[1, REACH_ALIVE] == 1.0
    assert extra[1, CHANCE] == 0.0


def test_buffer_values_are_zero_when_play_is_stopped():
    vram = _vram(RINGS)
    state = _state(pacman=(2, 0)) | {"level_substate": 0}
    extra = _extra(TurnsActionsHistoryBufferView(GAME, vram), state, vram=vram)
    assert np.all(extra == 0.0)


def test_open_corridor_has_no_blocked_ways_in_its_block():
    vram = _vram(RING)
    extra = _extra(
        TurnsActionsHistoryBufferView(GAME, vram),
        _state(pacman=(4, 0)),
        vram=vram,
    )
    # Facing is not known yet, but left and right are open and up and down are blocked.
    assert extra[:, BLOCKED].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert np.all(extra[:, FOUND:] == 0.0)


def test_buffer_level_view_appends_level_bucket_and_dots():
    vram = _vram(RINGS)
    state = _state(pacman=(2, 0)) | {"level": 4, "dots_remaining": 123}
    base = TurnsActionsHistoryBufferView(GAME, vram).observe(state, vram)
    view = TurnsActionsHistoryBufferLevelView(GAME, vram)
    seen = view.observe(state, vram)
    assert turns_actions_history_buffer_level_feature_count(GAME) == 322
    assert MAZE_VIEWS["maze_turns_actions_history_buffer_level"][1](GAME) == 322
    assert maze_view_extends(
        "maze_turns_actions_history_buffer", "maze_turns_actions_history_buffer_level"
    )
    assert np.array_equal(seen[:300], base)
    extra = seen[300:]
    assert extra.shape == (22,)
    assert extra[4] == 1.0 and np.count_nonzero(extra[:21]) == 1
    assert extra[21] == pytest.approx(123 / 244)
    stopped = view.observe(state | {"level_substate": 0}, vram)
    assert np.all(stopped[300:] == 0.0)


def test_buffer_ablation_views_remove_the_mame_missing_fields():
    vram = _vram(RINGS)
    state = _state(pacman=(2, 0)) | {"pacman_desired": 4, "pacman_pause_frames": 7}
    base = TurnsActionsHistoryBufferView(GAME, vram).observe(state, vram)
    mame = TurnsActionsHistoryBufferMameView(GAME, vram).observe(state, vram)
    zero = TurnsActionsHistoryBufferZeroView(GAME, vram).observe(state, vram)
    assert len(mame) == 300 and len(zero) == 300
    assert np.array_equal(mame, ablate_action_hidden_rows(base[None], GAME, "mame")[0])
    assert np.array_equal(zero, ablate_action_hidden_rows(base[None], GAME, "zero")[0])
    # Desired is replaced by the played action in the MAME view and zeroed in zero.
    assert np.array_equal(mame[150:155], base[160:165])
    assert np.all(zero[150:155] == 0.0)
    assert zero[166] == 0.0 and np.all(zero[167:172] == 0.0)
    for lag in range(6):
        at = 172 + lag * 18
        assert np.array_equal(mame[at + 10 : at + 15], base[at + 5 : at + 10])
        assert np.all(zero[at + 10 : at + 15] == 0.0)


def test_buffer_grid_view_appends_walls_dots_pacman_and_ghosts():
    vram = _vram([line.replace(" ", ".") for line in RINGS])
    state = _state(pacman=(2, 0), blinky=(1, 0))
    base = TurnsActionsHistoryBufferView(GAME, vram).observe(state, vram)
    view = TurnsActionsHistoryBufferGridView(GAME, vram)
    seen = view.observe(state, vram)
    channels, height, width = grid_shape(GAME)
    assert channels == 4 and (height, width) == (31, 28)
    assert grid_feature_count(GAME) == 4 * 31 * 28
    assert turns_actions_history_buffer_grid_feature_count(GAME) == 300 + 4 * 31 * 28
    assert MAZE_VIEWS["maze_turns_actions_history_buffer_grid"][1](GAME) == 300 + 4 * 31 * 28
    assert maze_view_extends(
        "maze_turns_actions_history_buffer", "maze_turns_actions_history_buffer_grid"
    )
    assert len(seen) == 300 + 4 * 31 * 28
    assert np.array_equal(seen[:300], base)
    grid = seen[300:].reshape(4, 31, 28)
    assert grid[0].sum() < 4 * 31 * 28 and grid[0].sum() > 0
    assert grid[1].sum() > 0
    assert grid[2].sum() == 1.0 and grid[3].sum() >= 2.0
