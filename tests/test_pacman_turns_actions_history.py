import numpy as np
from test_pacman_turns import GAME, RING, _state, _vram

from killscreen.pacman_turns_actions import (
    ACTIONS,
    DESIRED,
    OVERRIDE,
    TurnsActionsView,
    turns_actions_feature_count,
)
from killscreen.pacman_turns_actions_history import (
    HISTORY,
    STEP_FEATURES,
    ActionStep,
    TurnsActionsHistoryView,
    make_step_record,
    turns_actions_history_feature_count,
)


def test_history_feature_count_and_layout():
    assert STEP_FEATURES == 18
    assert turns_actions_history_feature_count(GAME) == turns_actions_feature_count(GAME) + (
        HISTORY * STEP_FEATURES
    )
    assert turns_actions_history_feature_count(GAME) == 280


def test_history_view_keeps_the_actions_prefix_and_encodes_blocks():
    vram = _vram(RING)
    state = _state(pacman=(4, 0)) | {
        "pacman_desired": 3,
        "pacman_pause_frames": 7,
        "pacman_corner_from": 2,
    }
    base = TurnsActionsView(GAME, vram)
    base.last_action = 4
    base.last_requested_action = 1
    base.sticky_override = True
    expected_base = base.observe(state, vram)
    view = TurnsActionsHistoryView(GAME, vram)
    view.last_action = 4
    view.last_requested_action = 1
    view.sticky_override = True
    view.history = (
        ActionStep(3, 1, 2, 1, 1, 0),
        ActionStep(4, 4, 4, 0, 1, 1),
    )
    seen = view.observe(state, vram)
    assert len(seen) == turns_actions_history_feature_count(GAME)
    assert seen.dtype == np.float32
    base_size = turns_actions_feature_count(GAME)
    assert np.array_equal(seen[:base_size], expected_base)
    history = seen[base_size:]
    first = history[:STEP_FEATURES]
    at = 0
    assert first[at : at + ACTIONS].tolist() == [0, 0, 0, 1, 0]
    at += ACTIONS
    assert first[at : at + ACTIONS].tolist() == [0, 1, 0, 0, 0]
    at += ACTIONS
    assert first[at : at + DESIRED].tolist() == [0, 0, 1, 0, 0]
    at += DESIRED
    assert first[at : at + OVERRIDE].tolist() == [1.0]
    at += OVERRIDE
    assert first[at:].tolist() == [1.0, 0.0]
    second = history[STEP_FEATURES : 2 * STEP_FEATURES]
    assert second[ACTIONS : 2 * ACTIONS].tolist() == [0, 0, 0, 0, 1]
    assert second[2 * ACTIONS + DESIRED] == 0.0
    assert second[-2:].tolist() == [1.0, 1.0]
    assert np.all(history[2 * STEP_FEATURES :] == 0.0)


def test_make_step_record_change_flags_use_previous_or_noop():
    first = make_step_record(3, 3, 3, False)
    assert first == (3, 3, 3, 0, 1, 1)
    second = make_step_record(4, 3, 4, True, first)
    assert second == (4, 3, 4, 1, 1, 0)
    third = make_step_record(4, 4, 4, False, second)
    assert third == (4, 4, 4, 0, 0, 1)
    noop = make_step_record(0, 0, 0, False)
    assert noop == (0, 0, 0, 0, 0, 0)
