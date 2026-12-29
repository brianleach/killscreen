import numpy as np
from test_pacman_turns import GAME, RING, _state, _vram

from killscreen.pacman_turns import TurnsView, turns_feature_count
from killscreen.pacman_turns_actions import (
    ACTIONS,
    CORNER,
    DESIRED,
    OVERRIDE,
    PAUSE,
    TurnsActionsView,
    turns_actions_feature_count,
)


def _extra(view, state, vram):
    seen = view.observe(state, vram)
    assert len(seen) == turns_actions_feature_count(GAME)
    return seen[turns_feature_count(GAME) :]


def test_the_action_values_follow_the_turns_view():
    vram = _vram(RING)
    state = _state(pacman=(4, 0)) | {
        "pacman_desired": 3,
        "pacman_pause_frames": 7,
        "pacman_corner_from": 2,
    }
    base = TurnsView(GAME, vram).observe(state, vram)
    view = TurnsActionsView(GAME, vram)
    view.last_action = 4
    view.last_requested_action = 1
    view.sticky_override = True
    seen = view.observe(state, vram)
    assert np.array_equal(seen[: turns_feature_count(GAME)], base)
    extra = seen[turns_feature_count(GAME) :]
    at = 0
    assert extra[at : at + DESIRED].tolist() == [0, 0, 0, 1, 0]
    at += DESIRED
    assert extra[at : at + ACTIONS].tolist() == [0, 1, 0, 0, 0]
    at += ACTIONS
    assert extra[at : at + ACTIONS].tolist() == [0, 0, 0, 0, 1]
    at += ACTIONS
    assert extra[at : at + OVERRIDE].tolist() == [1.0]
    at += OVERRIDE
    assert extra[at : at + PAUSE].tolist() == [1.0]
    at += PAUSE
    assert extra[at : at + CORNER].tolist() == [0, 0, 1, 0, 0]


def test_missing_action_fields_fall_back_to_the_last_played_action():
    vram = _vram(RING)
    state = _state(pacman=(4, 0))
    view = TurnsActionsView(GAME, vram)
    view.last_action = 2
    extra = _extra(view, state, vram)
    assert extra[:DESIRED].tolist() == [0, 0, 1, 0, 0]
    at = DESIRED + ACTIONS + ACTIONS
    assert extra[at : at + OVERRIDE].tolist() == [0.0]
    at += OVERRIDE
    assert extra[at : at + PAUSE].tolist() == [0.0]
    at += PAUSE
    assert extra[at : at + CORNER].tolist() == [1, 0, 0, 0, 0]
