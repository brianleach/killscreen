import numpy as np
import pytest
from frogger_board import board, rate

from killscreen.env import KillscreenEnv
from killscreen.frogger_view import (
    BAY,
    CREATURE,
    DIVER,
    FROG,
    HOPPING,
    ROW,
    ROWS,
    WAITING,
    FroggerView,
    frogger_feature_count,
)

HOPS = FROG + WAITING
UP, DOWN, LEFT, RIGHT = (slice(HOPS + i * HOPPING, HOPS + (i + 1) * HOPPING) for i in range(4))
LANES = HOPS + 4 * HOPPING
OWN, NEXT, AFTER, BELOW = (slice(LANES + i * ROW, LANES + (i + 1) * ROW) for i in range(4))
DIVERS = LANES + ROWS * ROW
MOUTH = DIVERS + 2 * DIVER
CREATURES = MOUTH + 3
BAYS = CREATURES + 3 * CREATURE


def view(state, held="noop"):
    seen = FroggerView().observe(state, held)
    assert seen.shape == (frogger_feature_count(),) and seen.dtype == np.float32
    assert np.abs(seen).max() <= 1
    return seen


def near(values):
    return pytest.approx(values, abs=1e-6)


def test_the_view_places_the_frog_and_its_stick():
    seen = view(board((128, 9), time_left=30), held="down")
    assert np.flatnonzero(seen[:12]).tolist() == [6]
    assert seen[12] == near(128 / 255) and seen[15:19].tolist() == [0, 1, 0, 0]
    assert seen[20] == 0.5


def test_the_view_is_empty_without_a_frog_in_play():
    assert not view(board((128, 1))).any()
    assert not view(board(dying=1)).any()
    assert not view(board(frog_home=1)).any()
    assert not view(board(in_play=0)).any()


def test_the_view_says_which_hops_are_safe():
    # Lands, frames it can stay, lands when started a step late, the same, and home.
    car = board(lanes={"car": [150]})
    assert view(car)[UP].tolist() == [1, 0, 0, 0, 0, 0]
    assert view(car)[LEFT].tolist() == [1, 1, 1, 1, 1, 0]
    assert view(board())[UP].tolist() == [1, 1, 1, 1, 1, 0]
    assert view(board())[DOWN][0] == 0 and view(board((30, 14)))[LEFT][0] == 0
    top = {"log_top": [150]}
    assert view(board((120, 3), top))[UP][5] == 1
    assert view(board((120, 3), top, home_2_filled=1))[UP][5] == 0
    bitten = board((120, 3), top, level=2, bay_crocodile=3, bay_clock=100)
    assert view(bitten)[UP].tolist() == [1, 0, 0, 0, 0, 0]
    # A car on its way reaches the landing place later.
    coming = view(board(lanes={"car": [180]}, **rate(13, 1)))[UP]
    assert coming[1] == 1 and 0 < coming[2] < 1 and coming[4] < coming[2]


def test_a_hop_under_a_filled_bay_is_not_safe_when_it_cannot_end():
    # The bay stops the hop, and the log takes the frog out of it only slowly.
    top = ((225, 3), {"log_top": [250]})
    assert view(board(*top, **rate(3, 1, every=3)))[LEFT][:2].tolist() == [1, 1]
    seen = view(board(*top, home_4_filled=1, **rate(3, 1, every=3)))
    assert seen[LEFT][:3].tolist() == [1, 0, 0]
    # A faster log has him out, and the hop over, a step or two late.
    fast = view(board((220, 3), {"log_top": [250]}, home_4_filled=1, **rate(3, 1)))
    assert fast[LEFT][:2].tolist() == [1, 1]


def test_a_direction_the_stick_still_holds_does_nothing():
    spent = board(held_up=1)
    assert view(spent, held="up")[UP][0] == 0 and view(spent, held="left")[UP][0] == 1
    # A press the game did not read, as under a filled bay, can still hop.
    assert view(board(), held="up")[UP][0] == 1


def test_the_view_says_how_long_the_frog_can_stay():
    # A tractor 5 frames off: a hop now gets away, one a step later does not.
    close = view(board((120, 12), {"tractor": [118]}, **rate(12, 1)))
    assert close[FROG : FROG + 2].tolist() == near([5 / 64, 0])
    assert close[UP][:5].tolist() == [1, 1, 1, 0, 0]
    snake = {"snake_0_state": 1, "snake_0_right": 1, "snake_0_x": 100, "snake_0_y": 0x7E}
    assert view(board((110, 8), level=3))[FROG] == 1
    assert view(board((110, 8), level=3, **snake))[FROG] == 0
    mouth = board((130, 3), {"log_top": [164]}, level=2, river_crocodile=1)
    assert view(mouth)[FROG] == 0 and view(mouth | {"river_crocodile": 0})[FROG] == 1
    # Turtles under for three more frames: no hop a step later for a frog who is not there then.
    sunk = view(board((128, 7), {"threes": [30, 145]}, threes_clock=88))
    assert sunk[FROG] == 0 and sunk[LEFT][3] == 0
    # The log carries the frog off the screen.
    assert view(board((225, 6), {"log_short": [245]}, **rate(6, 1)))[FROG] == near(5 / 64)


def test_the_view_times_the_gaps_of_a_road():
    row = view(board((128, 14), {"car": [177]}, **rate(13, 2)))[NEXT]
    assert row[:4].tolist() == [0, 1, 0, 0]
    # The car's reach ends at frog x 157: 20 pixels off at 2 a frame, then 18 wide.
    assert row[4:7].tolist() == [-0.5, -0.5, 1]
    assert row[7:9].tolist() == near([14.5 / 128, 23.5 / 128])


def test_the_view_times_the_footholds_of_the_river():
    logs = {"log_short": [150], "log_long": [120]}
    seen = view(board((128, 6), logs, **rate(6, 1), **rate(5, 1)))
    own, up = seen[OWN], seen[NEXT]
    # On its own log nothing comes nearer: 10 pixels to the nose, 33 to the tail.
    assert own[4:7].tolist() == [0.25, 0, 1] and own[7] == 1
    assert own[11:13].tolist() == near([34 / 128, 11 / 128])
    # Both lanes move alike, so the log above, 20 pixels to the left, never comes.
    assert up[5] == 0 and up[6] == 0 and up[7] == 1


def test_the_view_knows_the_divers():
    seen = view(board((128, 8), {"threes": [30, 145]}, threes_clock=64))
    assert seen[NEXT][-1] == 1
    assert seen[DIVERS + 4 : DIVERS + 7].tolist() == near([0, 8 / 256, 16 / 256])
    assert view(board((128, 8), {"threes": [145, 30]}))[NEXT][-1] == 0


def test_the_view_shows_creatures_and_the_mouth():
    otter = {"otter_state": 1, "otter_x": 160, "otter_y": 0x60, "otter_left": 1}
    seen = view(board((128, 7), {"threes": [145]}, level=4, **otter))
    assert not seen[CREATURES : CREATURES + 2 * CREATURE].any()
    found = seen[CREATURES + 2 * CREATURE : BAYS].tolist()
    assert found == near([1, -1 / 12, 0, 1, 0.25, 1, -1])
    mouth = view(board((128, 4), {"log_top": [164], "pairs": [145]}, level=2, river_crocodile=1))
    assert mouth[MOUTH : MOUTH + 3].tolist() == near([1, 16 / 128, 0.5])
    assert view(board(lady_present=1, lady_x=140))[-3:].tolist() == near([1, 12 / 128, 0])


def test_the_view_shows_the_bays():
    state = board((100, 3), {"log_top": [130]}, level=2, bay_crocodile=3, home_4_filled=1)
    seen = view(state | {"bay_clock": 60} | rate(3, 1))
    third = seen[BAYS + 2 * BAY : BAYS + 3 * BAY].tolist()
    assert third == near([0, 1, 0, 20.5 / 256, 20.5 / 24, 0, 1 - 20.5 / 128])
    assert seen[BAYS + 4 * BAY] == 1
    assert seen[BAYS + 5 * BAY : BAYS + 5 * BAY + 2].tolist() == near([20 / 256, 116 / 256])
    # Filled, crocodile, fly: the crocodile goes at 176, and a fly comes on odd levels only.
    bay = slice(BAYS + 2 * BAY, BAYS + 2 * BAY + 3)
    assert view(board(level=2, bay_crocodile=3, bay_clock=200))[bay].tolist() == [0, 0, 0]
    assert view(board(level=2, bay_crocodile=3, bay_visitor=3))[bay].tolist() == [0, 1, 0]
    assert view(board(level=3, bay_visitor=3))[bay].tolist() == [0, 0, 1]
    assert view(board(level=3, bay_visitor=3, home_2_filled=1))[bay].tolist() == [1, 0, 0]


def test_the_view_needs_frogger_fields():
    with pytest.raises(ValueError, match="no frog_x field"):
        KillscreenEnv("pacman", obs_mode="frogger")
