"""A hand-made Frogger board for the tests: every lane empty and still unless told otherwise."""

from killscreen.env import resolve_game

GAME = resolve_game("frogger")


def board(frog=(128, 14), lanes=None, **fields):
    """The frog at (x, row); `lanes` maps a lane's name to its objects' x, last one diving."""
    state = dict.fromkeys(GAME.state_keys(), 0)
    state |= {"in_play": 1, "game_state": 1, "lives": 3, "level": 1, "time_left": 60}
    state |= {"frog_x": frog[0], "frog_y": frog[1] * 16, "bay_clock": 1}
    for name, there in (lanes or {}).items():
        state[f"{name}_count"] = len(there)
        state |= {f"{name}_{i}_x": x for i, x in enumerate(there)}
    assert not set(fields) - set(state)
    return state | fields


def rate(row, pixels, every=0, wait=0):
    """A lane's speed: pixels a frame, or one pixel every so many frames."""
    keys = (f"lane_{row - 3}_{key}" for key in ("rate", "slow", "wait"))
    return dict(zip(keys, (every or pixels, int(every > 0), wait), strict=True))
