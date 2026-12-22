"""Turn MAME input recordings (.inp) into training examples.

MAME replays the recording while the bridge captures, every `frame_skip`
frames, what KillscreenEnv would have shown and what the player was holding.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from killscreen.env import KillscreenEnv
from killscreen.game import GameDef
from killscreen.mame import MameBridge, MameExited


def recorded_set(inp: str | Path) -> str:
    """The MAME set a recording was made on, from its header."""
    with open(inp, "rb") as f:
        header = f.read(64)
    if header[:8] != b"MAMEINP\0":
        raise ValueError(f"{inp} is not a MAME input recording")
    return header[0x14:0x20].split(b"\0")[0].decode("ascii")


def held_action(game: GameDef, held: list[str], before: list[str], last: int) -> int:
    """Index of the action the player is holding; the newer one if two are held."""
    names = {a.inputs[0]: i for i, a in enumerate(game.actions) if len(a.inputs) == 1}
    idle = next(i for i, a in enumerate(game.actions) if not a.inputs)
    down = [t for t in held if t in names]
    if not down:
        return idle
    if len(down) == 1:
        return names[down[0]]
    new = [t for t in down if t not in before]
    if len(new) == 1:
        return names[new[0]]
    return last if last in [names[t] for t in down] else names[down[0]]


def read_recording(
    game: str | Path | GameDef,
    inp: str | Path,
    *,
    downscale: str = "area",
    frame_skip: int = 4,
) -> dict[str, np.ndarray]:
    """Replay one recording.

    Row i holds the frame and RAM features at step i, the action the player
    held over the next `frame_skip` frames, and the state keys as integers.
    Rows run from the first live frame to the end of the game. `states` has one
    extra row, the state after the last step. `downscale` is the setting used.
    """
    inp = Path(inp).resolve()
    env = KillscreenEnv(game, obs_mode="pixels+ram", downscale=downscale, frame_skip=frame_skip)
    env.close()
    keys = env.game.state_keys()
    frames, ram, actions, states = [], [], [], []
    bridge = MameBridge(
        recorded_set(inp),
        inputs=env.game.inputs,
        blank_roms=env.game.blank_roms,
        mame_args=["-input_directory", str(inp.parent), "-playback", inp.name]
        + ["-exit_after_playback"],
    )
    before, last = [], 0
    try:
        with bridge:
            started = False
            while not started:
                values, pixels, _ = bridge.step("noop", 1, reads=env._reads, pixels=True)
                state = env.game.decode_state(values)
                started = state["game_state"] == 3 and state["level_substate"] == 3
            while not env.game.is_done(state):
                seen, state_seen = pixels, state
                window = []
                for i in range(frame_skip):
                    # An input shows in HELD after the first frame it is held for, so
                    # the last read comes with the next row's frame.
                    if i < frame_skip - 1:
                        bridge.step("noop", 1, pixels=False)
                    else:
                        values, pixels, _ = bridge.step("noop", 1, reads=env._reads, pixels=True)
                    held = bridge.held_inputs()
                    last = held_action(env.game, held, before, last)
                    window.append(last)
                    before = held
                state = env.game.decode_state(values)
                frames.append(env._preprocess(seen))
                ram.append(env._ram_features(state_seen))
                states.append([state_seen[k] for k in keys])
                count = Counter(window)
                actions.append(max(window[::-1], key=lambda a: count[a]))
            states.append([state[k] for k in keys])
    except MameExited:
        # The recording stopped before the game ended, inside an unfinished row.
        if actions:
            states.append([state[k] for k in keys])
    return {
        "frames": np.array(frames, dtype=np.uint8),
        "ram": np.array(ram, dtype=np.float32),
        "actions": np.array(actions, dtype=np.int64),
        "states": np.array(states, dtype=np.int64),
        "keys": np.array(keys),
        "downscale": np.array(downscale),
    }
