"""Replay a recorded MAME screen-clear transition trace in the clean-room DK simulator.

The trace and scenes stay under gitignored `data/` or a temporary directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import killscreen_dkong_sim
import numpy as np
from replay_conveyor import conveyor_scene
from replay_elevator import elevator_scene
from replay_rivet import rivet_scene

from killscreen.dkong_rom import with_tables

SCREEN_NAMES = {1: "barrels", 2: "conveyors", 3: "elevators", 4: "rivets"}
SCREEN_IDS = {name: key for key, name in SCREEN_NAMES.items()}
ORDER = (
    (1, 4),
    (1, 3, 4),
    (1, 2, 3, 4),
    (1, 2, 1, 3, 4),
    (1, 2, 1, 3, 1, 4),
)
SCREEN_LIST = 0x3A65
CLEAR_STAGES = {
    1: ((32, 32), (32, 32), (40, 0), (64, 0), (64, 64)),
    3: ((32, 32), (32, 32), (48, 0), (64, 0), (64, 64)),
    2: ((60, 0), (48, 0), (64, 0), (64, 64)),
    4: ((32, 32), (128, 0), (32, 32), (96, 0), (256, 0)),
}


def decode_score(ram: bytes) -> int:
    value = 0
    for byte in reversed(ram[0xB2:0xB5]):
        value = value * 100 + (byte >> 4) * 10 + (byte & 0x0F)
    return value


def signed_be(ram: bytes, offset: int) -> int:
    return int.from_bytes(bytes(ram[offset : offset + 2]), "big", signed=True)


def pointer_base(level: int) -> int:
    offset = 0
    for earlier in range(1, min(level, 5)):
        offset += len(ORDER[earlier - 1])
    return SCREEN_LIST + offset


def screen_position(level: int, pointer: int) -> int:
    return pointer - pointer_base(level)


def make_scene(screen_id: int, level: int, position: int, barrel_path: Path) -> dict:
    if screen_id == 1:
        scene = json.loads(barrel_path.read_text())
        scene["name"] = f"dkong_barrel_level{level}"
        scene["level"] = level
        scene["screen_position"] = position
        scene["bonus_start_hundreds"] = 80 if level >= 4 else 40 + 10 * level
        scene["difficulty"] = min(level, 5)
        return scene
    if screen_id == 2:
        scene = conveyor_scene(level)
    elif screen_id == 3:
        scene = elevator_scene(level)
    else:
        scene = rivet_scene()
        scene["level"] = level
        scene["bonus_start_hundreds"] = 80 if level >= 4 else 40 + 10 * level
        scene["difficulty"] = min(level, 5)
    scene["screen_position"] = position
    return scene


def initial_state(scene: dict, ram: bytes) -> dict:
    base = killscreen_dkong_sim.PySim(json.dumps(scene)).state()
    mario = base["mario"]
    mario.update(
        {
            "x": (ram[0x203] << 8) | ram[0x204],
            "y": (ram[0x205] << 8) | ram[0x206],
            "vx": signed_be(ram, 0x210),
            "launch": signed_be(ram, 0x212),
            "facing": "right" if ram[0x207] & 0x80 else "left",
            "on_ladder": ram[0x215] != 0,
            "on_lift": ram[0x398] != 0,
            "jumping": ram[0x216] != 0,
            "jump_frames": ram[0x214],
            "past_apex": ram[0x21F] != 0,
            "fell": ram[0x220] != 0,
            "landing": ram[0x21E],
            "alive": ram[0x200] != 0,
            "hammer": ram[0x217] != 0,
            "jump_held": bool(ram[0x10] & 0x80),
            "walk_phase": ram[0x20F],
            "takeoff_y": ram[0x20E] << 8,
        }
    )
    base["mario"] = mario
    base["score"] = decode_score(ram)
    base["lives"] = ram[0x228]
    base["level"] = ram[0x229]
    base["screen"] = SCREEN_NAMES[ram[0x227]]
    base["screen_position"] = screen_position(ram[0x229], ram[0x22A] + 256 * ram[0x22B])
    base["screen_pointer"] = ram[0x22A] + 256 * ram[0x22B]
    base["height"] = ram[0x22E]
    base["bonus_start"] = ram[0x2B0]
    base["bonus_left"] = ram[0x2B1]
    base["blue_bonus"] = ram[0x2B2]
    base["bonus_timer"] = ram[0x2B4]
    base["difficulty"] = ram[0x380]
    base["difficulty_counter"] = ram[0x381]
    base["fire_counter"] = ram[0x384]
    base["bonus_timeout_active"] = ram[0x386]
    base["bonus_timeout_timer"] = ram[0x387]
    base["rng"] = {
        "random": ram[0x18],
        "frame_clock": ram[0x1A],
        "idle_loops": ram[0x19],
    }
    step = int(ram[0x0A])
    base["phase"] = "screen_clear"
    base["transition_step"] = step
    base["clear_stage"] = ram[0x388]
    base["clear_timer"] = ram[0x09]
    base["clear_countdown"] = 0
    base["transition_reset"] = 0
    base["done"] = False
    base["latched_action"] = "Noop"
    base["death_timer"] = 0
    base["extra_life_awarded"] = base["score"] >= scene.get("extra_life_score", 7000)
    if step == 22 and base["clear_stage"] > 0:
        stage = int(base["clear_stage"])
        timer = int(base["clear_timer"])
        if timer > 0:
            base["clear_countdown"] = timer
        else:
            base["clear_countdown"] = CLEAR_STAGES[int(ram[0x227])][stage - 1][0]
    return base


def mame_generic(ram: bytes) -> dict[str, int]:
    return {
        "score": decode_score(ram),
        "lives": ram[0x228],
        "level": ram[0x229],
        "screen": ram[0x227],
        "step": ram[0x0A],
        "clear_stage": ram[0x388],
        "timer": ram[0x09],
        "bonus_start": ram[0x2B0],
        "bonus_left": ram[0x2B1],
        "blue_bonus": ram[0x2B2],
        "bonus_timer": ram[0x2B4],
        "mario_alive": int(ram[0x200] != 0),
        "mario_x": (ram[0x203] << 8) | ram[0x204],
        "mario_y": (ram[0x205] << 8) | ram[0x206],
        "mario_on_lift": int(ram[0x398] != 0),
        "mario_on_ladder": int(ram[0x215] != 0),
        "mario_jumping": int(ram[0x216] != 0),
        "mario_jump_frames": ram[0x214],
        "mario_past_apex": int(ram[0x21F] != 0),
        "mario_landing": ram[0x21E],
        "mario_fell": int(ram[0x220] != 0),
        "mario_vx": signed_be(ram, 0x210),
        "mario_launch": signed_be(ram, 0x212),
        "mario_walk_phase": ram[0x20F],
        "difficulty": ram[0x380],
        "difficulty_counter": ram[0x381],
        "fire_counter": ram[0x384],
        "screen_pointer": ram[0x22A] + 256 * ram[0x22B],
        "height": ram[0x22E],
    }


def sim_generic(state: dict) -> dict[str, int]:
    mario = state["mario"]
    phase = state["phase"]
    if phase == "playing":
        step = 12
    elif phase == "screen_clear":
        step = int(state["transition_step"])
    elif phase == "game_over":
        step = 0
    else:
        step = 13
    return {
        "score": int(state["score"]),
        "lives": int(state["lives"]),
        "level": int(state["level"]),
        "screen": SCREEN_IDS[str(state["screen"])],
        "step": step,
        "clear_stage": int(state["clear_stage"]),
        "timer": int(state["clear_timer"]) if phase == "screen_clear" else 0,
        "bonus_start": int(state["bonus_start"]),
        "bonus_left": int(state["bonus_left"]),
        "blue_bonus": int(state["blue_bonus"]),
        "bonus_timer": int(state["bonus_timer"]),
        "mario_alive": int(bool(mario["alive"])),
        "mario_x": int(mario["x"]),
        "mario_y": int(mario["y"]),
        "mario_on_lift": int(bool(mario["on_lift"])),
        "mario_on_ladder": int(bool(mario["on_ladder"])),
        "mario_jumping": int(bool(mario["jumping"])),
        "mario_jump_frames": int(mario["jump_frames"]),
        "mario_past_apex": int(bool(mario["past_apex"])),
        "mario_landing": int(mario["landing"]),
        "mario_fell": int(bool(mario["fell"])),
        "mario_vx": int(mario["vx"]),
        "mario_launch": int(mario["launch"]),
        "mario_walk_phase": int(mario["walk_phase"]),
        "difficulty": int(state["difficulty"]),
        "difficulty_counter": int(state["difficulty_counter"]),
        "fire_counter": int(state["fire_counter"]),
        "screen_pointer": int(state["screen_pointer"]),
        "height": int(state["height"]),
    }


def mame_objects(ram: bytes, screen: int) -> dict[str, int]:
    out: dict[str, int] = {}
    if screen == 1:
        for index in range(10):
            base = 0x700 + index * 0x20
            out[f"barrel_{index}_status"] = ram[base]
            out[f"barrel_{index}_x"] = (ram[base + 3] << 8) | ram[base + 4]
            out[f"barrel_{index}_y"] = (ram[base + 5] << 8) | ram[base + 6]
    if screen != 1:
        for index in range(5):
            base = 0x400 + index * 0x20
            out[f"fire_{index}_status"] = ram[base]
            out[f"fire_{index}_x"] = ram[base + 3]
            out[f"fire_{index}_y"] = ram[base + 5]
            out[f"fire_{index}_way"] = ram[base + 0x0D]
            out[f"fire_{index}_base"] = ram[base + 0x0F]
            out[f"fire_{index}_wait"] = ram[base + 0x16]
            out[f"fire_{index}_bob"] = ram[base + 0x13]
            out[f"fire_{index}_climb"] = ram[base + 0x14]
            out[f"fire_{index}_anim"] = ram[base + 0x15]
            out[f"fire_{index}_frozen"] = ram[base + 0x1C]
            out[f"fire_{index}_mark"] = ram[base + 0x19]
            out[f"fire_{index}_ladder_top"] = ram[base + 0x1D]
            out[f"fire_{index}_end"] = ram[base + 0x1F]
    if screen == 4:
        out["rivets_left"] = ram[0x290]
        for index in range(8):
            out[f"rivet_{index}"] = ram[0x292 + index]
        for index in range(2):
            base = 0x680 + index * 0x10
            out[f"hammer_{index}_there"] = ram[base]
            out[f"hammer_{index}_used"] = ram[base + 1]
    if screen == 3:
        for index in range(6):
            base = 0x600 + index * 0x10
            out[f"lift_{index}_status"] = ram[base]
            out[f"lift_{index}_x"] = ram[base + 3]
            out[f"lift_{index}_y"] = ram[base + 5]
        for index in range(10):
            base = 0x500 + index * 0x10
            out[f"spring_{index}_status"] = ram[base]
            out[f"spring_{index}_x"] = ram[base + 3]
            out[f"spring_{index}_y"] = ram[base + 5]
            out[f"spring_{index}_arc"] = ram[base + 0x0E]
        out["lift_timer"] = ram[0x2A7]
        out["spring_flag"] = ram[0x396]
    if screen == 2:
        out["belt_way"] = ram[0x2A6]
        out["belt_count"] = ram[0x2A5]
        out["middle_belt_way"] = ram[0x2A3]
        out["middle_belt_count"] = ram[0x2A2]
        for index in range(2):
            base = 0x280 + index * 8
            out[f"side_{index}_phase"] = ram[base]
            out[f"side_{index}_count"] = ram[base + 1]
            out[f"side_{index}_y"] = ram[base + 3]
        for index in range(6):
            base = 0x5A0 + index * 0x10
            out[f"pie_{index}_status"] = ram[base]
            out[f"pie_{index}_x"] = ram[base + 3]
            out[f"pie_{index}_y"] = ram[base + 5]
    return out


def sim_objects(state: dict) -> dict[str, int]:
    out: dict[str, int] = {}
    for index, barrel in enumerate(state.get("barrels", [])):
        out[f"barrel_{index}_status"] = int(barrel["status"])
        out[f"barrel_{index}_x"] = int(barrel["x"])
        out[f"barrel_{index}_y"] = int(barrel["y"])
    fireballs = state.get("fireballs", []) if state["screen"] != "barrels" else []
    for index, fire in enumerate(fireballs):
        out[f"fire_{index}_status"] = int(fire["status"])
        out[f"fire_{index}_x"] = int(fire["x"])
        out[f"fire_{index}_y"] = int(fire["y"])
        out[f"fire_{index}_way"] = int(fire["way"])
        out[f"fire_{index}_base"] = int(fire["base"])
        out[f"fire_{index}_wait"] = int(fire["wait"])
        out[f"fire_{index}_bob"] = int(fire["bob"])
        out[f"fire_{index}_climb"] = int(fire["climb"])
        out[f"fire_{index}_anim"] = int(fire["anim"])
        out[f"fire_{index}_frozen"] = int(fire["frozen"])
        out[f"fire_{index}_mark"] = int(fire["mark"])
        out[f"fire_{index}_ladder_top"] = int(bool(fire["ladder_top"]))
        out[f"fire_{index}_end"] = int(fire["end"])
    if state["screen"] == "rivets":
        out["rivets_left"] = int(state["rivets_left"])
        for index, present in enumerate(state["rivet_present"]):
            out[f"rivet_{index}"] = int(bool(present))
        for index, hammer in enumerate(state["hammers"]):
            out[f"hammer_{index}_there"] = int(bool(hammer["there"]))
            out[f"hammer_{index}_used"] = int(bool(hammer["used"]))
    if state["screen"] == "elevators":
        for index, lift in enumerate(state["lifts"]):
            out[f"lift_{index}_status"] = int(lift["status"])
            out[f"lift_{index}_x"] = int(lift["x"])
            out[f"lift_{index}_y"] = int(lift["y"])
        for index, spring in enumerate(state["springs"]):
            out[f"spring_{index}_status"] = int(spring["status"])
            out[f"spring_{index}_x"] = int(spring["x"])
            out[f"spring_{index}_y"] = int(spring["y"])
            out[f"spring_{index}_arc"] = int(spring["arc"])
        out["lift_timer"] = int(state["lift_timer"])
        out["spring_flag"] = int(state["spring_flag"])
    if state["screen"] == "conveyors":
        out["belt_way"] = int(state["belt_way"])
        out["belt_count"] = int(state["belt_count"])
        out["middle_belt_way"] = int(state["middle_belt_way"])
        out["middle_belt_count"] = int(state["middle_belt_count"])
        for index, ladder in enumerate(state["side_ladders"]):
            out[f"side_{index}_phase"] = int(ladder["phase"])
            out[f"side_{index}_count"] = int(ladder["count"])
            out[f"side_{index}_y"] = int(ladder["y"])
        for index, pie in enumerate(state["pies"]):
            out[f"pie_{index}_status"] = int(pie["status"])
            out[f"pie_{index}_x"] = int(pie["x"])
            out[f"pie_{index}_y"] = int(pie["y"])
    return out


def replay(trace_path: Path, barrel_path: Path, max_frames: int | None) -> dict:
    trace = np.load(trace_path)
    rows = trace["ram"]
    actions = trace["actions"]
    level = int(rows[0][0x229])
    screen_id = int(rows[0][0x227])
    pointer = int(rows[0][0x22A]) + 256 * int(rows[0][0x22B])
    position = screen_position(level, pointer)
    scene = with_tables(make_scene(screen_id, level, position, barrel_path))
    state = initial_state(scene, bytes(rows[0]))
    sim = killscreen_dkong_sim.PySim.from_json(json.dumps(scene), json.dumps(state))
    end = min(len(actions), len(rows) - 1)
    if max_frames is not None:
        end = min(end, max_frames)
    current_scene = (screen_id, level, position)
    first_divergence = None
    matches = 0
    compared = 0
    object_matches = 0
    object_compared = 0
    for row in range(end):
        ram = bytes(rows[row])
        next_ram = bytes(rows[row + 1])
        sim.set_rng(ram[0x18], ram[0x1A], ram[0x19])
        sim.step(int(actions[row]), 1)
        state = sim.state()
        screen_id = SCREEN_IDS[str(state["screen"])]
        level = int(state["level"])
        position = int(state["screen_position"])
        if (screen_id, level, position) != current_scene:
            scene = with_tables(make_scene(screen_id, level, position, barrel_path))
            sim.set_scene_json(json.dumps(scene))
            current_scene = (screen_id, level, position)
        expected = mame_generic(next_ram)
        actual = sim_generic(state)
        compared += 1
        diffs = {}
        for field, value in expected.items():
            if actual[field] == value:
                matches += 1
            else:
                diffs[field] = (value, actual[field])
        if expected["step"] in (11, 12):
            expected_obj = mame_objects(next_ram, expected["screen"])
            actual_obj = sim_objects(state)
            for field, value in expected_obj.items():
                object_compared += 1
                if actual_obj.get(field) == value:
                    object_matches += 1
                elif field not in diffs:
                    diffs[field] = (value, actual_obj.get(field))
        if diffs and first_divergence is None:
            first_divergence = {"row": row + 1, "diffs": diffs}
    return {
        "frames": compared,
        "matches": matches,
        "compared": compared * len(expected),
        "object_matches": object_matches,
        "object_compared": object_compared,
        "first_divergence": first_divergence,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True)
    parser.add_argument("--barrel-scene", default="data/sim/dkong/barrel_level1.json")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()
    report = replay(Path(args.trace), Path(args.barrel_scene), args.max_frames)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
