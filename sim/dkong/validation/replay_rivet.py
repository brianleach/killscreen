"""Replay a recorded MAME rivet-screen trace in the clean-room Donkey Kong simulator.

The trace and scene stay under gitignored `data/` or a temporary directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import killscreen_dkong_sim
import numpy as np

from killscreen.dkong_rom import with_tables

FLOOR_Y = (240, 200, 160, 120, 80)
FLOOR_X = ((21, 234), (21, 234), (28, 226), (36, 218), (44, 210))
LADDERS = ((27, 123, 227), (35, 91, 163, 219), (43, 123, 211), (51, 83, 171, 203), ())


def rivet_scene() -> dict:
    platforms = []
    for floor, (low, high) in enumerate(FLOOR_X):
        platforms.append({"x0": low, "y0": FLOOR_Y[floor], "x1": high, "y1": FLOOR_Y[floor]})
    ladders = []
    for floor in range(4):
        for x in LADDERS[floor]:
            ladders.append(
                {
                    "x": x,
                    "bottom_y": FLOOR_Y[floor],
                    "top_y": FLOOR_Y[floor + 1],
                    "broken": False,
                }
            )
    return {
        "name": "dkong_rivet_level1",
        "screen": "rivets",
        "level": 1,
        "screen_position": 0,
        "initial_lives": 3,
        "bonus_start_hundreds": 50,
        "world_left": 16,
        "world_right": 239,
        "world_top": 0,
        "world_bottom": 240,
        "spawn": {"x": 63, "y": 240},
        "platforms": platforms,
        "ladders": ladders,
        "items": [],
        "difficulty": 1,
        "fall_death_px": 15,
        "extra_life_score": 7000,
        "rng": {"random": 0, "frame_clock": 0, "idle_loops": 0},
    }


def decode_score(ram: bytes) -> int:
    value = 0
    for byte in reversed(ram[0xB2:0xB5]):
        value = value * 100 + (byte >> 4) * 10 + (byte & 0x0F)
    return value


def signed_be(ram: bytes, offset: int) -> int:
    return int.from_bytes(bytes(ram[offset : offset + 2]), "big", signed=True)


def mame_fields(ram: bytes) -> dict[str, int]:
    out = {
        "score": decode_score(ram),
        "lives": ram[0x228],
        "level": ram[0x229],
        "bonus_start": ram[0x2B0],
        "bonus_left": ram[0x2B1],
        "bonus_timer": ram[0x2B4],
        "difficulty": ram[0x380],
        "difficulty_counter": ram[0x381],
        "fire_counter": ram[0x384],
        "rivets_left": ram[0x290],
        "mario_x": (ram[0x203] << 8) | ram[0x204],
        "mario_y": (ram[0x205] << 8) | ram[0x206],
        "mario_alive": int(ram[0x200] != 0),
        "mario_on_ladder": int(ram[0x215] != 0),
        "mario_jumping": int(ram[0x216] != 0),
        "mario_jump_frames": ram[0x214],
        "mario_past_apex": int(ram[0x21F] != 0),
        "mario_landing": ram[0x21E],
        "mario_fell": int(ram[0x220] != 0),
        "mario_vx": signed_be(ram, 0x210),
        "mario_launch": signed_be(ram, 0x212),
        "mario_hammer": int(ram[0x217] != 0),
        "step": ram[0x0A],
    }
    for index in range(8):
        out[f"rivet_{index}"] = int(ram[0x292 + index] != 0)
    for index in range(2):
        base = 0x680 + index * 0x10
        out[f"hammer_{index}_there"] = int(ram[base] != 0)
        out[f"hammer_{index}_used"] = int(ram[base + 1] != 0)
        out[f"hammer_{index}_x"] = ram[base + 3]
        out[f"hammer_{index}_y"] = ram[base + 5]
    for index in range(5):
        base = 0x400 + index * 0x20
        out[f"fire_{index}_status"] = ram[base]
        out[f"fire_{index}_x"] = ram[base + 3]
        out[f"fire_{index}_y"] = ram[base + 5]
        out[f"fire_{index}_way"] = ram[base + 0x0D]
        out[f"fire_{index}_base"] = ram[base + 0x0F]
        out[f"fire_{index}_wait"] = ram[base + 0x16]
        out[f"fire_{index}_frozen"] = ram[base + 0x1C]
        out[f"fire_{index}_end"] = ram[base + 0x1F]
    return out


def _step_code(state: dict) -> int:
    phase = state["phase"]
    if phase == "playing":
        return 12
    if phase == "screen_clear":
        return 8
    if phase == "game_over":
        return 0
    timer = int(state["death_timer"])
    reset_frame = 460 if state["screen"] == "rivets" else 461
    if timer <= 295:
        return 13
    if timer == 296:
        return 14
    if timer == 297:
        return 8
    if timer >= reset_frame:
        return 11
    return 10


def sim_fields(state: dict) -> dict[str, int]:
    mario = state["mario"]
    out = {
        "score": int(state["score"]),
        "lives": int(state["lives"]),
        "level": int(state["level"]),
        "bonus_start": int(state["bonus_start"]),
        "bonus_left": int(state["bonus_left"]),
        "bonus_timer": int(state["bonus_timer"]),
        "difficulty": int(state["difficulty"]),
        "difficulty_counter": int(state["difficulty_counter"]),
        "fire_counter": int(state["fire_counter"]),
        "rivets_left": int(state["rivets_left"]),
        "mario_x": int(mario["x"]),
        "mario_y": int(mario["y"]),
        "mario_alive": int(bool(mario["alive"])),
        "mario_on_ladder": int(bool(mario["on_ladder"])),
        "mario_jumping": int(bool(mario["jumping"])),
        "mario_jump_frames": int(mario["jump_frames"]),
        "mario_past_apex": int(bool(mario["past_apex"])),
        "mario_landing": int(mario["landing"]),
        "mario_fell": int(bool(mario["fell"])),
        "mario_vx": int(mario["vx"]),
        "mario_launch": int(mario["launch"]),
        "mario_hammer": int(bool(mario["hammer"])),
        "step": _step_code(state),
    }
    for index, flag in enumerate(state["rivet_present"]):
        out[f"rivet_{index}"] = int(bool(flag))
    for index, hammer in enumerate(state["hammers"]):
        out[f"hammer_{index}_there"] = int(bool(hammer["there"]))
        out[f"hammer_{index}_used"] = int(bool(hammer["used"]))
        out[f"hammer_{index}_x"] = int(hammer["x"])
        out[f"hammer_{index}_y"] = int(hammer["y"])
    for index, fire in enumerate(state["fireballs"]):
        out[f"fire_{index}_status"] = int(fire["status"])
        out[f"fire_{index}_x"] = int(fire["x"])
        out[f"fire_{index}_y"] = int(fire["y"])
        out[f"fire_{index}_way"] = int(fire["way"])
        out[f"fire_{index}_base"] = int(fire["base"])
        out[f"fire_{index}_wait"] = int(fire["wait"])
        out[f"fire_{index}_frozen"] = int(fire["frozen"])
        out[f"fire_{index}_end"] = int(fire["end"])
    return out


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
            "jumping": ram[0x216] != 0,
            "jump_frames": ram[0x214],
            "past_apex": ram[0x21F] != 0,
            "fell": ram[0x220] != 0,
            "landing": ram[0x21E],
            "alive": ram[0x200] != 0,
            "hammer": ram[0x217] != 0,
            "jump_held": bool(ram[0x10] & 0x80),
            "walk_phase": ram[0x20F],
            "climb_phase": 0,
            "takeoff_y": ram[0x20E] << 8,
            "ladder_exit_boost": 0,
            "jump_scored": False,
        }
    )
    base["mario"] = mario
    base["score"] = decode_score(ram)
    base["lives"] = ram[0x228]
    base["level"] = ram[0x229]
    base["bonus_start"] = ram[0x2B0]
    base["bonus_left"] = ram[0x2B1]
    base["bonus_timer"] = ram[0x2B4]
    base["difficulty"] = max(1, ram[0x380])
    base["difficulty_counter"] = ram[0x381]
    base["fire_counter"] = ram[0x384]
    base["rng"] = {
        "random": ram[0x18],
        "frame_clock": ram[0x1A],
        "idle_loops": ram[0x19],
    }
    base["phase"] = "playing"
    base["screen"] = "rivets"
    base["done"] = False
    base["rivets_left"] = ram[0x290]
    base["rivet_present"] = [bool(ram[0x292 + i]) for i in range(8)]
    base["spawn_pending"] = False
    base["freeze_timer"] = 0
    base["hammer_timer"] = 0
    base["pending_rivet_score"] = 0
    base["active_hammer"] = None
    base["rivet_items"] = [True, True, True]
    fireballs = []
    for index in range(5):
        base_o = 0x400 + index * 0x20
        fireballs.append(
            {
                "status": ram[base_o],
                "x": ram[base_o + 3],
                "y": ram[base_o + 5],
                "way": ram[base_o + 0x0D],
                "base": ram[base_o + 0x0F],
                "wait": ram[base_o + 0x16],
                "frozen": ram[base_o + 0x1C],
                "end": ram[base_o + 0x1F],
                "bob": ram[base_o + 0x13],
                "climb": ram[base_o + 0x14],
                "anim": ram[base_o + 0x15],
            }
        )
    base["fireballs"] = fireballs
    hammers = []
    for index in range(2):
        base_o = 0x680 + index * 0x10
        hammers.append(
            {
                "there": ram[base_o] != 0,
                "used": ram[base_o + 1] != 0,
                "x": ram[base_o + 3],
                "y": ram[base_o + 5],
            }
        )
    base["hammers"] = hammers
    return base


def replay_frame_trace(trace_path: Path, max_frames: int | None = None) -> dict:
    scene = with_tables(rivet_scene())
    scene_json = json.dumps(scene)
    trace = np.load(trace_path)
    ram_rows = trace["ram"]
    actions = trace["actions"]
    state = initial_state(scene, bytes(ram_rows[0]))
    sim = killscreen_dkong_sim.PySim.from_json(scene_json, json.dumps(state))
    end = min(len(actions), len(ram_rows) - 1)
    if max_frames is not None:
        end = min(end, max_frames)
    first_divergence = None
    first_fire_div = None
    fields = list(mame_fields(bytes(ram_rows[0])).keys())
    matches = dict.fromkeys(fields, 0)
    for row in range(end):
        ram = bytes(ram_rows[row])
        next_ram = bytes(ram_rows[row + 1])
        idle_used = (next_ram[0x18] - ram[0x18] - next_ram[0x1A]) % 256
        sim.set_rng(ram[0x18], ram[0x1A], idle_used)
        sim.step(int(actions[row]), 1)
        expected = mame_fields(next_ram)
        actual = sim_fields(sim.state())
        diffs = {}
        for field in fields:
            if actual[field] == expected[field]:
                matches[field] += 1
            else:
                diffs[field] = (expected[field], actual[field])
        if diffs and first_divergence is None:
            first_divergence = {
                "row": row + 1,
                "action": int(actions[row]),
                "diffs": diffs,
            }
        if diffs and any(k.startswith("fire_") for k in diffs) and first_fire_div is None:
            first_fire_div = {
                "row": row + 1,
                "action": int(actions[row]),
                "diffs": {k: v for k, v in diffs.items() if k.startswith("fire_")},
            }
    return {
        "frames": end,
        "first_divergence": first_divergence,
        "first_fire_divergence": first_fire_div,
        "rates": {field: matches[field] / end for field in fields},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()
    report = replay_frame_trace(Path(args.trace), args.max_frames)
    print(json.dumps({k: v for k, v in report.items() if k != "rates"}, indent=2))
    print("rates below 1:")
    for field, rate in report["rates"].items():
        if rate < 1.0:
            print(f"  {field}: {rate:.4f}")


if __name__ == "__main__":
    main()
