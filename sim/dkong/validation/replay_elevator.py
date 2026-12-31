"""Replay a recorded MAME elevator-screen trace in the clean-room Donkey Kong simulator.

The trace and scene stay under gitignored `data/` or a temporary directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import killscreen_dkong_sim
import numpy as np

from killscreen.dkong_rom import with_tables

LEDGES = {
    "A0": (224, 21, 43),
    "A1": (184, 21, 43),
    "A2": (128, 21, 43),
    "C0": (200, 76, 107),
    "C1": (128, 68, 107),
    "R1": (224, 132, 163),
    "R2": (216, 164, 187),
    "R3": (208, 188, 211),
    "R4": (200, 212, 234),
    "R5": (176, 220, 234),
    "R6": (168, 196, 219),
    "R7": (136, 196, 234),
    "R8": (96, 220, 234),
    "R9": (104, 196, 219),
    "R10": (112, 172, 195),
    "B1": (120, 140, 171),
    "B2": (152, 148, 171),
    "B3": (160, 172, 195),
    "T": (80, 109, 187),
    "G": (48, 104, 151),
}
LADDERS = (
    (27, "A0", "A1"),
    (35, "A1", "A2"),
    (83, "C0", "C1"),
    (99, "C0", "C1"),
    (227, "R4", "R5"),
    (203, "R6", "R7"),
    (227, "R7", "R8"),
    (179, "R10", "T"),
    (155, "B2", "B1"),
    (147, "T", "G"),
)


def elevator_scene(level: int = 2) -> dict:
    platforms = [
        {"x0": low, "y0": y, "x1": high, "y1": y}
        for y, low, high in LEDGES.values()
    ]
    ladders = [
        {
            "x": x,
            "bottom_y": LEDGES[foot][0],
            "top_y": LEDGES[top][0],
            "broken": False,
        }
        for x, foot, top in LADDERS
    ]
    return {
        "name": f"dkong_elevator_level{level}",
        "screen": "elevators",
        "level": level,
        "screen_position": 0,
        "initial_lives": 3,
        "bonus_start_hundreds": 60 if level == 2 else 70 if level == 3 else 80,
        "world_left": 16,
        "world_right": 239,
        "world_top": 0,
        "world_bottom": 240,
        "spawn": {"x": 22, "y": 224},
        "platforms": platforms,
        "ladders": ladders,
        "items": [],
        "difficulty": min(level, 5),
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
        "blue_bonus": ram[0x2B2],
        "difficulty": ram[0x380],
        "difficulty_counter": ram[0x381],
        "fire_counter": ram[0x384],
        "mario_x": (ram[0x203] << 8) | ram[0x204],
        "mario_y": (ram[0x205] << 8) | ram[0x206],
        "mario_alive": int(ram[0x200] != 0),
        "mario_on_ladder": int(ram[0x215] != 0),
        "mario_on_lift": int(ram[0x398] != 0),
        "mario_jumping": int(ram[0x216] != 0),
        "mario_jump_frames": ram[0x214],
        "mario_past_apex": int(ram[0x21F] != 0),
        "mario_landing": ram[0x21E],
        "mario_fell": int(ram[0x220] != 0),
        "mario_vx": signed_be(ram, 0x210),
        "mario_launch": signed_be(ram, 0x212),
        "mario_walk_phase": ram[0x20F],
        "lift_timer": ram[0x2A7],
        "spring_flag": ram[0x396],
        "elevator_fall_pending": ram[0x221],
        "rng_random": ram[0x18],
        "step": ram[0x0A],
    }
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
    return out


def _step_code(state: dict) -> int:
    phase = state["phase"]
    if phase == "playing":
        return 12
    if phase == "screen_clear":
        return 22
    if phase == "game_over":
        return 0
    timer = int(state["death_timer"])
    if timer <= 295:
        return 13
    if timer == 296:
        return 14
    if timer == 297:
        return 8
    if timer >= 461:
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
        "blue_bonus": int(state["blue_bonus"]),
        "difficulty": int(state["difficulty"]),
        "difficulty_counter": int(state["difficulty_counter"]),
        "fire_counter": int(state["fire_counter"]),
        "mario_x": int(mario["x"]),
        "mario_y": int(mario["y"]),
        "mario_alive": int(bool(mario["alive"])),
        "mario_on_ladder": int(bool(mario["on_ladder"])),
        "mario_on_lift": int(bool(mario["on_lift"])),
        "mario_jumping": int(bool(mario["jumping"])),
        "mario_jump_frames": int(mario["jump_frames"]),
        "mario_past_apex": int(bool(mario["past_apex"])),
        "mario_landing": int(mario["landing"]),
        "mario_fell": int(bool(mario["fell"])),
        "mario_vx": int(mario["vx"]),
        "mario_launch": int(mario["launch"]),
        "mario_walk_phase": int(mario["walk_phase"]),
        "lift_timer": int(state["lift_timer"]),
        "spring_flag": int(state["spring_flag"]),
        "elevator_fall_pending": int(bool(state["elevator_fall_pending"])),
        "rng_random": int(state["rng"]["random"]),
        "step": _step_code(state),
    }
    for index, lift in enumerate(state["lifts"]):
        out[f"lift_{index}_status"] = int(lift["status"])
        out[f"lift_{index}_x"] = int(lift["x"])
        out[f"lift_{index}_y"] = int(lift["y"])
    for index, spring in enumerate(state["springs"]):
        out[f"spring_{index}_status"] = int(spring["status"])
        out[f"spring_{index}_x"] = int(spring["x"])
        out[f"spring_{index}_y"] = int(spring["y"])
        out[f"spring_{index}_arc"] = int(spring["arc"])
    for index, fire in enumerate(state["fireballs"]):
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
    base["blue_bonus"] = ram[0x2B2]
    base["difficulty"] = max(1, ram[0x380])
    base["difficulty_counter"] = ram[0x381]
    base["fire_counter"] = ram[0x384]
    base["rng"] = {
        "random": ram[0x18],
        "frame_clock": ram[0x1A],
        "idle_loops": ram[0x19],
    }
    base["phase"] = "playing"
    base["screen"] = "elevators"
    base["done"] = False
    base["lift_timer"] = ram[0x2A7]
    base["spring_flag"] = ram[0x396]
    base["spring_slot"] = 0
    base["elevator_fall_pending"] = bool(ram[0x221])
    lifts = []
    for index in range(6):
        o = 0x600 + index * 0x10
        lifts.append(
            {
                "status": ram[o],
                "x": ram[o + 3],
                "y": ram[o + 5],
            }
        )
    base["lifts"] = lifts
    springs = []
    for index in range(10):
        o = 0x500 + index * 0x10
        springs.append(
            {
                "status": ram[o],
                "x": ram[o + 3],
                "y": ram[o + 5],
                "arc": ram[o + 0x0E],
            }
        )
    base["springs"] = springs
    fireballs = []
    for index in range(5):
        o = 0x400 + index * 0x20
        fireballs.append(
            {
                "status": ram[o],
                "x": ram[o + 3],
                "y": ram[o + 5],
                "way": ram[o + 0x0D],
                "base": ram[o + 0x0F],
                "wait": ram[o + 0x16],
                "frozen": ram[o + 0x1C],
                "end": ram[o + 0x1F],
                "bob": ram[o + 0x13],
                "climb": ram[o + 0x14],
                "anim": ram[o + 0x15],
                "emerging": bool(ram[o + 0x18]),
                "emerge_step": 0,
                "mark": ram[o + 0x19],
                "ladder_top": bool(ram[o + 0x1D]),
            }
        )
    base["fireballs"] = fireballs
    return base


def replay_frame_trace(trace_path: Path, max_frames: int | None = None) -> dict:
    trace = np.load(trace_path)
    ram_rows = trace["ram"]
    actions = (
        trace["actions"]
        if "actions" in trace.files
        else np.zeros(len(ram_rows) - 1, np.uint8)
    )
    level = int(ram_rows[0][0x229])
    scene = with_tables(elevator_scene(level))
    scene_json = json.dumps(scene)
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
        spring_spawn = any(
            ram[0x500 + 16 * i] == 0 and next_ram[0x500 + 16 * i] != 0
            for i in range(10)
        )
        if spring_spawn:
            delta = (next_ram[0x18] - ram[0x18]) % 256
            fc = next_ram[0x1A]
            idle = next(
                (v for v in range(256) if (2 * (fc + v)) % 256 == delta),
                ram[0x19],
            )
        else:
            idle = (next_ram[0x18] - ram[0x18] - next_ram[0x1A]) % 256
        sim.set_rng(ram[0x18], ram[0x1A], idle)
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
