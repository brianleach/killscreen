"""Replay a recorded MAME trace in the clean-room Donkey Kong simulator.

The trace and scene stay under gitignored `data/` or a temporary directory. This harness
converts recorded RAM into simulator state and reports per-field match counts and the first
divergence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import killscreen_dkong_sim
import numpy as np

from killscreen.dkong_rom import with_tables

FIELDS = [
    "score",
    "lives",
    "level",
    "bonus_start",
    "bonus_left",
    "oil_lit",
    "throw_wanted",
    "throwing",
    "next_barrel",
    "blue_bonus",
    "mario_x",
    "mario_y",
    "mario_alive",
    "mario_on_ladder",
    "mario_jumping",
    "mario_jump_frames",
    "mario_past_apex",
    "mario_landing",
    "mario_fell",
    "mario_vx",
    "mario_launch",
    "barrel_0_status",
    "barrel_0_wild",
    "barrel_0_motion",
    "barrel_0_x",
    "barrel_0_y",
    "barrel_0_speed",
    "barrel_0_launch",
    "barrel_0_air",
    "barrel_0_foot",
    "barrel_0_last_y",
    "barrel_1_status",
    "barrel_1_wild",
    "barrel_1_motion",
    "barrel_1_x",
    "barrel_1_y",
    "barrel_1_speed",
    "barrel_1_launch",
    "barrel_1_air",
    "barrel_1_foot",
    "barrel_1_last_y",
    "barrel_2_status",
    "barrel_2_wild",
    "barrel_2_motion",
    "barrel_2_x",
    "barrel_2_y",
    "barrel_2_speed",
    "barrel_2_launch",
    "barrel_2_air",
    "barrel_2_foot",
    "barrel_2_last_y",
    "barrel_3_status",
    "barrel_3_wild",
    "barrel_3_motion",
    "barrel_3_x",
    "barrel_3_y",
    "barrel_3_speed",
    "barrel_3_launch",
    "barrel_3_air",
    "barrel_3_foot",
    "barrel_3_last_y",
    "barrel_4_status",
    "barrel_4_wild",
    "barrel_4_motion",
    "barrel_4_x",
    "barrel_4_y",
    "barrel_4_speed",
    "barrel_4_launch",
    "barrel_4_air",
    "barrel_4_foot",
    "barrel_4_last_y",
    "barrel_5_status",
    "barrel_5_wild",
    "barrel_5_motion",
    "barrel_5_x",
    "barrel_5_y",
    "barrel_5_speed",
    "barrel_5_launch",
    "barrel_5_air",
    "barrel_5_foot",
    "barrel_5_last_y",
    "barrel_6_status",
    "barrel_6_wild",
    "barrel_6_motion",
    "barrel_6_x",
    "barrel_6_y",
    "barrel_6_speed",
    "barrel_6_launch",
    "barrel_6_air",
    "barrel_6_foot",
    "barrel_6_last_y",
    "barrel_7_status",
    "barrel_7_wild",
    "barrel_7_motion",
    "barrel_7_x",
    "barrel_7_y",
    "barrel_7_speed",
    "barrel_7_launch",
    "barrel_7_air",
    "barrel_7_foot",
    "barrel_7_last_y",
    "barrel_8_status",
    "barrel_8_wild",
    "barrel_8_motion",
    "barrel_8_x",
    "barrel_8_y",
    "barrel_8_speed",
    "barrel_8_launch",
    "barrel_8_air",
    "barrel_8_foot",
    "barrel_8_last_y",
    "barrel_9_status",
    "barrel_9_wild",
    "barrel_9_motion",
    "barrel_9_x",
    "barrel_9_y",
    "barrel_9_speed",
    "barrel_9_launch",
    "barrel_9_air",
    "barrel_9_foot",
    "barrel_9_last_y",
]


def decode_score(ram: bytes) -> int:
    value = 0
    for byte in reversed(ram[0xB2:0xB5]):
        value = value * 100 + (byte >> 4) * 10 + (byte & 0x0F)
    return value


def signed_be(ram: bytes, offset: int) -> int:
    return int.from_bytes(bytes(ram[offset : offset + 2]), "big", signed=True)


def mame_fields(ram: bytes) -> dict[str, int]:
    out: dict[str, int] = {
        "score": decode_score(ram),
        "lives": ram[0x228],
        "level": ram[0x229],
        "bonus_start": ram[0x2B0],
        "bonus_left": ram[0x2B1],
        "oil_lit": int(ram[0x348] != 0),
        "throw_wanted": int(ram[0x392] != 0),
        "throwing": int(ram[0x393] != 0),
        "next_barrel": ram[0x382],
        "blue_bonus": ram[0x2B2],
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
    }
    for index in range(10):
        base = 0x700 + index * 0x20
        sp = ram[base + 0x10]
        spp = ram[base + 0x11]
        speed = (sp if sp < 128 else sp - 256) * 256 + spp
        launch = signed_be(ram, base + 0x12)
        out[f"barrel_{index}_status"] = ram[base]
        out[f"barrel_{index}_wild"] = int(ram[base + 1] != 0)
        out[f"barrel_{index}_motion"] = ram[base + 2]
        out[f"barrel_{index}_x"] = (ram[base + 3] << 8) | ram[base + 4]
        out[f"barrel_{index}_y"] = (ram[base + 5] << 8) | ram[base + 6]
        out[f"barrel_{index}_speed"] = speed
        out[f"barrel_{index}_launch"] = launch
        out[f"barrel_{index}_air"] = ram[base + 0x14]
        out[f"barrel_{index}_foot"] = ram[base + 0x17]
        out[f"barrel_{index}_last_y"] = ram[base + 0x19]
    return out


def sim_fields(state: dict) -> dict[str, int]:
    mario = state["mario"]
    out: dict[str, int] = {
        "score": int(state["score"]),
        "lives": int(state["lives"]),
        "level": int(state["level"]),
        "bonus_start": int(state["bonus_start"]),
        "bonus_left": int(state["bonus_left"]),
        "oil_lit": int(bool(state["oil_lit"])),
        "throw_wanted": int(bool(state["throw_wanted"])),
        "throwing": int(bool(state["throwing"])),
        "next_barrel": int(state["next_barrel"]),
        "blue_bonus": int(state["blue_bonus"]),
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
    }
    for index, barrel in enumerate(state["barrels"]):
        out[f"barrel_{index}_status"] = int(barrel["status"])
        out[f"barrel_{index}_wild"] = int(bool(barrel["wild"]))
        out[f"barrel_{index}_motion"] = int(barrel["motion"])
        out[f"barrel_{index}_x"] = int(barrel["x"])
        out[f"barrel_{index}_y"] = int(barrel["y"])
        out[f"barrel_{index}_speed"] = int(barrel["speed"])
        out[f"barrel_{index}_launch"] = int(barrel["launch"])
        out[f"barrel_{index}_air"] = int(barrel["air"])
        out[f"barrel_{index}_foot"] = int(barrel["foot"])
        out[f"barrel_{index}_last_y"] = int(barrel["last_girder_y"])
    return out


def initial_state(scene: dict, trace_ram: np.ndarray, start_row: int = 0) -> dict:
    scene_json = json.dumps(scene)
    base = killscreen_dkong_sim.PySim(scene_json).state()
    ram = bytes(trace_ram[start_row])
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
    base["difficulty"] = max(1, ram[0x380])
    base["difficulty_counter"] = ram[0x381]
    base["fire_counter"] = ram[0x384]
    base["bonus_timeout_active"] = ram[0x386]
    base["bonus_timeout_timer"] = ram[0x387]
    base["screen_pointer"] = ram[0x22A] + 256 * ram[0x22B]
    base["height"] = ram[0x22E]
    base["rng"] = {
        "random": ram[0x18],
        "frame_clock": ram[0x1A],
        "idle_loops": ram[0x19],
    }
    base["oil_lit"] = ram[0x348] != 0
    base["throw_wanted"] = ram[0x392] != 0
    base["throwing"] = ram[0x393] != 0
    base["next_barrel"] = ram[0x382]
    base["blue_bonus"] = ram[0x2B2]
    base["latched_action"] = "Noop"
    base["collected"] = [False] * len(scene.get("items", []))
    base["extra_life_awarded"] = False
    base["death_timer"] = 0
    base["done"] = False
    base["phase"] = "playing"
    base["screen"] = "barrels"
    barrels = []
    for index in range(10):
        offset = 0x700 + index * 0x20
        status = ram[offset]
        sp = ram[offset + 0x10]
        spp = ram[offset + 0x11]
        speed = (sp if sp < 128 else sp - 256) * 256 + spp
        launch = signed_be(ram, offset + 0x12)
        motion = ram[offset + 2]
        stage = 0
        if motion & 8:
            if launch == -16:
                stage = 1
            elif launch == 104:
                stage = 2
            elif launch == 42:
                stage = 3
        elif status == 1 and ram[offset + 1] == 0 and motion == 0:
            if launch == 176:
                stage = 4
            elif launch == 52:
                stage = 5
        timer = 0
        throw_wild = bool(ram[0x382] & 1)
        if status == 2:
            release = start_row + 1
            while release < len(trace_ram) and trace_ram[release][offset] == 2:
                release += 1
            timer = max(1, release - start_row)
        barrels.append(
            {
                "status": status,
                "wild": ram[offset + 1] != 0,
                "motion": motion,
                "x": (ram[offset + 3] << 8) | ram[offset + 4],
                "y": (ram[offset + 5] << 8) | ram[offset + 6],
                "speed": speed,
                "launch": launch,
                "air": ram[offset + 0x14],
                "foot": ram[offset + 0x17],
                "last_girder_y": ram[offset + 0x19],
                "throw_timer": timer,
                "throw_wild": throw_wild,
                "bounce_stage": stage,
                "end_surface": 0,
            }
        )
    base["barrels"] = barrels
    return base


def replay(scene_path: Path, trace_path: Path, max_frames: int | None, start_row: int) -> dict:
    scene = with_tables(json.loads(scene_path.read_text()))
    trace = np.load(trace_path)
    ram_rows = trace["ram"]
    actions = trace["actions"]
    scene_json = json.dumps(scene)
    state = initial_state(scene, ram_rows, start_row)
    sim = killscreen_dkong_sim.PySim.from_json(scene_json, json.dumps(state))
    matches = dict.fromkeys(FIELDS, 0)
    compared = 0
    first_divergence = None
    end = len(actions) - start_row
    if max_frames is not None:
        end = min(end, max_frames)
    for step in range(end):
        row = start_row + step
        ram = bytes(ram_rows[row])
        # Inject the recorded RNG state before each frame.
        sim.set_rng(ram[0x18], ram[0x1A], ram[0x19])
        sim.step(int(actions[row]), 1)
        expected = mame_fields(bytes(ram_rows[row + 1]))
        actual = sim_fields(sim.state())
        compared += 1
        diffs = {}
        for field in FIELDS:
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
    return {
        "frames": compared,
        "matches": matches,
        "first_divergence": first_divergence,
        "rates": {field: matches[field] / compared for field in FIELDS},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    report = replay(
        Path(args.scene), Path(args.trace), args.max_frames, args.start_row
    )
    print(json.dumps({k: v for k, v in report.items() if k != "matches"}, indent=2))
    print("matches:")
    for field in FIELDS:
        print(f"  {field}: {report['matches'][field]}/{report['frames']}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
