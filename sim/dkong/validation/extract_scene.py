"""Build a runtime Donkey Kong barrel-screen scene from a live MAME session.

The output is functional geometry only and must stay under gitignored `data/` or a temporary
directory. No ROM, screenshot, save state, or real scene is committed.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np


def ensure_safe_output(path: Path) -> None:
    resolved = path.resolve()
    parts = resolved.parts
    if "data" not in parts and not str(resolved).startswith(tempfile.gettempdir()):
        raise SystemExit(f"refusing to write real scene outside data/ or a temp dir: {path}")


def rotate_upright(pixels: np.ndarray) -> np.ndarray:
    # DK's monitor is rotated 270 degrees in MAME; np.rot90 k=1 is the upright view.
    return np.rot90(np.asarray(pixels), k=1)


def detect_girder_color(img: np.ndarray) -> int:
    vals, counts = np.unique(img, return_counts=True)
    order = np.argsort(-counts)
    for index in order:
        value = int(vals[index])
        if (value & 0xFFFFFF) != 0:
            return value
    raise RuntimeError("no non-black color found in screenshot")


def pink_clusters(img: np.ndarray, color: int) -> list[list[tuple[int, int]]]:
    mask = img == color
    points: list[tuple[int, int]] = []
    for x in range(img.shape[1]):
        ys = np.where(mask[:, x])[0]
        if len(ys) == 0:
            continue
        starts = [int(ys[0])]
        for a, b in zip(ys, ys[1:], strict=False):
            if b != a + 1:
                starts.append(int(b))
        for y in starts:
            points.append((y, x))
    points.sort()
    clusters: list[list[tuple[int, int]]] = []
    for y, x in points:
        if not clusters or y - clusters[-1][-1][0] > 8:
            clusters.append([(y, x)])
        else:
            clusters[-1].append((y, x))
    return [
        cluster
        for cluster in clusters
        if max(x for _, x in cluster) - min(x for _, x in cluster) >= 60
    ]


def cluster_segments(cluster: list[tuple[int, int]]) -> list[dict[str, int]]:
    """Turn one girder cluster into flat surface segments in game coordinates."""
    by_x: dict[int, int] = {}
    for y, x in cluster:
        by_x[x] = min(by_x.get(x, 999), y)
    xs = sorted(by_x)
    # Split into contiguous x runs.
    runs: list[list[int]] = []
    for x in xs:
        if not runs or x != runs[-1][-1] + 1:
            runs.append([x])
        else:
            runs[-1].append(x)
    segments: list[dict[str, int]] = []
    for run in runs:
        if len(run) < 8:
            continue
        start = run[0]
        current_y = by_x[start]
        for x in run[1:] + [None]:
            if x is not None and by_x[x] == current_y:
                continue
            end = (x - 1) if x is not None else run[-1]
            if end - start >= 1:
                segments.append(
                    {
                        "x0": start + 16,
                        "y0": current_y - 8,
                        "x1": end + 16,
                        "y1": current_y - 8,
                    }
                )
            if x is not None:
                start = x
                current_y = by_x[x]
    return segments


def ladder_table(ram: bytes) -> list[tuple[int, int, int]]:
    xs = list(ram[0x300 : 0x300 + 21])
    y0 = list(ram[0x315 : 0x315 + 21])
    y1 = list(ram[0x32A : 0x32A + 21])
    return [(x, a, b) for x, a, b in zip(xs, y0, y1, strict=True) if x]


def ladder_broken(
    img: np.ndarray,
    x: int,
    table_y0: int,
    table_y1: int,
    platform_segments: list[dict[str, int]],
) -> bool:
    top_y = table_y0 - 8
    bottom_y = table_y1 - 8
    surfaces = [s["y0"] for s in platform_segments if s["x0"] <= x <= s["x1"]]
    if top_y not in surfaces or bottom_y not in surfaces:
        return True
    cx = x - 16
    colors = {
        0xFF14F3FF,
        0xFFFEFCFF,
        0xFFAC0507,
        0xFFE8070A,
        0xFF0403FF,
        0xFF0402DC,
    }
    cols = [c for c in (cx - 3, cx + 4) if 0 <= c < img.shape[1]]
    cov: list[bool] = []
    for y in range(table_y0, table_y1):
        cov.append(
            any(int(img[y, c]) in colors for c in cols)
            if 0 <= y < img.shape[0]
            else False
        )
    max_gap = 0
    cur = 0
    for hit in cov:
        if hit:
            max_gap = max(max_gap, cur)
            cur = 0
        else:
            cur += 1
    max_gap = max(max_gap, cur)
    coverage = sum(cov) / len(cov) if cov else 0.0
    return max_gap >= 12 or coverage < 0.6


def extend_girder(segments: list[dict[str, int]]) -> list[dict[str, int]]:
    if not segments:
        return []
    out = [dict(segment) for segment in segments]
    out.sort(key=lambda s: s["x0"])
    if out[0]["x0"] > 16:
        out.insert(
            0,
            {
                "x0": 16,
                "y0": out[0]["y0"] + 1,
                "x1": out[0]["x0"] - 1,
                "y1": out[0]["y0"] + 1,
            },
        )
    if out[-1]["x1"] < 239:
        out.append(
            {
                "x0": out[-1]["x1"] + 1,
                "y0": out[-1]["y1"] + 1,
                "x1": 239,
                "y1": out[-1]["y1"] + 1,
            }
        )
    return out


def extract(out_path: Path, seed: int) -> dict:
    from killscreen.dkong_rom import with_tables
    from killscreen.env import KillscreenEnv

    env = KillscreenEnv(
        "dkong",
        obs_mode="pixels+ram",
        frame_skip=4,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
    )
    env._range_read = (0x6000, 0xC00)
    try:
        env.reset(seed=seed)
        pixels = np.asarray(env._last_frame)
        ram = bytes(env.last_vram)
        state = env.last_state
    finally:
        env.close()

    img = rotate_upright(pixels)
    color = detect_girder_color(img)
    clusters = pink_clusters(img, color)
    cluster_list = [cluster_segments(cluster) for cluster in clusters]
    cluster_list = [segments for segments in cluster_list if segments]
    cluster_list.sort(key=lambda segs: -sum(s["y0"] for s in segs) / len(segs))
    if len(cluster_list) != 7:
        raise RuntimeError(f"expected 6 girders and a goal, found {len(cluster_list)} clusters")
    girder_art = cluster_list[:6]
    goal_segments = cluster_list[6]
    scene_platforms = [segment for segs in girder_art for segment in segs] + goal_segments
    barrel_girders = [{"segments": extend_girder(segs)} for segs in girder_art]

    ladders = []
    for x, table_y0, table_y1 in ladder_table(ram):
        ladders.append(
            {
                "x": x,
                "bottom_y": table_y1 - 8,
                "top_y": table_y0 - 8,
                "broken": ladder_broken(img, x, table_y0, table_y1, scene_platforms),
            }
        )
    goal_y = min(segment["y0"] for segment in goal_segments)
    scene = {
        "name": "dkong_barrel_level1",
        "screen": "barrels",
        "level": int(state["level"]),
        "screen_position": 0,
        "initial_lives": int(state["lives"]),
        "bonus_start_hundreds": int(state["bonus_start"]),
        "world_left": 16,
        "world_right": 239,
        "world_top": 0,
        "world_bottom": 240,
        "spawn": {"x": int(state["mario_x"]), "y": int(state["mario_y"])},
        "platforms": scene_platforms,
        "ladders": ladders,
        "items": [],
        "difficulty": int(state["difficulty"]),
        "fall_death_px": 15,
        "extra_life_score": 7000,
        "rng": {"random": 0, "frame_clock": 0, "idle_loops": 0},
        "barrel": {"girders": barrel_girders, "goal_y": int(goal_y)},
    }
    scene = with_tables(scene)
    ensure_safe_output(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scene, indent=2) + "\n")
    return scene


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    extract(Path(args.out), args.seed)


if __name__ == "__main__":
    main()
