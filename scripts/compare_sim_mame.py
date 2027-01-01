"""Compare simulator and MAME evaluation JSON files per seed.

Simulator files are from scripts/eval_sim_levels.py (episodes have seed, level,
cleared, lives, steps); MAME files are from scripts/eval_policy.py (episodes have
seed, levels_cleared, lives_lost_total, steps).  Only seeds present in both files
are compared; per-seed clear and lives-lost differences are reported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    return list(data.get("episodes", []))


def compare(sim_path: Path, mame_path: Path, level: int | None = None) -> dict:
    sim_rows = _load(sim_path)
    if level is not None:
        sim_rows = [row for row in sim_rows if int(row.get("level", level)) == int(level)]
    mame_rows = _load(mame_path)
    sim_by_seed = {
        int(row["seed"]): {
            "cleared": int(row.get("cleared", 0)),
            "lives_lost": int(row.get("lives_lost", 3 - int(row.get("lives", 3)))),
            "steps": int(row.get("steps", 0)),
        }
        for row in sim_rows
    }
    mame_by_seed = {
        int(row["seed"]): {
            "cleared": int(row.get("levels_cleared", 0)) > 0,
            "lives_lost": int(
                row.get(
                    "lives_lost_total",
                    3 - int((row.get("lives_by_level") or {}).get(str(level), 3)),
                )
            ),
            "steps": int(row.get("steps", 0)),
        }
        for row in mame_rows
    }
    common = sorted(set(sim_by_seed) & set(mame_by_seed))
    pairs = []
    for seed in common:
        sim_row, mame_row = sim_by_seed[seed], mame_by_seed[seed]
        pairs.append(
            {
                "seed": seed,
                "sim_cleared": bool(sim_row["cleared"]),
                "mame_cleared": bool(mame_row["cleared"]),
                "sim_lives_lost": sim_row["lives_lost"],
                "mame_lives_lost": mame_row["lives_lost"],
                "sim_steps": sim_row["steps"],
                "mame_steps": mame_row["steps"],
                "clear_match": bool(sim_row["cleared"]) == bool(mame_row["cleared"]),
                "lives_match": sim_row["lives_lost"] == mame_row["lives_lost"],
            }
        )

    def aggregate(rows: dict[int, dict], seeds: list[int]) -> dict:
        chosen = [rows[seed] for seed in seeds]
        return {
            "games": len(chosen),
            "cleared": sum(int(row["cleared"]) for row in chosen),
            "mean_lives_lost": sum(row["lives_lost"] for row in chosen) / max(1, len(chosen)),
            "mean_steps": sum(row["steps"] for row in chosen) / max(1, len(chosen)),
        }

    return {
        "sim": str(sim_path),
        "mame": str(mame_path),
        "level": level,
        "sim_all": aggregate(sim_by_seed, sorted(sim_by_seed)),
        "mame_all": aggregate(mame_by_seed, sorted(mame_by_seed)),
        "sim_common": aggregate(sim_by_seed, common),
        "mame_common": aggregate(mame_by_seed, common),
        "clear_matches": sum(int(row["clear_match"]) for row in pairs),
        "lives_matches": sum(int(row["lives_match"]) for row in pairs),
        "pairs": pairs,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--mame", type=Path, required=True)
    parser.add_argument("--level", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    summary = compare(args.sim, args.mame, args.level)
    if not args.quiet:
        print(json.dumps(summary, indent=2), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
