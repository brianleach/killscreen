"""Replay MAME input recordings and save training examples.

Writes <out>/<name>/{frames,ram,actions,states,keys,downscale}.npy for each recording, where
<name> is the recording's folder. Recordings are bring-your-own, like ROMs.

Usage: python scripts/import_recordings.py data/recordings/inp/*/game.inp --out data/examples
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from killscreen.recordings import read_recording


def convert(inp: Path, *, game: str, downscale: str, out: Path) -> str:
    rows = read_recording(game, inp, downscale=downscale)
    folder = out / inp.resolve().parent.name
    if not len(rows["actions"]):
        return f"{folder.name}: no game found, recording does not replay"
    folder.mkdir(parents=True, exist_ok=True)
    for name, values in rows.items():
        np.save(folder / f"{name}.npy", values)
    last = dict(zip(rows["keys"], rows["states"][-1], strict=True))
    counts = np.bincount(rows["actions"]).tolist()
    return (
        f"{folder.name}: {len(rows['actions'])} steps, level {last['level'] + 1}, "
        f"score {last['score']}, lives {last['lives']}, actions {counts}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("recordings", nargs="+", type=Path)
    parser.add_argument("--game", default="pacman")
    parser.add_argument("--downscale", default="area", choices=["area", "nearest"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    work = partial(convert, game=args.game, downscale=args.downscale, out=args.out)
    with ProcessPoolExecutor(args.workers) as pool:
        for line in pool.map(work, args.recordings):
            print(line, flush=True)


if __name__ == "__main__":
    main()
