"""Join a barrel-screen and a rivet-screen checkpoint into one that plays Donkey Kong's level 1.

load_checkpoint, eval_policy.py, gate.py, save_arrivals.py and `plan_games.py --policy` take
the result. It cannot be trained on, resumed or joined again, so keep the two nets it came from.

Usage: python scripts/join_nets.py --barrels checkpoints/ppo_dkong_route/step_5996544.pt \
           --rivets checkpoints/dkong_rivets/rivets_best.pt --out checkpoints/dkong_level1.pt
"""

import argparse

from killscreen.features import BARREL_VIEWS
from killscreen.ppo import join_checkpoints, load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--barrels", required=True)
    parser.add_argument("--rivets", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    barrel_mode = load_checkpoint(args.barrels)[1]["obs_mode"]
    if barrel_mode not in BARREL_VIEWS:
        raise SystemExit(f"--barrels plays from {barrel_mode}, not a barrel view")
    join_checkpoints({barrel_mode: args.barrels, "rivets": args.rivets}, args.out)


if __name__ == "__main__":
    main()
