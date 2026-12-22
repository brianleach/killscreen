"""Join a barrel-screen and a rivet-screen checkpoint into one that plays Donkey Kong's level 1.

The result works wherever a checkpoint does: load_checkpoint, eval_policy.py and gate.py.

Usage: python scripts/join_nets.py --barrels checkpoints/dkong_champion.pt \
           --rivets checkpoints/dkong_rivets/rivets_best.pt --out checkpoints/dkong_level1.pt
"""

import argparse

from killscreen.ppo import join_checkpoints


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--barrels", required=True)
    parser.add_argument("--rivets", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    join_checkpoints({"dkong": args.barrels, "rivets": args.rivets}, args.out)


if __name__ == "__main__":
    main()
