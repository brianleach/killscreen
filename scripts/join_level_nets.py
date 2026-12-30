"""Join two Pac-Man checkpoints into one that plays early levels with one net and later levels
with the other.

The result is loaded by `load_policy_adapter`, `eval_sim_learned.py` and
`eval_mame_learned.py` as a `level_split` checkpoint. It cannot be trained on or resumed, so
keep the two source checkpoints.

Usage: python scripts/join_level_nets.py --early chain.pt --late level21.pt --split-level 21 \
           --out checkpoints/pacman_chain.pt
"""

import argparse

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--early", required=True, help="checkpoint for levels below the split")
    parser.add_argument("--late", required=True, help="checkpoint for the split level and above")
    parser.add_argument("--split-level", type=int, default=21)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.split_level < 2:
        raise SystemExit("--split-level must be at least 2")
    early = torch.load(args.early, map_location="cpu", weights_only=True)
    late = torch.load(args.late, map_location="cpu", weights_only=True)
    for part in (early, late):
        if not {"model_state_dict", "meta"} <= set(part):
            raise SystemExit("both inputs must be ActorCritic checkpoints")
    emeta, lmeta = early["meta"], late["meta"]
    for key in ("obs_mode", "obs_shape", "frame_skip", "n_actions"):
        if emeta.get(key) != lmeta.get(key):
            raise SystemExit(
                f"checkpoints disagree on {key}: {emeta.get(key)!r} vs {lmeta.get(key)!r}"
            )
    meta = dict(lmeta) | {
        "policy_arch": "level_split",
        "split_level": int(args.split_level),
    }
    torch.save({"early": early, "late": late, "meta": meta}, args.out)
    print(f"saved {args.out} split at level {args.split_level}")


if __name__ == "__main__":
    main()
