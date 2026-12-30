"""Join several Pac-Man ActorCritic checkpoints into one that averages their action logits.

The result is loaded by `load_policy_adapter`, `eval_sim_learned.py` and
`eval_mame_learned.py` as an `ensemble` checkpoint. It cannot be trained on or resumed.

Usage: python scripts/join_ensemble.py a.pt b.pt c.pt --out checkpoints/ensemble.pt
"""

import argparse

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("members", nargs="+", help="ActorCritic checkpoints to average")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if len(args.members) < 2:
        raise SystemExit("give at least two member checkpoints")
    members = [torch.load(path, map_location="cpu", weights_only=True) for path in args.members]
    for part in members:
        if not {"model_state_dict", "meta"} <= set(part):
            raise SystemExit("every member must be an ActorCritic checkpoint")
    first = members[0]["meta"]
    for part in members[1:]:
        meta = part["meta"]
        for key in ("obs_mode", "obs_shape", "frame_skip", "n_actions"):
            if meta.get(key) != first.get(key):
                raise SystemExit(
                    f"members disagree on {key}: {first.get(key)!r} vs {meta.get(key)!r}"
                )
    out_meta = dict(first) | {
        "policy_arch": "ensemble",
        "ensemble_size": len(members),
    }
    torch.save({"members": members, "meta": out_meta}, args.out)
    print(f"saved {args.out} with {len(members)} members")


if __name__ == "__main__":
    main()
