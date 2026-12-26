"""Join a barrel-screen and a rivet-screen checkpoint into one that plays Donkey Kong's level 1.
With --later-barrels, a third net plays the barrel screens from level 2 up. Its view must be
wider than that of --barrels. With --elevators, a net plays the elevator screens, and with
--conveyors as well, another the conveyor screens. With --later-rivets, a net of their own plays
the rivets from level 2 up. With --jr, nets for screens of Donkey Kong Jr. are joined instead.

load_checkpoint, eval_policy.py, gate.py, save_arrivals.py and `plan_games.py --policy` take
the result. It cannot be trained on, resumed or joined again, so keep the two nets it came from.

Usage: python scripts/join_nets.py --barrels checkpoints/ppo_dkong_route/step_5996544.pt \
           --rivets checkpoints/dkong_rivets/rivets_best.pt --out checkpoints/dkong_level1.pt
       python scripts/join_nets.py --jr jungle.pt chains.pt --out checkpoints/dkongjr_level1.pt
"""

import argparse

from killscreen.dkongjr_views import JR_SCREENS
from killscreen.features import BARREL_VIEWS
from killscreen.ppo import join_checkpoints, load_checkpoint


def jr_nets(paths: list[str]) -> dict[str, str]:
    """The nets by the view each plays from, in the order the env joins the views."""
    modes = [load_checkpoint(path)[1]["obs_mode"] for path in paths]
    nets = {mode: paths[modes.index(mode)] for mode in JR_SCREENS if mode in modes}
    if len(nets) < max(2, len(paths)):
        raise SystemExit(
            f"--jr needs nets for two or more of {', '.join(JR_SCREENS)}, not {', '.join(modes)}"
        )
    return nets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--barrels")
    parser.add_argument("--later-barrels", help="net for the barrel screens from level 2 up")
    parser.add_argument("--elevators", help="net for the elevator screens")
    parser.add_argument("--conveyors", help="net for the conveyor screens; needs --elevators")
    parser.add_argument("--rivets")
    parser.add_argument("--later-rivets", help="net for the rivets from level 2 up")
    parser.add_argument("--jr", nargs="+", help="nets for Donkey Kong Jr., one a screen")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.jr:
        if any(value for name, value in vars(args).items() if name not in ("jr", "out")):
            parser.error("--jr does not go with Donkey Kong's nets")
        join_checkpoints(jr_nets(args.jr), args.out)
        return
    if not (args.barrels and args.rivets):
        parser.error("give --barrels and --rivets, or --jr")
    nets, views = {}, list(BARREL_VIEWS)
    for flag, path in (("--barrels", args.barrels), ("--later-barrels", args.later_barrels)):
        if path is None:
            continue
        mode = load_checkpoint(path)[1]["obs_mode"]
        if mode not in views:
            raise SystemExit(f"{flag} plays from {mode}, not a barrel view")
        if any(views.index(mode) <= views.index(other) for other in nets):
            raise SystemExit(f"{flag} plays from {mode}, which is no wider than --barrels' view")
        nets[mode] = path
    if args.conveyors:
        if not args.elevators:
            raise SystemExit("--conveyors needs --elevators")
        nets["conveyors"] = args.conveyors
    if args.elevators:
        nets["elevators"] = args.elevators
    nets["rivets"] = args.rivets
    if args.later_rivets:
        nets["later_rivets"] = args.later_rivets
    join_checkpoints(nets, args.out)


if __name__ == "__main__":
    main()
