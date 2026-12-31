"""Record a screen of Donkey Kong Jr. with the move of its plain way as the label, for pretrain.py:
the jungle's rules_way, the chains' plain_walk (later_way from level 2 on) or the springboard's
spring_way.

Writes the folders of plan_games.py, one per seed: actions (what the plain way would do), held (what
the game was last given), scores (none), states and keys. A game starts at the screen on the
first level that has it and ends when it is cleared or the lives are out. For a while at a time
the moves can come from --policy, or be one random move held, so that the net learns the way out of
what its own mistakes lead to.

Usage: python scripts/record_plain.py --screen jr_chains --seeds 622000-622099 \
           --out data/jr_chains/plain --random-share 0.2
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from killscreen.dkongjr_chains_route import plain_walk
from killscreen.dkongjr_electric_rules import rules_way as electric_way
from killscreen.dkongjr_jungle_rules import rules_way
from killscreen.dkongjr_later_chains import later_way
from killscreen.dkongjr_spring_rules import spring_way
from killscreen.dkongjr_start import CHAINS, ELECTRIC, SPRINGBOARD, start_at
from killscreen.dkongjr_views import JR_SCREENS
from killscreen.dkongjr_vines import JUNGLE
from killscreen.env import KillscreenEnv
from killscreen.ppo import greedy_action, load_checkpoint

# Each with the first level that has it.
SCREENS = {
    "jr_jungle": (1, JUNGLE, rules_way),
    "jr_chains": (1, CHAINS, plain_walk),
    "jr_springboard": (2, SPRINGBOARD, spring_way),
    "jr_later_chains": (2, CHAINS, later_way),
    "jr_electric": (3, ELECTRIC, electric_way),
    "jr_springboard_later": (4, SPRINGBOARD, spring_way),
}
TURN = 12  # steps one player has the stick at most


def play(
    seed: int,
    *,
    view: str,
    out: Path,
    policy: Path | None,
    policy_share: float,
    random_share: float,
) -> dict:
    (level, screen, way), in_play, act = SCREENS[view], JR_SCREENS[view].in_play, None
    if policy:
        model, meta = load_checkpoint(str(policy))
        if meta["obs_mode"] != view:
            raise ValueError(f"{policy} plays from {meta['obs_mode']}, not {view}")
        act = partial(greedy_action, model)
    env = KillscreenEnv("dkongjr", obs_mode=view)
    names, keys = env.game.action_names(), env.game.state_keys()
    turns = np.random.default_rng([seed, 1])  # not the stream the env draws sticky actions from
    obs, _ = env.reset(seed=seed)
    if env.last_state["screen"] != screen:
        obs, _ = start_at(env, level, screen)
    states, actions, held = [env.last_state], [], []
    player, left, stray, over, cleared = "plain", 0, 0, False, False
    while not (over or cleared):
        state = states[-1]
        if not left:
            shares = [random_share, policy_share, 1 - random_share - policy_share]
            player = turns.choice(["random", "policy", "plain"], p=shares)
            left, stray = int(turns.integers(1, TURN + 1)), int(turns.integers(len(names)))
        left -= 1
        last = env._last_action
        wanted = names.index(way(state, names[last])) if in_play(state) else 0
        actions.append(wanted)
        held.append(last)
        move = {"random": stray, "plain": wanted}[player] if player != "policy" else act(obs)
        obs, _, over, _, info = env.step(move)
        states.append(env.last_state)
        cleared = env.last_state["screen"] != screen
    env.close()
    folder = out / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    rows = {
        "actions": np.array(actions, dtype=np.int64),
        "held": np.array(held, dtype=np.int64),
        "scores": np.full((len(actions), len(names)), np.nan, dtype=np.float32),
        "states": np.array([[s[k] for k in keys] for s in states], dtype=np.int64),
        "keys": np.array(keys),
    }
    for name, values in rows.items():
        np.save(folder / f"{name}.npy", values)
    return {"seed": seed, "steps": len(actions), "cleared": cleared, "lives": info["lives"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--screen", required=True, choices=list(SCREENS))
    parser.add_argument("--seeds", required=True, help="first-last")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--policy-share", type=float, default=0.0)
    parser.add_argument("--random-share", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if bool(args.policy) != (args.policy_share > 0):
        parser.error("--policy and --policy-share go together")
    first, last = map(int, args.seeds.split("-"))
    work = partial(
        play,
        view=args.screen,
        out=args.out,
        policy=args.policy,
        policy_share=args.policy_share,
        random_share=args.random_share,
    )
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        games = [pool.submit(work, seed) for seed in range(first, last + 1)]
        for done in as_completed(games):
            print(json.dumps(done.result()), flush=True)


if __name__ == "__main__":
    main()
