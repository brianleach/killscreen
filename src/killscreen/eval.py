"""Evaluation helpers: episode runner, video recording, champion/candidate gate."""

from __future__ import annotations

import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from killscreen.dkong_route import playing
from killscreen.env import KillscreenEnv, resolve_game
from killscreen.frogger_route import cause_of_death
from killscreen.pacman_start import KILLSCREEN, PacmanStart
from killscreen.qbert_route import lives_lost_to

PolicyFn = Callable[[Any, dict], int]

GATE_METRICS = (
    "mean_highest_level",
    "mean_screens_cleared",
    "mean_score",
    "mean_dots_eaten",
    "mean_ghosts_eaten",
)


def random_policy(n_actions: int, seed: int = 0) -> PolicyFn:
    rng = np.random.default_rng(seed)

    def policy(obs: Any, info: dict) -> int:
        return int(rng.integers(n_actions))

    return policy


def checkpoint_policy(model: Any, device: str = "cuda") -> PolicyFn:
    from killscreen.ppo import greedy_action

    def policy(obs: Any, info: dict) -> int:
        return greedy_action(model, obs, device=device)

    return policy


def env_settings(meta: dict[str, Any]) -> dict[str, Any]:
    """The env a checkpoint was trained for, from its meta: what it sees and how long a step is."""
    names = ("obs_mode", "frame_skip", "until_ready", "stack_frames", "downscale")
    out = {name: meta[name] for name in names} | {"obs_size": tuple(meta["obs_size"])}
    if meta.get("start_level") is not None:
        out["start_level"] = meta["start_level"]
    return out


class _VideoWriter:
    def __init__(self, path: str, width: int, height: int, fps: int) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "23",
                str(self.path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def close(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        self.proc.wait()


def run_episode(
    env: KillscreenEnv,
    policy: PolicyFn,
    seed: int,
    *,
    max_steps: int = 10_000,
    stop_after_level: int | None = None,
    video_path: str | None = None,
) -> dict[str, Any]:
    """Play one game, to its end or until `stop_after_level` is cleared."""
    obs, info = env.reset(seed=seed)
    prev_dots = int(info["dots_eaten"] or 0)
    prev_ghosts = int(info["ghosts_eaten"] or 0)
    prev_level = int(info["level_display"] or 0)
    lives = info.get("lives")
    lives_by_level = {prev_level: int(lives) if lives is not None else None}
    prev_lives = lives
    lives_lost_by_level = {prev_level: 0}
    dots_by_level = {prev_level: 0}
    state = getattr(env, "last_state", None)
    start_y = state.get("mario_y") if isinstance(state, dict) else None
    prev_screen = state.get("screen") if isinstance(state, dict) else None
    max_height = 0
    ladder_steps = 0
    screens_cleared = 0
    first_screen_lives = None
    # Every (level, screen) in the order it was played, where the game has screens. Level 4 of
    # Donkey Kong shows its barrels twice, and they are in it twice.
    screens_played: list[str] = []
    frogger = isinstance(state, dict) and "frog_x" in state
    frogs_lost: list[list] = []
    qbert = isinstance(state, dict) and "qbert_row" in state
    lives_lost: list[list] = []
    rounds = env.game.rounds_per_level
    dying = 0
    dots_total = 0
    ghosts_total = 0
    levels_cleared = 0
    highest_level = prev_level
    ep_return = 0.0
    steps = 0
    terminated = False

    writer = None
    if video_path is not None:
        frame = env.render()
        writer = _VideoWriter(
            video_path, frame.shape[1], frame.shape[0], fps=max(1, 60 // env.frame_skip)
        )
        writer.write(frame)

    try:
        while steps < max_steps:
            action = policy(obs, info)
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            ep_return += reward
            dots = int(info["dots_eaten"] or 0)
            dots_delta = dots - prev_dots if dots >= prev_dots else dots
            dots_total += dots_delta
            prev_dots = dots
            ghosts = int(info["ghosts_eaten"] or 0)
            ghosts_total += ghosts - prev_ghosts if ghosts >= prev_ghosts else ghosts
            prev_ghosts = ghosts
            level = int(info["level_display"] or 0)
            levels_cleared += max(0, level - prev_level)
            highest_level = max(highest_level, level)
            lives = info.get("lives")
            if lives is not None:
                lives_lost_by_level[prev_level] += max(0, int(prev_lives) - int(lives))
                prev_lives = lives
            prev_level = level
            lives_lost_by_level.setdefault(level, 0)
            if level not in lives_by_level:
                lives_by_level[level] = int(lives) if lives is not None else None
                dots_by_level[level] = 0
            dots_by_level[level] = dots_by_level.get(level, 0) + dots_delta
            for state in env.step_states if frogger else ():
                if state["dying"] and not dying:
                    frogs_lost.append([state["level"], cause_of_death(state), steps])
                dying = state["dying"]
            if qbert:
                causes = lives_lost_to((state, *env.step_states))
                lives_lost += [[state["level"] + env.game.level_offset, c, steps] for c in causes]
            state = getattr(env, "last_state", None)
            if isinstance(state, dict):
                if start_y is not None and "mario_y" in state:
                    if state.get("mario_alive", 1) and not state.get("mario_jumping", 0):
                        max_height = max(max_height, start_y - state["mario_y"])
                    if state.get("mario_on_ladder", 0):
                        ladder_steps += 1
                if "screen" in state:
                    screen = state["screen"]
                    if prev_screen is not None and screen != prev_screen:
                        screens_cleared += 1
                        if screens_cleared == 1:
                            first_screen_lives = state["lives"]
                    prev_screen = screen
                    if "mario_alive" in state and playing(state):
                        at = f"{level}-{screen}"
                        if screens_played[-1:] != [at]:
                            screens_played.append(at)
            if writer is not None:
                writer.write(env.render())
            if terminated or truncated:
                break
            if stop_after_level is not None and level > stop_after_level * rounds:
                break
    finally:
        if writer is not None:
            writer.close()

    return {
        "seed": seed,
        "return": float(ep_return),
        "score": int(info["score"] or 0),
        "highest_level": highest_level,
        "levels_cleared": int(levels_cleared),
        "dots_eaten": int(dots_total),
        "ghosts_eaten": int(ghosts_total),
        "steps": steps,
        "terminated": bool(terminated),
        "lives_by_level": lives_by_level,
        "lives_lost_by_level": lives_lost_by_level,
        "dots_by_level": dots_by_level,
        "max_height": int(max_height),
        "ladder_steps": int(ladder_steps),
        "screens_cleared": int(screens_cleared),
        "first_screen_lives": first_screen_lives,
        "screens_played": screens_played,
        "frogs_lost": frogs_lost,
        "lives_lost": lives_lost,
        "lives_lost_total": int(sum(v for v in lives_lost_by_level.values() if v is not None)),
        "reached_killscreen": bool(highest_level >= KILLSCREEN),
        "rounds_per_level": rounds,
    }


def headline_metrics(episodes: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Level-1/level-2 outcomes. Lives are counted as those of the start less those lost on
    level 1, so an extra life won there does not hide a lost one. A game that started past
    level 1 adds to none of them."""
    reached = two_plus = clean = level2_clears = 0
    for episode in episodes:
        by_level = {int(k): v for k, v in (episode.get("lives_by_level") or {}).items()}
        rounds = episode.get("rounds_per_level", 1)
        if by_level and 1 not in by_level:
            continue
        if by_level.get(1 + rounds) is not None:
            reached += 1
            by_round = {int(k): v for k, v in episode["lives_lost_by_level"].items()}
            lost = sum(by_round[n] for n in range(1, rounds + 1))
            two_plus += by_level[1] - lost >= 2
            clean += lost == 0
        if episode.get("highest_level", 0) > 2 * rounds:
            level2_clears += 1
    return {
        "level1_clears": reached,
        "two_plus_lives": two_plus,
        "clean_level1": clean,
        "level2_clears": level2_clears,
    }


def first_screen_metrics(episodes: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Outcomes of a game's first screen, counting lives when it is cleared."""
    cleared = [e for e in episodes if e.get("first_screen_lives") is not None]
    return {
        "first_screen_clears": len(cleared),
        "first_screen_two_plus_lives": sum(e["first_screen_lives"] >= 2 for e in cleared),
        "first_screen_clean": sum(
            e["first_screen_lives"] >= next(iter(e["lives_by_level"].values())) for e in cleared
        ),
    }


def game_counts(episodes: Sequence[dict[str, Any]]) -> dict[str, int]:
    """The counts of `summarize` to which each game adds 0 or 1, whatever the other games do."""
    return (
        headline_metrics(episodes)
        | first_screen_metrics(episodes)
        | {"killscreen_reached": sum(bool(e.get("reached_killscreen")) for e in episodes)}
    )


def mark_games(count: str, games: str, played: int) -> int:
    """How many of `played` games must add to `count`, from the words of a --mark option."""
    if count not in (names := game_counts([])):
        raise ValueError(f"no count {count!r}: use one of {', '.join(names)}")
    if not 1 <= int(games) <= played:
        raise ValueError(f"{games} games cannot be asked of {played}")
    return int(games)


class Mark:
    """A count that `needed` of `games` games must reach. Workers share one through `misses`, a
    multiprocessing Value."""

    def __init__(self, count: str, needed: int, games: int, misses: Any) -> None:
        self.count, self.spare, self.misses = count, games - needed, misses

    def add(self, episode: dict[str, Any]) -> None:
        with self.misses.get_lock():
            self.misses.value += 1 - game_counts([episode])[self.count]

    def while_in_reach(self, items: Iterable) -> Iterator:
        for item in items:
            if self.misses.value > self.spare:
                return
            yield item


def screen_metrics(episodes: Sequence[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Games that reached and that cleared each "level-screen" of Donkey Kong. A level that shows
    a screen more than once counts it at its first clear. The last screen of a game was cleared
    if the level went up after it, as when the game was stopped there."""
    played = [e.get("screens_played", []) for e in episodes]
    cleared = [
        screens if screens and e["highest_level"] > int(screens[-1].split("-")[0]) else screens[:-1]
        for e, screens in zip(episodes, played, strict=True)
    ]
    names = sorted({name for screens in played for name in screens})
    return {
        "reached_by_screen": {name: sum(name in screens for screens in played) for name in names},
        "cleared_by_screen": {
            name: sum(name in screens for screens in cleared) for name in names
        },
    }


def summarize(episodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"episodes": list(episodes)}
    for key in (
        "return",
        "score",
        "highest_level",
        "levels_cleared",
        "dots_eaten",
        "ghosts_eaten",
        "steps",
    ):
        vals = np.array([e[key] for e in episodes], dtype=np.float64)
        out[f"mean_{key}"] = float(vals.mean())
        out[f"median_{key}"] = float(np.median(vals))
        out[f"min_{key}"] = float(vals.min())
        out[f"max_{key}"] = float(vals.max())
    out.update(game_counts(episodes))
    out.update(screen_metrics(episodes))
    rounds = episodes[0].get("rounds_per_level", 1)
    starts = [min((int(k) for k in (e.get("lives_by_level") or {})), default=1) for e in episodes]
    for name, size in (("level_clears", rounds), ("round_clears", 1)):
        counted = range(1, (int(out["max_highest_level"]) - 1) // size + 1)
        out[name] = {
            n: sum(
                e["highest_level"] > n * size and n >= start
                for e, start in zip(episodes, starts, strict=True)
            )
            for n in counted
        }
    out["rounds_per_level"] = rounds
    for name in ("frogs_lost", "lives_lost"):
        causes = Counter(cause for e in episodes for _, cause, _ in e.get(name, ()))
        out[name] = dict(causes.most_common())
    out["mean_level1_dots"] = float(
        np.mean(
            [
                {int(k): v for k, v in (e.get("dots_by_level") or {}).items()}.get(1, 0)
                for e in episodes
            ]
        )
    )
    out["mean_max_height"] = float(np.mean([e.get("max_height", 0) for e in episodes]))
    out["mean_ladder_steps"] = float(np.mean([e.get("ladder_steps", 0) for e in episodes]))
    out["episodes_with_ladder"] = int(sum(1 for e in episodes if e.get("ladder_steps", 0) > 0))
    out["mean_screens_cleared"] = float(np.mean([e.get("screens_cleared", 0) for e in episodes]))
    out["mean_lives_lost"] = float(np.mean([e.get("lives_lost_total", 0) for e in episodes]))
    return out


def recording_file(folder: Path, game: str, seed: int) -> Path:
    return folder / f"{resolve_game(game).name}_{seed}.inp"


def play_games(
    game: str,
    policy_factory: Callable[[int], PolicyFn],
    seeds: Sequence[int],
    *,
    obs_mode: str = "pixels",
    frame_skip: int = 4,
    until_ready: bool = False,
    stack_frames: int = 4,
    obs_size: tuple[int, int] = (84, 84),
    downscale: str = "area",
    sticky_action_prob: float = 0.0,
    start_delay_max_frames: int = 0,
    max_steps: int = 10_000,
    stop_after_level: int | None = None,
    start_level: int | None = None,
    video_path: str | None = None,
    video_seed: int | None = None,
    record_dir: Path | None = None,
    mark: Mark | None = None,
) -> list[dict[str, Any]]:
    """Play a policy on held-out seeds (deterministic by default) and return the episodes.

    video_path records one episode: video_seed, or the first seed if unset.
    record_dir gets a MAME input recording of every game, each played by its own MAME process.
    With start_level each game is played from a fresh board of that Pac-Man level instead.
    With a mark no game starts once it is out of reach, so the list may be short or empty.
    """
    if start_level is not None:
        if resolve_game(game).mame_set != "pacman":
            raise ValueError("start_level is for Pac-Man only")
        if record_dir is not None:
            raise ValueError("start_level cannot be recorded: the level jump is not in the file")
    in_reach = mark.while_in_reach if mark else iter
    if video_seed is None:
        video_seed = seeds[0]
    episodes = []
    for group in in_reach([seeds] if record_dir is None else [[seed] for seed in seeds]):
        recording = None if record_dir is None else recording_file(record_dir, game, group[0])
        env = KillscreenEnv(
            game,
            obs_mode=obs_mode,
            frame_skip=frame_skip,
            until_ready=until_ready,
            stack_frames=stack_frames,
            obs_size=obs_size,
            downscale=downscale,
            sticky_action_prob=sticky_action_prob,
            start_delay_max_frames=0 if start_level is not None else start_delay_max_frames,
            render_mode="rgb_array" if video_path is not None else None,
            record=recording,
        )
        if start_level is not None:
            env = PacmanStart(env, start_level, delay_max_frames=start_delay_max_frames)
        try:
            # A recording's MAME has started and is writing the file, so its game is played.
            for seed in group if recording else in_reach(group):
                episode = run_episode(
                    env,
                    policy_factory(seed),
                    seed,
                    max_steps=max_steps,
                    stop_after_level=stop_after_level,
                    video_path=video_path if seed == video_seed else None,
                )
                if recording is not None:
                    episode["recording"] = str(recording)
                episodes.append(episode)
                if mark:
                    mark.add(episode)
        finally:
            env.close()
    return episodes


def evaluate_policy(
    game: str, policy_factory: Callable[[int], PolicyFn], seeds: Sequence[int], **options: Any
) -> dict[str, Any]:
    """The summary of `play_games`, which takes the same options."""
    return summarize(play_games(game, policy_factory, seeds, **options))


def parse_seeds(spec: str) -> list[int]:
    """Parse '10000-10019' or '1,2,3' into a list of ints."""
    seeds: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    return seeds


def compare_summaries(
    candidate: dict[str, Any], champion: dict[str, Any] | None
) -> tuple[bool, str]:
    """Champion/candidate rule: candidate must strictly beat champion on the
    first metric in GATE_METRICS that differs. No champion means promote."""
    if champion is None:
        return True, "no champion yet"
    for metric in GATE_METRICS:
        cand = candidate[metric]
        champ = champion[metric]
        if cand > champ:
            return True, f"candidate better on {metric} ({cand:.3f} vs {champ:.3f})"
        if cand < champ:
            return False, f"candidate worse on {metric} ({cand:.3f} vs {champ:.3f})"
    return False, "tie on all gate metrics; champion kept"


def gate_report(
    candidate_label: str,
    candidate: dict[str, Any],
    champion_label: str | None,
    champion: dict[str, Any] | None,
    promote: bool,
    reason: str,
    seeds: Sequence[int],
) -> str:
    lines = [
        "# Champion/candidate gate",
        "",
        f"- candidate: {candidate_label}",
        f"- champion: {champion_label or '(none)'}",
        f"- seeds: {len(seeds)} held-out episodes ({seeds[0]}..{seeds[-1]})",
        f"- date: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- verdict: {'PROMOTE candidate' if promote else 'KEEP champion'} ({reason})",
        "",
        "| metric | champion | candidate | delta |",
        "|---|---:|---:|---:|",
    ]
    for metric in (
        "mean_highest_level",
        "mean_screens_cleared",
        "mean_score",
        "mean_dots_eaten",
        "mean_ghosts_eaten",
        "mean_levels_cleared",
        "mean_return",
        "mean_steps",
        "max_highest_level",
    ):
        cand = candidate.get(metric)
        champ = champion.get(metric) if champion else None
        cand_s = f"{cand:.2f}" if isinstance(cand, (int, float)) else "-"
        champ_s = f"{champ:.2f}" if isinstance(champ, (int, float)) else "-"
        delta_s = (
            f"{cand - champ:+.2f}"
            if isinstance(cand, (int, float)) and isinstance(champ, (int, float))
            else "-"
        )
        lines.append(f"| {metric} | {champ_s} | {cand_s} | {delta_s} |")
    lines.append("")
    return "\n".join(lines)
