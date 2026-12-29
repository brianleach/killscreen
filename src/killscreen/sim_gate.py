"""Champion/candidate gate for Pac-Man simulator checkpoints.

Evaluates a candidate and the current champion on the same held-out simulator
seeds, writes a markdown gate report under ``reports/``, and optionally promotes
the candidate. The default seed source is the reserved ``selection`` block so
the final test block stays untouched.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from killscreen.sim_eval import (
    REPO_ROOT,
    block_seeds,
    check_seed_conflicts,
    evaluate,
    load_seed_manifest,
    parse_levels,
    parse_seeds,
)

DEFAULT_CHAMPION = REPO_ROOT / "checkpoints" / "pacman_sim_rl_champion.pt"
DEFAULT_REPORT_DIR = REPO_ROOT / "reports"


def resolve_gate_seeds(
    *,
    seeds: str | list[int] | None = None,
    seed_block: str = "selection",
    seed_count: int | None = 20,
    seed_manifest: str | Path | None = None,
    confirm_final_test: bool = False,
    allow_spent_seeds: bool = False,
) -> tuple[list[int], str | None]:
    manifest = load_seed_manifest(seed_manifest)
    if seeds is not None:
        resolved = parse_seeds(seeds) if isinstance(seeds, str) else [int(seed) for seed in seeds]
        check_seed_conflicts(
            resolved,
            manifest,
            allow_final=confirm_final_test,
            allow_spent=allow_spent_seeds,
        )
        return resolved, None
    resolved = block_seeds(
        seed_block,
        manifest,
        count=seed_count,
        allow_final=confirm_final_test,
    )
    check_seed_conflicts(
        resolved,
        manifest,
        allow_final=confirm_final_test,
        allow_spent=allow_spent_seeds,
    )
    return resolved, seed_block


def resolve_seeds(args: Any) -> tuple[list[int], str | None]:
    return resolve_gate_seeds(
        seeds=args.seeds,
        seed_block=args.seed_block,
        seed_count=args.seed_count,
        seed_manifest=args.seed_manifest,
        confirm_final_test=args.confirm_final_test,
        allow_spent_seeds=args.allow_spent_seeds,
    )


def compare_summaries(
    candidate: dict[str, Any], champion: dict[str, Any] | None
) -> tuple[bool, str]:
    """Promote on clears, then the best progress signal for that regime.

    When both policies clear nothing, dots and score measure progress better
    than lives lost because almost every non-clearing game loses all three
    starting lives, while an extra life at 10,000 points can make a better
    policy look worse by a fraction of a life. Once clears are on the board,
    fewer lives lost comes first, then dots and score. Steps are the final
    tie-breaker: fewer steps for clears, more steps for survival when no
    clears are present.
    """
    if champion is None:
        return True, "no champion yet"
    cand_cleared = float(candidate.get("cleared", 0.0))
    champ_cleared = float(champion.get("cleared", 0.0))
    if cand_cleared != champ_cleared:
        better = cand_cleared > champ_cleared
        word = "better" if better else "worse"
        return better, f"candidate {word} on cleared ({cand_cleared:.3f} vs {champ_cleared:.3f})"
    if cand_cleared == 0:
        metrics: tuple[tuple[str, bool], ...] = (
            ("mean_dots_eaten", True),
            ("mean_lives_lost", False),
            ("mean_score", True),
        )
    else:
        metrics = (
            ("mean_lives_lost", False),
            ("mean_dots_eaten", True),
            ("mean_score", True),
        )
    for key, higher_is_better in metrics:
        cand = float(candidate.get(key, 0.0))
        champ = float(champion.get(key, 0.0))
        if cand != champ:
            better = cand > champ if higher_is_better else cand < champ
            word = "better" if better else "worse"
            return better, f"candidate {word} on {key} ({cand:.3f} vs {champ:.3f})"
    cand_steps = float(candidate.get("mean_steps", 0.0))
    champ_steps = float(champion.get("mean_steps", 0.0))
    if cand_steps != champ_steps:
        cand_better = cand_steps < champ_steps if cand_cleared > 0 else cand_steps > champ_steps
        if cand_better:
            return True, f"candidate better on mean_steps ({cand_steps:.3f} vs {champ_steps:.3f})"
        return False, f"candidate worse on mean_steps ({cand_steps:.3f} vs {champ_steps:.3f})"
    return False, "tie on all gate metrics; champion kept"


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:.2f}" if isinstance(value, float) else str(value)
    return "-"


def gate_report(
    candidate_label: str,
    candidate: dict[str, Any],
    champion_label: str | None,
    champion: dict[str, Any] | None,
    promote: bool,
    reason: str,
    seeds: list[int],
    *,
    mode: str,
    sticky: float,
    delay: int,
    levels: list[int],
) -> str:
    lines = [
        "# Champion/candidate gate",
        "",
        f"- candidate: {candidate_label}",
        f"- champion: {champion_label or '(none)'}",
        f"- seeds: {len(seeds)} held-out episodes ({seeds[0]}..{seeds[-1]})",
        f"- levels: {','.join(str(level) for level in levels)}",
        f"- mode: {mode}",
        f"- sticky: {sticky}",
        f"- start delay max frames: {delay}",
        f"- date: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- verdict: {'PROMOTE candidate' if promote else 'KEEP champion'} ({reason})",
        "",
        "| metric | champion | candidate | delta |",
        "|---|---:|---:|---:|",
    ]
    for metric in (
        "cleared",
        "games",
        "clear_rate",
        "zero_death_clears",
        "mean_lives_lost",
        "mean_steps",
        "mean_score",
        "mean_dots_eaten",
        "mean_ghosts_eaten",
        "mean_sticky_overrides",
        "mean_missed_turn_candidates",
    ):
        cand = candidate.get(metric)
        champ = champion.get(metric) if champion else None
        cand_s = _fmt(cand)
        champ_s = _fmt(champ)
        delta_s = (
            f"{cand - champ:+.2f}"
            if isinstance(cand, (int, float))
            and not isinstance(cand, bool)
            and isinstance(champ, (int, float))
            and not isinstance(champ, bool)
            else "-"
        )
        lines.append(f"| {metric} | {champ_s} | {cand_s} | {delta_s} |")
    lines.append("")
    return "\n".join(lines)


def checkpoint_step(path: str | Path) -> int | None:
    stem = Path(path).stem
    if stem.startswith("step_"):
        suffix = stem[len("step_") :]
        if suffix.isdigit():
            return int(suffix)
    return None


def default_report_path(
    candidate: str | Path,
    *,
    run_name: str | None = None,
    report_dir: str | Path | None = None,
) -> Path:
    candidate_path = Path(candidate)
    run = run_name or candidate_path.parent.name
    step = checkpoint_step(candidate_path)
    suffix = f"step{step:07d}" if step is not None else candidate_path.stem
    root = Path(report_dir) if report_dir is not None else DEFAULT_REPORT_DIR
    return root / f"{run}_gate_{suffix}.md"


def evaluate_checkpoint(
    path: str | Path,
    *,
    board: str | Path | dict[str, Any],
    seeds: list[int],
    levels: list[int] | None = None,
    mode: str = "greedy",
    sticky: float = 0.25,
    delay: int = 30,
    max_steps: int = 30000,
    workers: int = 4,
    random_directions: Any = None,
    frame_skip: int | None = None,
    evaluate_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    fn = evaluate_fn or evaluate
    summary = dict(
        fn(
            path,
            board,
            levels,
            seeds,
            mode=mode,
            sticky=sticky,
            delay=delay,
            max_steps=max_steps,
            workers=workers,
            random_directions=random_directions,
            frame_skip=frame_skip,
        )
    )
    summary["label"] = str(path)
    return summary


def append_gate_log(path: str | Path, record: dict[str, Any]) -> Path:
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as f:
        f.write(json.dumps(record) + "\n")
    return log_path


def run_gate(
    candidate: str | Path,
    *,
    champion: str | Path | None = DEFAULT_CHAMPION,
    board: str | Path | dict[str, Any] = "data/sim/board_l21.json",
    random_directions: Any = None,
    levels: list[int] | str | None = None,
    seeds: str | list[int] | None = None,
    seed_block: str = "selection",
    seed_count: int | None = 20,
    seed_manifest: str | Path | None = None,
    confirm_final_test: bool = False,
    allow_spent_seeds: bool = False,
    mode: str = "greedy",
    sticky: float = 0.25,
    delay: int = 30,
    frame_skip: int | None = None,
    max_steps: int = 30000,
    workers: int = 4,
    report: str | Path | None = None,
    report_dir: str | Path | None = None,
    run_name: str | None = None,
    log: str | Path | None = None,
    promote: bool = False,
    evaluate_fn: Callable[..., dict[str, Any]] | None = None,
    print_output: bool = True,
) -> dict[str, Any]:
    candidate_path = Path(candidate)
    resolved_seeds, block_name = resolve_gate_seeds(
        seeds=seeds,
        seed_block=seed_block,
        seed_count=seed_count,
        seed_manifest=seed_manifest,
        confirm_final_test=confirm_final_test,
        allow_spent_seeds=allow_spent_seeds,
    )
    parsed_levels = parse_levels(levels) if isinstance(levels, str) else levels
    candidate_result = evaluate_checkpoint(
        candidate_path,
        board=board,
        seeds=resolved_seeds,
        levels=parsed_levels,
        mode=mode,
        sticky=sticky,
        delay=delay,
        max_steps=max_steps,
        workers=workers,
        random_directions=random_directions,
        frame_skip=frame_skip,
        evaluate_fn=evaluate_fn,
    )
    if parsed_levels is None:
        level_map = candidate_result.get("levels") or {}
        eval_levels = sorted({int(level) for level in level_map}) or [21]
    else:
        eval_levels = [int(level) for level in parsed_levels]
    champion_path = Path(champion) if champion is not None else None
    champion_result = None
    champion_label = None
    if champion_path is not None and champion_path.exists():
        champion_result = evaluate_checkpoint(
            champion_path,
            board=board,
            seeds=resolved_seeds,
            levels=eval_levels,
            mode=mode,
            sticky=sticky,
            delay=delay,
            max_steps=max_steps,
            workers=workers,
            random_directions=random_directions,
            frame_skip=frame_skip,
            evaluate_fn=evaluate_fn,
        )
        champion_label = str(champion_path)
    candidate_summary = candidate_result["summary"]
    champion_summary = champion_result["summary"] if champion_result else None
    promote_decision, reason = compare_summaries(candidate_summary, champion_summary)
    report_text = gate_report(
        str(candidate_path),
        candidate_summary,
        champion_label,
        champion_summary,
        promote_decision,
        reason,
        resolved_seeds,
        mode=mode,
        sticky=sticky,
        delay=delay,
        levels=eval_levels,
    )
    report_path = (
        Path(report)
        if report is not None
        else default_report_path(candidate_path, run_name=run_name, report_dir=report_dir)
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text)
    if print_output:
        print(report_text)
        print(f"report written: {report_path}")
    promoted = False
    if promote and promote_decision and champion_path is not None:
        champion_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(candidate_path, champion_path)
        promoted = True
        if print_output:
            print(f"promoted: {candidate_path} -> {champion_path}")
    record = {
        "type": "gate",
        "candidate": str(candidate_path),
        "champion": champion_label,
        "promote": promote_decision,
        "promoted": promoted,
        "reason": reason,
        "seeds": resolved_seeds,
        "seed_block": block_name,
        "levels": eval_levels,
        "mode": mode,
        "sticky": sticky,
        "delay": delay,
        "report": str(report_path),
        "candidate_summary": candidate_summary,
        "champion_summary": champion_summary,
    }
    if log is not None:
        append_gate_log(log, record)
    return {
        "candidate": str(candidate_path),
        "champion": champion_label,
        "promote": promote_decision,
        "promoted": promoted,
        "reason": reason,
        "report": str(report_path),
        "seeds": resolved_seeds,
        "seed_block": block_name,
        "levels": eval_levels,
        "candidate_summary": candidate_summary,
        "champion_summary": champion_summary,
        "record": record,
    }
