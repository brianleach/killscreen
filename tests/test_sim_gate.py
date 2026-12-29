"""Tests for simulator checkpoint gate comparisons, reports and training hook."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from killscreen.sim_gate import (
    DEFAULT_CHAMPION,
    DEFAULT_REPORT_DIR,
    checkpoint_step,
    compare_summaries,
    default_report_path,
    gate_report,
    resolve_gate_seeds,
    run_gate,
)

HERE = Path(__file__).resolve().parents[1]


def _summary(**overrides):
    summary = {
        "cleared": 5,
        "games": 20,
        "clear_rate": 0.25,
        "zero_death_clears": 1,
        "mean_lives_lost": 1.5,
        "mean_steps": 800.0,
        "mean_score": 3000.0,
        "mean_dots_eaten": 120.0,
        "mean_ghosts_eaten": 1.0,
        "mean_sticky_overrides": 2.0,
        "mean_missed_turn_candidates": 0.5,
    }
    summary.update(overrides)
    return summary


def _script_module():
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location(
        "train_sim_rl", HERE / "scripts" / "train_sim_rl.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_compare_summaries_uses_clears_then_lives_then_steps() -> None:
    assert compare_summaries(_summary(), None) == (True, "no champion yet")
    promote, reason = compare_summaries(
        _summary(cleared=6), _summary(cleared=5, mean_lives_lost=0.0)
    )
    assert promote and "cleared" in reason
    promote, reason = compare_summaries(
        _summary(mean_lives_lost=1.0), _summary(mean_lives_lost=1.5)
    )
    assert promote and "mean_lives_lost" in reason
    promote, reason = compare_summaries(
        _summary(mean_steps=700.0), _summary(mean_steps=800.0)
    )
    assert promote and "mean_steps" in reason
    promote, reason = compare_summaries(
        _summary(cleared=0, mean_lives_lost=3.0, mean_steps=700.0),
        _summary(cleared=0, mean_lives_lost=3.0, mean_steps=600.0),
    )
    assert promote and "mean_steps" in reason
    promote, reason = compare_summaries(
        _summary(cleared=0, mean_lives_lost=3.0, mean_steps=500.0),
        _summary(cleared=0, mean_lives_lost=3.0, mean_steps=600.0),
    )
    assert not promote and "mean_steps" in reason
    promote, reason = compare_summaries(
        _summary(cleared=5, mean_lives_lost=1.5, mean_steps=600.0),
        _summary(cleared=5, mean_lives_lost=1.5, mean_steps=800.0),
    )
    assert promote and "mean_steps" in reason


def test_compare_summaries_prefers_dots_and_score_over_lives_when_no_clears() -> None:
    promote, reason = compare_summaries(
        _summary(
            cleared=0,
            mean_lives_lost=3.05,
            mean_dots_eaten=191.9,
            mean_score=3533.0,
            mean_steps=2023.0,
        ),
        _summary(
            cleared=0,
            mean_lives_lost=3.0,
            mean_dots_eaten=161.6,
            mean_score=1718.0,
            mean_steps=1694.0,
        ),
    )
    assert promote and "mean_dots_eaten" in reason
    promote, reason = compare_summaries(
        _summary(
            cleared=0,
            mean_lives_lost=3.0,
            mean_dots_eaten=160.0,
            mean_score=1700.0,
        ),
        _summary(
            cleared=0,
            mean_lives_lost=3.0,
            mean_dots_eaten=160.0,
            mean_score=1800.0,
        ),
    )
    assert not promote and "mean_score" in reason


def test_compare_summaries_prefers_dots_and_score_over_steps() -> None:
    promote, reason = compare_summaries(
        _summary(
            cleared=0,
            mean_lives_lost=3.0,
            mean_dots_eaten=160.0,
            mean_score=1700.0,
            mean_steps=700.0,
        ),
        _summary(
            cleared=0,
            mean_lives_lost=3.0,
            mean_dots_eaten=150.0,
            mean_score=1800.0,
            mean_steps=750.0,
        ),
    )
    assert promote and "mean_dots_eaten" in reason
    promote, reason = compare_summaries(
        _summary(
            cleared=0,
            mean_lives_lost=3.0,
            mean_dots_eaten=150.0,
            mean_score=1700.0,
            mean_steps=700.0,
        ),
        _summary(
            cleared=0,
            mean_lives_lost=3.0,
            mean_dots_eaten=150.0,
            mean_score=1800.0,
            mean_steps=750.0,
        ),
    )
    assert not promote and "mean_score" in reason
    promote, reason = compare_summaries(
        _summary(
            cleared=0,
            mean_lives_lost=3.0,
            mean_dots_eaten=150.0,
            mean_score=1800.0,
            mean_steps=700.0,
        ),
        _summary(
            cleared=0,
            mean_lives_lost=3.0,
            mean_dots_eaten=150.0,
            mean_score=1800.0,
            mean_steps=750.0,
        ),
    )
    assert not promote and "mean_steps" in reason


def test_gate_report_includes_candidate_champion_and_verdict() -> None:
    report = gate_report(
        "runs/run/step_0251904.pt",
        _summary(cleared=6),
        "checkpoints/champion.pt",
        _summary(cleared=5),
        True,
        "candidate better on cleared (6.000 vs 5.000)",
        [800100, 800101],
        mode="greedy",
        sticky=0.25,
        delay=30,
        levels=[21],
    )
    assert "# Champion/candidate gate" in report
    assert "runs/run/step_0251904.pt" in report
    assert "checkpoints/champion.pt" in report
    assert "PROMOTE candidate" in report
    assert "| cleared | 5 | 6 | +1.00 |" in report
    assert "| mean_lives_lost | 1.50 | 1.50 | +0.00 |" in report
    assert "| levels |" not in report
    assert "- levels: 21" in report
    assert "- sticky: 0.25" in report


def test_gate_helpers_resolve_default_seeds_and_report_paths(tmp_path: Path) -> None:
    seeds, block = resolve_gate_seeds()
    assert block == "selection"
    assert seeds == list(range(800100, 800120))
    explicit, explicit_block = resolve_gate_seeds(seeds="800100-800101")
    assert explicit == [800100, 800101]
    assert explicit_block is None
    assert checkpoint_step("runs/run/step_0251904.pt") == 251904
    assert checkpoint_step("runs/run/other.pt") is None
    path = default_report_path(
        "runs/run/step_0251904.pt", report_dir=tmp_path / "reports"
    )
    assert path == tmp_path / "reports" / "run_gate_step0251904.md"


def test_run_gate_writes_report_and_log_with_mocked_evaluate(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    candidate = run_dir / "step_0000016.pt"
    candidate.write_bytes(b"candidate")
    champion = tmp_path / "champion.pt"
    champion.write_bytes(b"champion")

    def fake_evaluate(path, board, levels, seeds, **kwargs):
        del board, levels, seeds, kwargs
        summary = _summary(cleared=6) if Path(path) == candidate else _summary(cleared=5)
        return {"summary": summary, "levels": {"21": summary}}

    log = tmp_path / "run" / "gate.jsonl"
    result = run_gate(
        candidate,
        champion=champion,
        board="unused",
        seeds=[800100, 800101],
        report_dir=tmp_path / "reports",
        run_name="run",
        log=log,
        promote=True,
        evaluate_fn=fake_evaluate,
        print_output=False,
    )
    report = tmp_path / "reports" / "run_gate_step0000016.md"
    assert report.exists()
    assert "PROMOTE candidate" in report.read_text()
    assert result["promote"] is True
    assert result["promoted"] is True
    assert champion.read_bytes() == candidate.read_bytes()
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["type"] == "gate"
    assert records[0]["promote"] is True
    assert records[0]["seeds"] == [800100, 800101]
    assert records[0]["report"] == str(report)


def test_train_sim_rl_gate_option_defaults_and_overrides(tmp_path: Path) -> None:
    module = _script_module()
    defaults = module.parser().parse_args(["--out-dir", str(tmp_path / "run")])
    assert defaults.gate is True
    assert defaults.gate_champion == DEFAULT_CHAMPION
    assert defaults.gate_seed_block == "selection"
    assert defaults.gate_seed_count == 20
    assert defaults.gate_workers == 4
    assert defaults.gate_report_dir == DEFAULT_REPORT_DIR
    assert defaults.gate_max_steps == 30000
    assert defaults.gate_mode == "greedy"
    assert defaults.gate_sticky == 0.25
    assert defaults.gate_delay == 30
    assert defaults.gate_log is None
    assert defaults.gate_run_name is None

    override = module.parser().parse_args(
        [
            "--out-dir",
            str(tmp_path / "run"),
            "--no-gate",
            "--gate-champion",
            str(tmp_path / "champion.pt"),
            "--gate-seed-block",
            "diagnostics",
            "--gate-seed-count",
            "3",
            "--gate-workers",
            "1",
            "--gate-report-dir",
            str(tmp_path / "reports"),
            "--gate-max-steps",
            "50",
            "--gate-mode",
            "sampled",
            "--gate-sticky",
            "0.1",
            "--gate-delay",
            "5",
            "--gate-log",
            str(tmp_path / "custom_gate.jsonl"),
            "--gate-run-name",
            "custom",
        ]
    )
    assert override.gate is False
    assert override.gate_champion == tmp_path / "champion.pt"
    assert override.gate_seed_block == "diagnostics"
    assert override.gate_seed_count == 3
    assert override.gate_workers == 1
    assert override.gate_report_dir == tmp_path / "reports"
    assert override.gate_max_steps == 50
    assert override.gate_mode == "sampled"
    assert override.gate_sticky == 0.1
    assert override.gate_delay == 5
    assert override.gate_log == tmp_path / "custom_gate.jsonl"
    assert override.gate_run_name == "custom"


def test_checkpoint_hook_writes_report_and_promotes_only_on_a_win(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import gymnasium as gym

    from killscreen.ppo_recurrent import RecurrentActorCritic, RecurrentPPOConfig

    module = _script_module()
    run_dir = tmp_path / "run"
    reports = tmp_path / "reports"
    champion = tmp_path / "checkpoints" / "champion.pt"
    args = module.parser().parse_args(
        [
            "--out-dir",
            str(run_dir),
            "--gate-champion",
            str(champion),
            "--gate-report-dir",
            str(reports),
            "--gate-seed-count",
            "1",
            "--gate-workers",
            "1",
        ]
    )
    model = RecurrentActorCritic(
        gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype="float32"),
        5,
        hidden_size=8,
        num_layers=1,
    )
    config = RecurrentPPOConfig(
        total_timesteps=32,
        num_steps=8,
        sequence_length=4,
        hidden_size=8,
        num_layers=1,
    )
    meta = {"game": "pacman"}

    def fake_evaluate(path, board, levels, seeds, **kwargs):
        del board, levels, seeds, kwargs
        name = Path(path).name
        if name == "step_0000016.pt":
            summary = _summary(cleared=2)
        elif name == "step_0000032.pt":
            summary = _summary(cleared=1)
        else:
            summary = _summary(cleared=2)
        return {"summary": summary, "levels": {"21": summary}}

    saved_steps: list[int] = []
    first = module.save_and_gate_checkpoint(
        16,
        model,
        config,
        out_dir=run_dir,
        meta=meta,
        args=args,
        saved_steps=saved_steps,
        evaluate_fn=fake_evaluate,
    )
    assert first is not None and first["promoted"] is True
    first_checkpoint = run_dir / "step_0000016.pt"
    assert saved_steps == [16]
    assert champion.read_bytes() == first_checkpoint.read_bytes()
    first_report = reports / "run_gate_step0000016.md"
    assert first_report.exists()
    assert "PROMOTE candidate" in first_report.read_text()
    log = run_dir / "gate.jsonl"
    assert len(log.read_text().splitlines()) == 1

    second = module.save_and_gate_checkpoint(
        32,
        model,
        config,
        out_dir=run_dir,
        meta=meta,
        args=args,
        saved_steps=saved_steps,
        evaluate_fn=fake_evaluate,
    )
    assert second is not None and second["promoted"] is False
    assert champion.read_bytes() == first_checkpoint.read_bytes()
    second_report = reports / "run_gate_step0000032.md"
    assert second_report.exists()
    assert "KEEP champion" in second_report.read_text()
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert [record["promote"] for record in records] == [True, False]

    no_gate_args = module.parser().parse_args(
        [
            "--out-dir",
            str(run_dir),
            "--gate-champion",
            str(champion),
            "--gate-report-dir",
            str(reports),
            "--no-gate",
        ]
    )

    def fail_evaluate(*args, **kwargs):
        raise AssertionError("gate evaluation must not run with --no-gate")

    skipped = module.save_and_gate_checkpoint(
        48,
        model,
        config,
        out_dir=run_dir,
        meta=meta,
        args=no_gate_args,
        saved_steps=saved_steps,
        evaluate_fn=fail_evaluate,
    )
    assert skipped is None
    assert saved_steps == [16, 32, 48]
    assert (run_dir / "step_0000048.pt").exists()
    assert not (reports / "run_gate_step0000048.md").exists()
