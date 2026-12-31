"""What the simulator evaluators report of a scripted game. No board or simulator rules are used."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("killscreen_sim")
from killscreen import sim_env, sim_fullgame, sim_planner, sim_planner_rust  # noqa: E402


class _Game:
    """Plays the scripted (level, lives) pairs, one a step. Levels count from 0, as in RAM."""

    def __init__(self, script):
        self.script = script
        self.at = 0
        self._last_action = 0

    def __call__(self, *args, **kwargs):
        return self

    def _info(self):
        level, lives = self.script[self.at]
        return {"level": level, "level_display": level + 1, "lives": lives}

    def reset(self, *, seed):
        return None, self._info()

    def step(self, action):
        self.at += 1
        return None, 0.0, self.at == len(self.script) - 1, False, self._info()

    def close(self):
        pass


class _Planner:
    plans = route_hits = adaptive_plans = 0

    def __init__(self, *args, **kwargs):
        pass

    def choose(self, last_action):
        return 0


EXTRA_LIFE = [(20, 3), (20, 2), (20, 3), (21, 3)]


@pytest.mark.parametrize(
    "module, planner", [(sim_planner, "SimRoutePlanner"), (sim_planner_rust, "RustRoutePlanner")]
)
def test_an_extra_life_does_not_hide_a_lost_one(monkeypatch, module, planner):
    monkeypatch.setattr(sim_env, "SimPacmanEnv", _Game(EXTRA_LIFE))
    monkeypatch.setattr(module, planner, _Planner)
    result = module.evaluate_seed(1, board="", route_dir=None)
    assert result["cleared"]
    assert (result["lives_lost"], result["lives_left"]) == (1, 3)


def test_a_clear_with_a_life_lost_and_won_back_is_not_a_clean_one(monkeypatch):
    monkeypatch.setattr(sim_fullgame, "SimPacmanEnv", _Game(EXTRA_LIFE))
    monkeypatch.setattr(sim_fullgame, "_make_planner", _Planner)
    result = sim_fullgame.evaluate_level_seed(1, board="", route_dir="", level=21)
    assert result["cleared"] and result["lives_lost"] == 1
    assert not result["zero_death_clear"]


def test_a_chain_without_a_stop_level_reports_the_level_it_ended_on(monkeypatch):
    game = _Game([(19, 1), (20, 1), (20, 0)])
    monkeypatch.setattr(sim_fullgame, "SimPacmanEnv", game)
    result = sim_fullgame.run_multilevel_episode(
        1,
        board="",
        routes_root="",
        start_level=20,
        planner_factory=lambda *a, **k: SimpleNamespace(
            choose=lambda last: 0, plans=0, route_hits=0
        ),
    )
    levels = [(r["level"], r["cleared"], r["lives_lost"]) for r in result["levels"]]
    assert levels == [(20, True, 0), (21, False, 1)]
