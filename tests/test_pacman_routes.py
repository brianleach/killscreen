import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from killscreen.env import KillscreenEnv
from killscreen.pacman_start import start_at

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "pacman_routes", ROOT / "scripts" / "pacman_routes.py"
)
pacman_routes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pacman_routes)


def test_route_chunks_groups_runs_of_actions():
    route = np.array([0, 0, 1, 1, 1, 2, 0])
    assert pacman_routes.route_chunks(route) == [(0, 2), (1, 3), (2, 1), (0, 1)]


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
@pytest.mark.skipif(
    not (ROOT / "data" / "routes" / "L21.npy").exists(),
    reason="route files are kept under gitignored data/",
)
def test_the_level_21_route_clears_the_board_without_a_death():
    env = KillscreenEnv("pacman", obs_mode="maze", sticky_action_prob=0, start_delay_max_frames=0)
    try:
        env.reset(seed=0)
        start_at(env, 21)
        chunks = pacman_routes.route_chunks(np.load(ROOT / "data" / "routes" / "L21.npy"))
        assert pacman_routes.apply_route(env, chunks, 20, env.game.action_names())
        assert pacman_routes.live_at(env, 21)
        values, _, _ = env._bridge.step("noop", 0, reads=env._reads, pixels=False)
        state = env.game.decode_state(values)
        assert (state["level"], state["lives"], state["dots_eaten"]) == (21, 3, 0)
    finally:
        env.close()
