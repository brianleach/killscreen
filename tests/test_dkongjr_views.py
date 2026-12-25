import os
from pathlib import Path

import numpy as np
import pytest
from test_dkongjr_chains_route import RIGHT, state_at

from killscreen import dkongjr_views
from killscreen.dkongjr_chains_route import CHAIN_X, LAST_PLACE, LOOK, MOVES, chains_reward
from killscreen.dkongjr_chains_view import (
    BIRDS_SEEN,
    CLOSED,
    PARTS,
    WAYS,
    ChainsView,
    chains_feature_count,
)
from killscreen.dkongjr_start import CHAINS, start_at
from killscreen.dkongjr_views import JR_SCREENS, JrScreen, JrViews, joined_modes
from killscreen.env import KillscreenEnv

FIXTURE = Path(__file__).parent / "fixtures" / "dkongjr_chains_view.npz"
IN_PLAY = {"bonus_left": 40}


def seen(state, last="noop"):
    """The view's parts by name."""
    values = ChainsView().observe(state | IN_PLAY, last)
    assert values.shape == (chains_feature_count(),) and values.dtype == np.float32
    parts, start = {}, 0
    for name, width in PARTS:
        parts[name], start = values[start : start + width], start + width
    return parts


def test_nothing_shows_while_junior_cannot_be_moved():
    for change in ({"screen": 2}, {"step": 13}, {"junior_alive": 0}, {"keys_left": 0}):
        assert not ChainsView().observe(state_at(91, 200) | IN_PLAY | change, "up").any()


def test_the_view_says_where_he_is_and_what_was_held():
    junior = seen(state_at(91, 200, faces=RIGHT), "up")["junior"]
    assert np.flatnonzero(junior[: LAST_PLACE + 1]).tolist() == [6]
    held = junior[LAST_PLACE + 5 :][: len(MOVES)]
    assert held.tolist() == [move == "up" for move in MOVES]
    on_floor = seen(state_at(91, 240, vine=0))
    assert not on_floor["junior"][: LAST_PLACE + 1].any() and not on_floor["ways"].any()


def test_a_key_that_is_home_is_gone():
    rows = seen(state_at(91, 200, home=(0,), block_3_y=126))["keys"].reshape(len(CHAIN_X), 2)
    assert rows[0].tolist() == [0, 0] and rows[7].tolist() == [1, 0]
    assert rows[2, 0] == 1 and rows[2, 1] == pytest.approx(90 / 125)


def test_the_route_counts_from_the_best_place():
    route = seen(state_at(103, 216, home=(0, 4, 5, 7)))["route"]
    extra = route[: LAST_PLACE - 1]
    assert np.flatnonzero(extra == 0).tolist() == [8 - 1]
    assert extra[17 - 1] == 1  # no key there
    assert route[LAST_PLACE + 2 :].tolist() == [move == "up" for move in MOVES]


def test_the_ways_show_when_an_enemy_meets_him():
    free = seen(state_at(91, 150))["ways"].reshape(2, len(WAYS))
    assert (free == 1).all()
    spare, bare = seen(state_at(91, 150, jaws=[(91, 125, 4)]))["ways"].reshape(2, len(WAYS))
    assert spare[WAYS.index(("up", 1))] < bare[WAYS.index(("up", 1))] < 1
    assert spare[WAYS.index(("down", 1))] == 1
    outer = seen(state_at(43, 150))["ways"].reshape(2, len(WAYS))
    assert [way for way, value in zip(WAYS, outer[0], strict=True) if value == CLOSED] == [
        ("left", n) for n in (1, 2, 3, 4)
    ]
    assert LOOK > 0 > CLOSED


def test_the_nearest_enemies_come_first():
    jaws = [(211, 64, 1), (91, 170, 8)]
    birds = {i: (200 - 10 * i, 66, 1) for i in range(BIRDS_SEEN + 1)}
    parts = seen(state_at(91, 150, jaws=jaws, birds=birds))
    first, second = parts["snapjaws"].reshape(-1, 9)[:2]
    assert first[1:].tolist() == pytest.approx([0, 0, 20 / 128, 20 / 24, 0, 0, 0, 1])
    assert second[5] == 1 and not parts["snapjaws"][18:].any()
    shown = parts["birds"].reshape(BIRDS_SEEN, 12)
    assert (shown[:, 0] == 1).all() and (np.diff(shown[:, 1]) > 0).all()
    # Bird 4 is the nearest; Junior is below the rows it may turn at.
    assert shown[0, 1] == pytest.approx((160 - 91) / 128) and shown[0, 11] < 0


def test_the_values_are_the_same_to_the_last_bit():
    """300 made-up states. Trained nets depend on the values, so a change here means training
    again."""
    saved = np.load(FIXTURE)
    keys, view = saved["keys"].tolist(), ChainsView()
    for row, numbers in enumerate(saved["states"].tolist()):
        state = dict(zip(keys, numbers, strict=True))
        now = view.observe(state, MOVES[saved["held"][row]])
        assert now.tobytes() == saved["values"][row].tobytes(), f"row {row}"


def test_the_critic_is_paid_for_the_way_done_the_clear_and_the_life():
    low, high = state_at(103, 200, home=(0, 4, 5, 7)), state_at(103, 170, home=(0, 4, 5, 7))
    reward, over = chains_reward(low | {"block_3_y": 184, "block_5_y": 184}, high)
    assert not over
    assert chains_reward(high, low)[0] == pytest.approx(-chains_reward(low, high)[0])
    assert chains_reward(low, low | {"junior_alive": 0}) == (-5, True)
    assert chains_reward(low, low | {"keys_left": 0}) == (10, True)
    assert chains_reward(low, low | {"keys_left": 0, "lives": 2}) == (-5, True)


class _Counting:
    def __init__(self):
        self.seen = 0

    def observe(self, state, last):
        self.seen += 1
        return np.array([self.seen, state["screen"]], dtype=np.float32)


@pytest.fixture
def two_screens(monkeypatch):
    screens = {
        f"jr_{n}": JrScreen(_Counting, 2, lambda s, n=n: s["screen"] == n, None) for n in (2, 3)
    }
    monkeypatch.setattr(dkongjr_views, "JR_SCREENS", screens)


def test_views_join_in_the_order_they_are_listed():
    assert joined_modes(["a", "b"]) == ("a", "b", "a+b")
    assert joined_modes(["a", "b", "c"])[3:] == ("a+b", "a+c", "b+c", "a+b+c")
    assert "jr_chains" in JR_SCREENS


def test_a_joined_view_gives_the_turn_to_the_screens_net(two_screens):
    views = JrViews("jr_2+jr_3")
    for screen, turn in ((2, 1), (3, 2), (4, 0)):
        both = views.observe({"screen": screen}, "noop")
        assert list(both) == ["jr_2", "jr_3", "turn"] and both["turn"].tolist() == [turn]
        assert views.space().contains(both)
    alone = JrViews("jr_3")
    assert alone.space().contains(alone.observe({"screen": 2}, "noop"))


def test_the_joined_nets_play_by_turn(two_screens, tmp_path):
    torch = pytest.importorskip("torch")
    from killscreen.ppo import (
        ActorCritic,
        PPOConfig,
        _space_from_meta,
        greedy_action,
        join_checkpoints,
        load_checkpoint,
        save_checkpoint,
    )

    paths = {}
    for i, name in enumerate(("jr_2", "jr_3")):
        meta = {"game": "dkongjr", "obs_mode": name, "obs_shape": [2], "n_actions": 8}
        meta |= {"frame_skip": 4}
        net = ActorCritic(_space_from_meta(meta), 8)
        with torch.no_grad():
            for weights in net.actor.parameters():
                weights.zero_()
            list(net.actor.parameters())[-1][i + 1] = 1  # always picks that action
        paths[name] = str(tmp_path / f"{name}.pt")
        save_checkpoint(paths[name], net, PPOConfig(), meta=meta)
    join_checkpoints(paths, str(tmp_path / "both.pt"))
    both, meta = load_checkpoint(str(tmp_path / "both.pt"))
    views = JrViews(meta["obs_mode"])
    picked = [greedy_action(both, views.observe({"screen": s}, "noop")) for s in (2, 3, 4)]
    assert picked == [1, 2, 0]


def test_the_view_needs_donkey_kong_jr():
    with pytest.raises(ValueError, match="junior_x"):
        KillscreenEnv("dkong", obs_mode="jr_chains")


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_the_env_shows_the_view_and_starts_it_anew_with_each_game():
    env = KillscreenEnv("dkongjr", obs_mode="jr_chains", sticky_action_prob=0)
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs) and not obs.any()
        before = env._jr_views
        obs, _ = start_at(env, 1, CHAINS)
        assert env._jr_views is not before and obs.any()
        obs = env.step(2)[0]
        assert np.array_equal(obs, ChainsView().observe(env.last_state, "right"))
    finally:
        env.close()
