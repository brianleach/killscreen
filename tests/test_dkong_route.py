import importlib.util
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest

from killscreen import vec
from killscreen.dkong_route import (
    PLAYING,
    BarrelScreen,
    BarrelStarts,
    barrel_way,
    screen_reward,
    wild_speed,
    wild_way,
)

BOTTOM = {"mario_x": 100, "mario_y": 240, "mario_on_ladder": 0}
START = BOTTOM | {"mario_alive": 1, "step": PLAYING, "lives": 3, "screen": 1}


@pytest.mark.parametrize(
    ("before", "after", "reward"),
    [
        ({}, {"mario_x": 112}, 12 / 60),
        ({"mario_x": 112}, {}, -12 / 60),
        ({}, {"mario_x": 112, "mario_alive": 0}, 0),
        ({}, {"mario_x": 112, "step": 0x0D}, 0),
        ({"mario_x": 112, "mario_alive": 0}, {}, 0),
        ({"mario_alive": 0}, {"mario_x": 112, "lives": 2}, -5),
        ({}, {"mario_x": 112, "screen": 4}, 10),
        ({}, {"lives": 2, "screen": 4}, 10),
    ],
)
def test_a_step_is_paid_for_progress_a_lost_life_or_a_clear(before, after, reward):
    assert screen_reward(START | before, START | after) == pytest.approx(reward)


class _Env(gym.Env):
    observation_space = gym.spaces.Discrete(9)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, *states, terminated=False):
        self.states, self.terminated = list(states), terminated
        self.last_state = self.states.pop(0)

    def step(self, action):
        self.last_state = self.states.pop(0)
        return 7, 99.0, self.terminated, False, {"lives": 3}


def test_the_wrapper_replaces_the_reward_and_ends_when_the_screen_is_left():
    env = BarrelScreen(_Env(START, START | {"mario_x": 112}, START | {"screen": 4}))
    assert env.step(0) == (7, pytest.approx(12 / 60), False, False, {"lives": 3})
    assert env.step(0) == (7, 10.0, True, False, {"lives": 3})


def test_the_wrapper_still_ends_when_the_game_does():
    env = BarrelScreen(_Env(START, START | {"lives": 0}, terminated=True))
    assert env.step(0)[1:3] == (-5.0, True)


def test_a_vector_env_wraps_each_env(monkeypatch):
    made = []
    monkeypatch.setattr(
        vec, "KillscreenEnv", lambda game, **kw: made.append((game, kw)) or _Env({})
    )
    monkeypatch.setattr(vec.gym.vector, "AsyncVectorEnv", lambda fns: [fn() for fn in fns])
    envs = vec.make_vector_env("dkong", 2, wrapper=BarrelScreen, obs_mode="dkong")
    assert [type(env) for env in envs] == [BarrelScreen] * 2
    assert made == [("dkong", {"obs_mode": "dkong"})] * 2
    assert [type(env) for env in vec.make_vector_env("dkong", 1)] == [_Env]


@pytest.mark.parametrize(
    ("barrel", "way"),
    [
        # x, y, motion, foot, speed; the way to x 91 on girder 4, where barrels roll left.
        ((131, 111, 4, 0, 0), 40),
        ((71, 114, 4, 0, 0), None),
        ((100, 141, 2, 0, 0), None),
        ((186, 83, 2, 0, 0), 226 - 186 + 56 + 209 - 91),
        # Down the ladder at 107, to y 112: from there it rolls on.
        ((107, 92, 3, 112, 0), 20 + 16),
        # Off the right end: drifting out, and once it has landed.
        ((231, 90, 8, 0, 0), 6 / 0.375 + 237 - 91),
        ((229, 102, 8, 0, 255), 229 - 91),
    ],
)
def test_a_barrels_way_to_a_column(barrel, way):
    assert barrel_way(*barrel, 4, 91) == (way if way is None else pytest.approx(way))


def test_a_barrel_leaving_the_bottom_girder_has_nowhere_to_go():
    assert barrel_way(20, 245, 8, 0, 255, 0, 10) is None


FIRST = {"oil_lit": 0, "difficulty": 3, "mario_x": 100}


@pytest.mark.parametrize(
    ("level", "barrel", "girder", "frames", "x", "hits"),
    [
        # A logged first barrel of level 3 and one of level 2, as they leave Kong's girder.
        (3, (59, 79, 233 / 256, 0), 0, 164, 206, 4),
        (2, (59, 79, 177 / 256, 0), 0, 164, 170, 4),
        # The first of them later on: falling past girder 3, and about to land.
        (3, (99, 116, 233 / 256, 11), 0, 119, 206, 3),
        (3, (99, 116, 233 / 256, 11), 2, 54, 148, 1),
        (3, (198, 225, 233 / 256, 20), 0, 9, 206, 0),
    ],
)
def test_a_wild_barrels_way_to_a_girder(level, barrel, girder, frames, x, hits):
    way = wild_way(*barrel, girder, FIRST | {"level": level})
    assert way[:2] == (pytest.approx(frames, abs=7), pytest.approx(x, abs=4))
    assert way[2] == hits


def test_a_wild_barrel_still_in_kongs_hands_touches_his_girder_first():
    frames, _, hits = wild_way(59, 77, 0, 0, 5, FIRST | {"level": 3})
    assert (frames, hits) == (pytest.approx(10, abs=3), 0)


def test_a_wild_barrel_past_mario_or_off_the_screen_does_not_come():
    state = FIRST | {"level": 3}
    assert wild_way(100, 220, 0, 10, 1, state) is None
    assert wild_way(240, 180, 1.9, 5, 0, state) is None


def test_a_wild_barrel_falls_past_the_end_of_a_girder():
    # Girder 3 stops short of the right side, so the next hit is girder 2.
    assert wild_way(230, 106, 0, 0, 2, FIRST | {"level": 3})[2] == 0


@pytest.mark.parametrize(
    ("state", "speed"),
    [
        ({"oil_lit": 0, "level": 1}, 1 / 256),
        ({"oil_lit": 0, "level": 7}, 233 / 256),
        ({"difficulty": 2}, 0),
        ({"difficulty": 4}, 1.5),
        ({"difficulty": 3, "mario_x": 60}, -0.5),
        ({"difficulty": 5, "mario_x": 68}, -0.5),
    ],
)
def test_a_wild_barrels_speed_after_a_hit(state, speed):
    after = {"oil_lit": 1, "level": 3, "difficulty": 5, "mario_x": 150} | state
    assert wild_speed(100, after) == speed


class _Bridge:
    def __init__(self, folder):
        self.folder = folder

    def _state_path(self, name):
        return self.folder / f"{name}.sta"

    def save_state(self, name):
        self._state_path(name).write_text(name)


class _Saves(_Env):
    """Plays `games`, a list of states each, and notes which saved states were loaded."""

    start_delay_max_frames = 0

    def __init__(self, folder, *games):
        super().__init__(START)
        self.games, self.loaded, self.frames = list(games), [], []
        self._bridge = _Bridge(folder)

    def reset(self, *, seed=None, options=None):
        super(_Env, self).reset(seed=seed)
        name = self._bridge._state_path(options["state"]).read_text() if options else "power on"
        self.loaded.append(name)
        if options:
            self.frames.append(options["frames"])
        self.states = list(self.games.pop(0))
        self.last_state = self.states.pop(0)
        self.saved_start = int(bool(options))
        return 7, {"practice_start": self.saved_start}

    def step(self, action):
        obs, reward, over, truncated, info = super().step(action)
        return obs, reward, over, truncated, info | {"practice_start": self.saved_start}


DEAD = START | {"mario_alive": 0, "step": 0x0D}
SECOND = START | {"lives": 2}


@pytest.fixture
def starts(tmp_path, monkeypatch):
    """Builds the wrapper over an env that plays these games; whole games start at once."""
    (tmp_path / "starts").mkdir()
    (tmp_path / "state").mkdir()
    (tmp_path / "starts" / "a.sta").write_text("from the folder")
    monkeypatch.setattr(BarrelStarts, "BEGINNINGS", 0)

    def build(*games, start_prob=0.0, beginnings=None, levels=(1,)):
        if beginnings is not None:
            monkeypatch.setattr(BarrelStarts, "BEGINNINGS", beginnings)
        env = BarrelStarts(
            _Saves(tmp_path / "state", *games), tmp_path / "starts", start_prob, levels
        )
        env.reset(seed=1)
        return env

    return build


def test_a_lost_life_is_paid_at_once_and_the_wait_is_marked_idle(starts):
    env = starts([START, START | {"mario_x": 112}, DEAD, DEAD, DEAD | {"lives": 2}, SECOND, SECOND])
    seen = [env.step(2) for _ in range(6)]
    assert [reward for _, reward, *_ in seen] == [pytest.approx(12 / 60), -5, 0, 0, 0, 0]
    assert [info["idle"] for *_, info in seen] == [0, 1, 1, 1, 0, 0]
    assert [info["lives"] for *_, info in seen] == [3, 2, 2, 2, 2, 2]
    assert not any(over for _, _, over, *_ in seen)


def test_losing_the_last_life_ends_the_episode_at_once(starts):
    env = starts([START | {"lives": 1}, DEAD | {"lives": 1}])
    _, reward, over, _, info = env.step(2)
    assert (reward, over, info["lives"], info["cleared"]) == (-5.0, True, 0, 0)


def test_a_clear_is_paid_at_once_and_ends_the_episode(starts):
    env = starts([START, START | {"step": 0x16}])
    _, reward, over, _, info = env.step(2)
    assert (reward, over, info["lives"], info["cleared"]) == (10.0, True, 3, 1)


def test_a_saved_start_ends_with_its_life(starts):
    env = starts([START, DEAD], [START, DEAD], start_prob=1.0)
    assert env.step(2)[1:3] == (-5.0, False)
    assert env.reset()[1]["practice_start"] == 1
    assert env.step(2)[1:3] == (-5.0, True)
    assert env.unwrapped.loaded == ["power on", "from the folder"]
    assert env.unwrapped.frames == [1]


def test_a_saved_start_saves_no_starts_of_its_own(starts):
    env = starts([START, DEAD], [START] * 20 + [DEAD], start_prob=1.0)
    env.step(2)
    env.reset()
    for _ in range(20):
        env.step(2)
    assert env.own == 0


def test_states_saved_before_a_lost_life_become_starts(starts):
    # Steps 0, 5, ... 55 are saved and step 59 ends the life: 15 to 45 before are 15 to 40.
    env = starts([START] * 60 + [DEAD], *([[START]] * 30), start_prob=1.0)
    for _ in range(60):
        env.step(2)
    for _ in range(30):
        env.reset()
    (own,) = set(env.unwrapped.loaded) - {"power on", "from the folder"}
    assert own in {f"ring{slot}" for slot in range(3, 9)}
    assert "from the folder" in env.unwrapped.loaded


def test_a_start_is_never_from_the_life_before(starts):
    # The first life ends at step 19 and keeps the state of step 0. The second is too short.
    first = [START] * 20 + [DEAD, DEAD | {"lives": 2}]
    env = starts(first + [SECOND] * 10 + [DEAD | {"lives": 2}])
    for _ in range(32):
        env.step(2)
    assert env.own == 1


def test_a_start_is_never_from_the_game_before(starts):
    # The first game is cleared after 20 steps. The second loses its life too soon to keep a state.
    env = starts([START] * 20 + [START | {"step": 0x16}], [START] * 10 + [DEAD])
    for _ in range(20):
        env.step(2)
    env.reset(seed=2)
    for _ in range(10):
        env.step(2)
    assert env.own == 0


def test_the_wait_for_the_next_life_saves_no_states(starts):
    # The second life is too short to keep a state, and the wait before it is 15 to 45 steps back.
    wait = [DEAD] * 30 + [SECOND] * 5 + [DEAD | {"lives": 2}]
    env = starts([START] * 20 + wait)
    for _ in range(55):
        env.step(2)
    assert env.own == 1


def test_whole_games_start_from_saved_beginnings_after_the_first_ones(starts):
    env = starts(*([[START] * 3] * 22), beginnings=2)
    env.unwrapped.start_delay_max_frames = 30
    for _ in range(21):
        assert env.reset()[1]["practice_start"] == 0
        assert env.step(2)[4]["practice_start"] == 0
    assert env.unwrapped.loaded[:2] == ["power on"] * 2
    assert set(env.unwrapped.loaded[2:]) == {"begin0", "begin1"}
    waits = env.unwrapped.frames
    assert min(waits) >= 1 and max(waits) <= 31 and len(set(waits)) > 5


def test_beginnings_take_the_levels_by_turns(starts, monkeypatch):
    sent = []

    def start_at(env, level, screen):
        sent.append((env.loaded[-1], level, screen))
        return "level start", {"practice_start": 0}

    monkeypatch.setattr("killscreen.dkong_start.start_at", start_at)
    env = starts(*([[START] * 3] * 8), beginnings=5, levels=(1, 2, 5))
    for _ in range(7):
        env.reset()
    assert sent == [("power on", level, 1) for level in (2, 5, 2)]
    assert env.unwrapped.loaded[:5] == ["power on"] * 5
    assert "power on" not in env.unwrapped.loaded[5:]


def test_no_saved_starts_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="no .sta files"):
        BarrelStarts(_Env(START), tmp_path, 0.5, (1,))


@pytest.mark.parametrize("rivets", [False, True])
def test_save_dkong_starts_keeps_the_machine_at_each_lead_before_a_lost_life(
    tmp_path, monkeypatch, rivets
):
    pytest.importorskip("torch")
    path = Path(__file__).resolve().parents[1] / "scripts" / "save_dkong_starts.py"
    spec = importlib.util.spec_from_file_location("save_dkong_starts", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # A life of seven steps, one of three, and the clear.
    states = [START] * 7 + [DEAD, DEAD | {"lives": 2}] + [SECOND] * 3
    states += [DEAD | {"lives": 1}, START | {"lives": 1, "screen": 4}]
    if rivets:
        # The same lives on the rivets, after a life lost on the barrels, which keeps nothing.
        states = [state | {"screen": 5 - state["screen"]} for state in states]
        states = [START] * 4 + [DEAD, DEAD | {"lives": 2}] + states
        monkeypatch.setattr(
            module, "on_rivets", lambda s: s["screen"] == 4 and module.playing(s | {"screen": 1})
        )
    (tmp_path / "state").mkdir()

    class Env:
        np_random = SimpleNamespace(integers=lambda low, high: 3)

        def __init__(self, game, obs_mode):
            self.at = 0
            self._bridge = _Bridge(tmp_path / "state")
            self._bridge.save_state = lambda name: self._bridge._state_path(name).write_text(
                f"step {self.at}"
            )

        @property
        def last_state(self):
            return states[self.at]

        def reset(self, seed):
            return 0, {}

        def step(self, action):
            self.at += 1
            return 0, 0.0, False, False, {}

        def close(self):
            pass

    monkeypatch.setattr("killscreen.env.KillscreenEnv", Env)
    monkeypatch.setattr(
        "killscreen.ppo.load_checkpoint", lambda path, device: (None, {"obs_mode": "dkong"})
    )
    monkeypatch.setattr("killscreen.ppo.greedy_action", lambda model, obs: 2)
    written = module.play("net.pt", 7, tmp_path, (2, 4), rivets=rivets)
    # The third step of each life, then 2 and 4 steps before its last; the second life is too
    # short for the lead of 4.
    kept = {name: (tmp_path / name).read_text() for name in written}
    late = 6 * int(rivets)
    assert kept == {
        f"7_{step + late:04d}_{why}.sta": f"step {step + late}"
        for step, why in ((2, "any"), (4, "lost2"), (2, "lost4"), (11, "any"), (9, "lost2"))
        if not (rivets and why == "any")
    }
