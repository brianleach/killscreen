import pickle
import runpy
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from killscreen.ppo import (  # noqa: E402
    ActorCritic,
    HybridActorCritic,
    PPOConfig,
    ResidualActorCritic,
    compute_gae,
    greedy_action,
    join_checkpoints,
    load_checkpoint,
    save_checkpoint,
    train,
)


def _spaces(mode: str):
    pixels = gym.spaces.Box(0, 255, shape=(4, 84, 84), dtype=np.uint8)
    if mode == "pixels":
        return pixels
    if mode == "maze":
        return gym.spaces.Box(-np.inf, np.inf, shape=(20,), dtype=np.float32)
    return gym.spaces.Dict(
        {"pixels": pixels, "ram": gym.spaces.Box(0.0, 1.0, shape=(12,), dtype=np.float32)}
    )


def _obs(mode: str, batch: int = 2):
    pixels = np.random.randint(0, 256, (batch, 4, 84, 84), dtype=np.uint8)
    if mode == "pixels":
        return pixels
    if mode == "maze":
        return np.random.rand(batch, 20).astype(np.float32)
    return {"pixels": pixels, "ram": np.random.rand(batch, 12).astype(np.float32)}


def _single(obs):
    if isinstance(obs, dict):
        return {k: v[0] for k, v in obs.items()}
    return obs[0]


def _to_torch(obs):
    if isinstance(obs, dict):
        return {k: torch.as_tensor(v) for k, v in obs.items()}
    return torch.as_tensor(obs)


def test_actor_critic_shapes_all_obs_modes():
    for mode in ("pixels", "pixels+ram", "maze"):
        model = ActorCritic(_spaces(mode), 5)
        obs = _to_torch(_obs(mode))
        action, logprob, entropy, value = model.get_action_and_value(
            obs, torch.zeros(2, dtype=torch.long)
        )
        assert action.shape == (2,)
        assert logprob.shape == (2,)
        assert entropy.shape == (2,)
        assert value.shape == (2,)


def test_residual_and_hybrid_encoders_round_trip(tmp_path):
    space = gym.spaces.Box(-np.inf, np.inf, shape=(3772,), dtype=np.float32)
    obs = torch.rand(2, 3772)
    vector_space = gym.spaces.Box(-np.inf, np.inf, shape=(300,), dtype=np.float32)
    residual = ResidualActorCritic(vector_space, 5)
    _, _, _, value = residual.get_action_and_value(
        torch.rand(2, 300), torch.zeros(2, dtype=torch.long)
    )
    assert value.shape == (2,)
    hybrid = HybridActorCritic(space, 5, vector_dim=300, spatial_shape=(4, 31, 28))
    _, _, _, value = hybrid.get_action_and_value(obs, torch.zeros(2, dtype=torch.long))
    assert value.shape == (2,)
    meta = {
        "game": "pacman",
        "obs_mode": "maze_turns_actions_history_buffer_grid",
        "encoder": "hybrid",
        "frame_skip": 4,
        "until_ready": False,
        "stack_frames": 4,
        "obs_size": [84, 84],
        "downscale": "area",
        "obs_shape": [3772],
        "ram_dim": 0,
        "n_actions": 5,
        "vector_dim": 300,
        "spatial_shape": [4, 31, 28],
    }
    path = tmp_path / "hybrid.pt"
    save_checkpoint(str(path), hybrid, PPOConfig(), meta=meta)
    loaded, loaded_meta = load_checkpoint(str(path))
    assert isinstance(loaded, HybridActorCritic)
    assert loaded_meta["encoder"] == "hybrid"


def test_checkpoint_round_trip_and_greedy_action(tmp_path):
    for mode in ("pixels", "pixels+ram", "maze"):
        model = ActorCritic(_spaces(mode), 5)
        meta = {
            "game": "pacman",
            "obs_mode": mode,
            "frame_skip": 5,
            "until_ready": True,
            "stack_frames": 4,
            "obs_size": [84, 84],
            "downscale": "area",
            "obs_shape": [20] if mode == "maze" else [4, 84, 84],
            "ram_dim": 12 if mode == "pixels+ram" else 0,
            "n_actions": 5,
        }
        path = tmp_path / f"ckpt_{mode.replace('+', '_')}.pt"
        save_checkpoint(str(path), model, PPOConfig(), meta=meta)
        loaded, loaded_meta = load_checkpoint(str(path), device="cpu")
        assert loaded_meta == meta
        del meta["downscale"], meta["until_ready"]
        save_checkpoint(str(path), model, PPOConfig(), meta=meta)
        old = load_checkpoint(str(path))[1]
        assert (old["downscale"], old["until_ready"]) == ("nearest", False)
        action = greedy_action(loaded, _single(_obs(mode, batch=1)), device="cpu")
        assert 0 <= action < 5


def _vector_checkpoint(path, obs_mode, values, **meta):
    model = ActorCritic(gym.spaces.Box(-np.inf, np.inf, (values,), np.float32), 3)
    torch.nn.init.normal_(model.actor[1].weight)
    meta = {"game": "g", "obs_mode": obs_mode, "obs_shape": [values], "n_actions": 3} | meta
    save_checkpoint(str(path), model, PPOConfig(), meta={"frame_skip": 4} | meta)
    return model


@pytest.mark.parametrize("barrels", ["dkong", "dkong_wide", "dkong_levels"])
def test_joined_nets_play_by_turn_as_they_do_alone(tmp_path, barrels):
    one = _vector_checkpoint(tmp_path / "one.pt", barrels, 6, stack_frames=4, downscale="area")
    two = _vector_checkpoint(tmp_path / "two.pt", "rivets", 9, extra=1)
    paths = {barrels: str(tmp_path / "one.pt"), "rivets": str(tmp_path / "two.pt")}
    join_checkpoints(paths, str(tmp_path / "both.pt"))
    both, meta = load_checkpoint(str(tmp_path / "both.pt"))
    assert meta["obs_mode"] == f"{barrels}+rivets"
    assert meta["obs_shape"] == {barrels: [6], "rivets": [9]}
    assert (meta["stack_frames"], meta["downscale"]) == (4, "area")
    rng = np.random.default_rng(0)
    for _ in range(50):
        # The rivet view has grown two values since its net was trained.
        a, b = (rng.normal(size=n).astype(np.float32) for n in (6, 11))
        obs = {barrels: a, "rivets": b}
        turns = [
            greedy_action(both, obs | {"turn": np.array([turn], dtype=np.float32)})
            for turn in (0, 1, 2)
        ]
        assert turns == [0, greedy_action(one, a), greedy_action(two, b[:9])]
    batch = {
        barrels: torch.zeros(3, 6),
        "rivets": torch.ones(3, 11),
        "turn": torch.arange(3.0)[:, None],
    }
    logits = both.actor(batch)
    assert logits[0].tolist() == [1, 0, 0]
    assert torch.allclose(logits[1], one.actor(torch.zeros(1, 6))[0], atol=1e-6)
    assert torch.allclose(logits[2], two.actor(torch.ones(1, 9))[0], atol=1e-6)


def _join_nets(monkeypatch, tmp_path, **nets):
    argv = ["join_nets.py", "--out", str(tmp_path / "both.pt")]
    for flag, names in nets.items():
        argv += [f"--{flag.replace('_', '-')}", *(str(tmp_path / name) for name in names.split())]
    monkeypatch.setattr("sys.argv", argv)
    path = Path(__file__).resolve().parents[1] / "scripts" / "join_nets.py"
    runpy.run_path(str(path), run_name="__main__")


def test_join_nets_refuses_a_rivet_net_for_the_barrels(tmp_path, monkeypatch):
    _vector_checkpoint(tmp_path / "two.pt", "rivets", 9)
    with pytest.raises(SystemExit, match="plays from rivets, not a barrel view"):
        _join_nets(monkeypatch, tmp_path, barrels="two.pt", rivets="two.pt")


def test_a_third_net_plays_the_later_barrel_screens(tmp_path, monkeypatch):
    first = _vector_checkpoint(tmp_path / "first.pt", "dkong_wide", 6)
    later = _vector_checkpoint(tmp_path / "later.pt", "dkong_levels", 8)
    rivets = _vector_checkpoint(tmp_path / "rivets.pt", "rivets", 9)
    _join_nets(
        monkeypatch, tmp_path, barrels="first.pt", later_barrels="later.pt", rivets="rivets.pt"
    )
    joined, meta = load_checkpoint(str(tmp_path / "both.pt"))
    assert meta["obs_mode"] == "dkong_wide+dkong_levels+rivets"
    rng = np.random.default_rng(0)
    for _ in range(50):
        obs = {
            name: rng.normal(size=n).astype(np.float32)
            for name, n in (("dkong_wide", 6), ("dkong_levels", 8), ("rivets", 9))
        }
        turns = [
            greedy_action(joined, obs | {"turn": np.array([turn], dtype=np.float32)})
            for turn in range(4)
        ]
        alone = [
            greedy_action(net, seen)
            for net, seen in zip((first, later, rivets), obs.values(), strict=True)
        ]
        assert turns == [0, *alone]
    _vector_checkpoint(tmp_path / "elevators.pt", "elevators", 7)
    four = {"barrels": "first.pt", "later_barrels": "later.pt", "rivets": "rivets.pt"}
    _join_nets(monkeypatch, tmp_path, **four, elevators="elevators.pt")
    _, meta = load_checkpoint(str(tmp_path / "both.pt"))
    assert meta["obs_mode"] == "dkong_wide+dkong_levels+elevators+rivets"
    assert list(meta["obs_shape"].values()) == [[6], [8], [7], [9]]
    _vector_checkpoint(tmp_path / "conveyors.pt", "conveyors", 5)
    five = {**four, "conveyors": "conveyors.pt"}
    _join_nets(monkeypatch, tmp_path, **five, elevators="elevators.pt")
    _, meta = load_checkpoint(str(tmp_path / "both.pt"))
    assert meta["obs_mode"] == "dkong_wide+dkong_levels+conveyors+elevators+rivets"
    with pytest.raises(SystemExit, match="needs --elevators"):
        _join_nets(monkeypatch, tmp_path, **five)
    for wrong in ("first.pt", "later.pt"):
        with pytest.raises(SystemExit, match="no wider than --barrels' view"):
            _join_nets(
                monkeypatch, tmp_path, barrels="later.pt", later_barrels=wrong, rivets="rivets.pt"
            )


def test_a_second_rivet_net_is_joined_beside_the_first(tmp_path, monkeypatch):
    nets = {
        "dkong_wide": _vector_checkpoint(tmp_path / "barrels.pt", "dkong_wide", 6),
        "rivets": _vector_checkpoint(tmp_path / "rivets.pt", "rivets", 9),
        "later_rivets": _vector_checkpoint(tmp_path / "later.pt", "rivets", 11),
    }
    files = {"barrels": "barrels.pt", "rivets": "rivets.pt", "later_rivets": "later.pt"}
    _join_nets(monkeypatch, tmp_path, **files)
    joined, meta = load_checkpoint(str(tmp_path / "both.pt"))
    assert meta["obs_mode"] == "dkong_wide+rivets+later_rivets"
    assert meta["obs_shape"] == {"dkong_wide": [6], "rivets": [9], "later_rivets": [11]}
    rng = np.random.default_rng(0)
    for _ in range(50):
        rivets = rng.normal(size=11).astype(np.float32)
        obs = {"dkong_wide": rng.normal(size=6).astype(np.float32)}
        obs |= {"rivets": rivets, "later_rivets": rivets}
        for turn, (name, net) in enumerate(nets.items(), start=1):
            alone = greedy_action(net, obs[name][: meta["obs_shape"][name][0]])
            assert alone == greedy_action(joined, obs | {"turn": np.array([turn], np.float32)})
    with pytest.raises(ValueError, match="barrels.pt plays from dkong_wide, not rivets"):
        _join_nets(monkeypatch, tmp_path, **files | {"later_rivets": "barrels.pt"})


def test_donkey_kong_jrs_nets_are_joined_in_the_order_of_their_views(tmp_path, monkeypatch):
    nets = {
        "jr_jungle": _vector_checkpoint(tmp_path / "jungle.pt", "jr_jungle", 6),
        "jr_chains": _vector_checkpoint(tmp_path / "chains.pt", "jr_chains", 9),
    }
    _join_nets(monkeypatch, tmp_path, jr="chains.pt jungle.pt")
    joined, meta = load_checkpoint(str(tmp_path / "both.pt"))
    assert meta["obs_mode"] == "jr_jungle+jr_chains"
    assert meta["obs_shape"] == {"jr_jungle": [6], "jr_chains": [9]}
    rng = np.random.default_rng(0)
    for _ in range(50):
        obs = {
            name: rng.normal(size=n).astype(np.float32) for name, (n,) in meta["obs_shape"].items()
        }
        for turn, (name, net) in enumerate(nets.items(), start=1):
            both = greedy_action(joined, obs | {"turn": np.array([turn], np.float32)})
            assert both == greedy_action(net, obs[name])


def test_join_nets_refuses_what_is_not_one_net_a_screen(tmp_path, monkeypatch, capsys):
    _vector_checkpoint(tmp_path / "jungle.pt", "jr_jungle", 6)
    _vector_checkpoint(tmp_path / "chains.pt", "jr_chains", 6)
    _vector_checkpoint(tmp_path / "rivets.pt", "rivets", 6)
    for wrong in ("jungle.pt", "jungle.pt jungle.pt", "jungle.pt chains.pt rivets.pt"):
        with pytest.raises(SystemExit, match="two or more of jr_jungle, jr_chains, not jr_jungle"):
            _join_nets(monkeypatch, tmp_path, jr=wrong)
    for flags, said in (
        ({"jr": "jungle.pt chains.pt", "elevators": "rivets.pt"}, "--jr does not go with"),
        ({"rivets": "rivets.pt"}, "give --barrels and --rivets, or --jr"),
        ({"barrels": "rivets.pt"}, "give --barrels and --rivets, or --jr"),
    ):
        with pytest.raises(SystemExit):
            _join_nets(monkeypatch, tmp_path, **flags)
        assert said in capsys.readouterr().err
    assert not (tmp_path / "both.pt").exists()


def test_nets_that_do_not_fit_together_are_not_joined(tmp_path):
    _vector_checkpoint(tmp_path / "one.pt", "dkong", 6)
    _vector_checkpoint(tmp_path / "two.pt", "rivets", 9, frame_skip=2)
    one, two, out = (str(tmp_path / name) for name in ("one.pt", "two.pt", "out.pt"))
    with pytest.raises(ValueError, match="two.pt has frame_skip=2, the first 4"):
        join_checkpoints({"dkong": one, "rivets": two}, out)
    with pytest.raises(ValueError, match="one.pt plays from dkong, not rivets"):
        join_checkpoints({"dkong": one, "rivets": one}, out)


def test_load_checkpoint_rejects_arbitrary_pickles(tmp_path):
    path = tmp_path / "evil.pt"
    torch.save({"meta": {}, "payload": pytest.fail}, path)
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(str(path))


def test_gae_credits_terminal_reward_and_stops_at_done():
    # One env, done on step 1. gamma = lambda = 0.5.
    rewards = torch.tensor([[0.0], [-8.0], [0.0], [4.0]])
    values = torch.tensor([[2.0], [4.0], [100.0], [2.0]])
    dones = torch.tensor([[0.0], [1.0], [0.0], [0.0]])
    adv = compute_gae(rewards, values, dones, torch.tensor([8.0]), 0.5, 0.5)
    # t=3: 4 + .5*8 - 2 = 6; t=2: .5*2 - 100 + .25*6 = -97.5
    # t=1: -8 - 4 = -12 (no bootstrap); t=0: .5*4 - 2 + .25*-12 = -3
    assert adv.squeeze(-1).tolist() == [-3.0, -12.0, -97.5, 6.0]


class _ThreeStepEnv(gym.Env):
    """Episodes last three steps; every pixel of the final observation is 255."""

    observation_space = gym.spaces.Box(0, 255, shape=(1, 36, 36), dtype=np.uint8)
    action_space = gym.spaces.Discrete(2)

    def _result(self):
        value = 255 if self.t == 3 else self.t
        info = {"score": 0, "level_display": 1, "dots_eaten": 0, "ghosts_eaten": 0}
        return np.full((1, 36, 36), value, dtype=np.uint8), info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._result()

    def step(self, action):
        self.t += 1
        obs, info = self._result()
        return obs, 1.0, self.t == 3, False, info


def test_train_skips_autoreset_rows(monkeypatch):
    trained = []
    original = ActorCritic.get_action_and_value

    def spy(self, obs, action=None):
        if action is not None:
            trained.extend(obs[:, 0, 0, 0].tolist())
        return original(self, obs, action)

    monkeypatch.setattr(ActorCritic, "get_action_and_value", spy)
    # Three-step rollouts put a done on the last row, so the reset row opens the next one.
    config = PPOConfig(
        total_timesteps=18, num_steps=3, update_epochs=1, num_minibatches=1, device="cpu"
    )
    train(lambda: gym.vector.SyncVectorEnv([_ThreeStepEnv] * 2), config)
    assert sorted(trained) == [0] * 6 + [1] * 4 + [2] * 4


class _PracticeEnv(gym.Env):
    """Two-step episodes: a normal one, then one that starts late on level 2."""

    observation_space = gym.spaces.Box(0, 255, shape=(4, 84, 84), dtype=np.uint8)
    action_space = gym.spaces.Discrete(5)
    episode = -1

    def _info(self):
        practice = self.episode % 2
        return {
            "score": 100,
            "level_display": 1 + practice,
            "dots_eaten": self.t + 200 * practice,
            "ghosts_eaten": 0,
            "practice_start": practice,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode += 1
        self.t = 0
        return np.zeros((4, 84, 84), dtype=np.uint8), self._info()

    def step(self, action):
        self.t += 1
        return np.zeros((4, 84, 84), dtype=np.uint8), 0.0, self.t == 2, False, self._info()


def test_practice_starts_do_not_count_as_progress():
    config = PPOConfig(
        total_timesteps=12, num_steps=12, update_epochs=1, num_minibatches=1, device="cpu"
    )
    records = []
    train(lambda: gym.vector.SyncVectorEnv([_PracticeEnv]), config, log_fn=records.append)
    episodes = [r for r in records if r["type"] == "episode"]
    assert [e["practice_start"] for e in episodes] == [False, True, False, True]
    assert all(e["dots_eaten"] == 2 and e["levels_cleared"] == 0 for e in episodes)
    stats = next(r for r in records if r["type"] == "update")
    assert stats["mean_highest_level"] == 1.0


class _TwoLivesEnv(gym.Env):
    """Four-step episodes that lose a life on step 2 and the last one on step 4."""

    observation_space = gym.spaces.Box(0, 255, shape=(1, 36, 36), dtype=np.uint8)
    action_space = gym.spaces.Discrete(2)

    def _result(self):
        info = {"score": 0, "level_display": 1, "dots_eaten": 0, "ghosts_eaten": 0}
        return np.zeros((1, 36, 36), dtype=np.uint8), info | {"lives": 2 - self.t // 2}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._result()

    def step(self, action):
        self.t += 1
        obs, info = self._result()
        return obs, 1.0, self.t == 4, False, info


@pytest.mark.parametrize(
    ("ends", "expected"),
    [
        (False, [0, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
        (True, [0, 1, 0, 1, 0, 0, 1, 0, 1, 0]),  # the refill on the reset row ends nothing
    ],
)
def test_life_loss_ends_return_but_not_the_episode(monkeypatch, ends, expected):
    seen, records = [], []

    def spy(rewards, values, dones, *args):
        seen.extend(dones[:, 0].tolist())
        return compute_gae(rewards, values, dones, *args)

    monkeypatch.setattr("killscreen.ppo.compute_gae", spy)
    config = PPOConfig(
        total_timesteps=10,
        num_steps=5,  # two rollouts, so the life count must carry over
        update_epochs=1,
        num_minibatches=1,
        device="cpu",
        life_loss_ends_return=ends,
    )
    train(lambda: gym.vector.SyncVectorEnv([_TwoLivesEnv]), config, log_fn=records.append)
    assert seen == expected
    assert [r["length"] for r in records if r["type"] == "episode"] == [4, 5]


def test_life_loss_ends_return_needs_lives():
    config = PPOConfig(total_timesteps=3, num_steps=3, device="cpu", life_loss_ends_return=True)
    with pytest.raises(ValueError, match="lives"):
        train(lambda: gym.vector.SyncVectorEnv([_ThreeStepEnv]), config)


class _VectorEnv(gym.Env):
    """Three-step episodes whose observation is a float vector, with a new value every step."""

    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)
    given: list[float] = []

    def _result(self):
        self.t += 1
        value = -0.75 + 0.01 * len(self.given)
        self.given.append(value)
        info = {"score": 0, "level_display": 1, "dots_eaten": 0, "ghosts_eaten": 0}
        return np.full(3, value, dtype=np.float32), info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._result()

    def step(self, action):
        obs, info = self._result()
        return obs, 1.0, self.t == 9, False, info


def test_train_learns_from_the_float_vector_the_env_gave(monkeypatch):
    trained = []
    original = ActorCritic.get_action_and_value

    def spy(self, obs, action=None):
        if action is not None:
            assert obs.dtype == torch.float32
            trained.extend(obs[:, 0].tolist())
        return original(self, obs, action)

    monkeypatch.setattr(ActorCritic, "get_action_and_value", spy)
    _VectorEnv.given = []
    config = PPOConfig(
        total_timesteps=8, num_steps=4, update_epochs=1, num_minibatches=1, device="cpu"
    )
    train(lambda: gym.vector.SyncVectorEnv([_VectorEnv]), config)
    assert sorted(trained) == pytest.approx(_VectorEnv.given[:8])


def test_critic_warmup_leaves_the_actor_alone():
    _VectorEnv.given = []
    config = PPOConfig(
        total_timesteps=8, num_steps=4, num_minibatches=1, device="cpu", critic_warmup=1
    )
    after = {}
    train(
        lambda: gym.vector.SyncVectorEnv([_VectorEnv]),
        config,
        on_checkpoint=lambda step, model, _: after.setdefault(
            step, model.actor[1].weight.detach().clone()
        ),
        checkpoint_every=4,
    )
    torch.manual_seed(1)
    start = ActorCritic(_VectorEnv.observation_space, 2)
    torch.testing.assert_close(after[4], start.actor[1].weight.detach())
    assert not torch.equal(after[8], after[4])


def test_a_checkpoint_hook_that_returns_true_ends_the_run():
    _VectorEnv.given = []
    config = PPOConfig(total_timesteps=12, num_steps=4, num_minibatches=1, device="cpu")
    envs, steps = gym.vector.SyncVectorEnv([_VectorEnv]), []

    def hook(step, model, _):
        steps.append(step)
        return step == 8

    train(lambda: envs, config, on_checkpoint=hook, checkpoint_every=4)
    assert steps == [4, 8]
    assert envs.closed


class _ClearedEnv(_VectorEnv):
    def step(self, action):
        obs, info = self._result()
        return obs, 1.0, self.t == 3, False, info | {"cleared": 1, "lives": 2}


def test_episode_records_carry_the_envs_clears_and_lives():
    _VectorEnv.given = []
    config = PPOConfig(total_timesteps=4, num_steps=4, num_minibatches=1, device="cpu")
    records = []
    train(lambda: gym.vector.SyncVectorEnv([_ClearedEnv]), config, log_fn=records.append)
    episodes = [record for record in records if record["type"] == "episode"]
    assert [(episode["cleared"], episode["lives"]) for episode in episodes] == [(1, 2)]


@pytest.mark.parametrize(("terminated", "last"), [(False, 1 + 0.9 * 10), (True, 1)])
def test_an_episode_cut_short_is_credited_with_what_was_still_expected(
    monkeypatch, terminated, last
):
    class Cut(_VectorEnv):
        def step(self, action):
            obs, info = self._result()
            return obs, 1.0, terminated and self.t == 3, self.t == 3, info

    given = []

    def spy(rewards, *args):
        given.extend(rewards[:, 0].tolist())
        return compute_gae(rewards, *args)

    monkeypatch.setattr("killscreen.ppo.compute_gae", spy)
    monkeypatch.setattr(ActorCritic, "get_value", lambda self, obs: torch.full((len(obs),), 10.0))
    _VectorEnv.given = []
    config = PPOConfig(total_timesteps=3, num_steps=3, num_minibatches=1, gamma=0.9, device="cpu")
    train(lambda: gym.vector.SyncVectorEnv([Cut]), config)
    assert given == pytest.approx([1, last, 0])


class _IdleEnv(_VectorEnv):
    """After the third step of an episode no move counts for two steps."""

    def step(self, action):
        obs, info = self._result()
        return obs, 1.0, self.t == 9, False, info | {"idle": int(self.t in (4, 5))}


def test_train_skips_idle_rows(monkeypatch):
    trained = []
    original = ActorCritic.get_action_and_value

    def spy(self, obs, action=None):
        if action is not None:
            trained.extend(obs[:, 0].tolist())
        return original(self, obs, action)

    monkeypatch.setattr(ActorCritic, "get_action_and_value", spy)
    _VectorEnv.given = []
    config = PPOConfig(
        total_timesteps=8, num_steps=8, update_epochs=1, num_minibatches=1, device="cpu"
    )
    train(lambda: gym.vector.SyncVectorEnv([_IdleEnv]), config)
    # Reset shows value 0; steps show 1 to 8. Those with t 4 and 5 are values 3 and 4.
    kept = [v for i, v in enumerate(_VectorEnv.given[:8]) if i not in (3, 4)]
    assert sorted(trained) == pytest.approx(kept)
