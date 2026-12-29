"""Synthetic tests for recurrent PPO, sequence batching, checkpoints and env wrappers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from killscreen.ppo_recurrent import (  # noqa: E402
    RecurrentActorCritic,
    RecurrentPPOConfig,
    evaluate_policy,
    greedy_action,
    load_checkpoint,
    save_checkpoint,
    train_recurrent,
)

HERE = Path(__file__).resolve().parents[1]


def _space(obs_dim: int = 5) -> gym.Space:
    return gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)


def _model(obs_dim: int = 5, n_actions: int = 4, hidden_size: int = 8, num_layers: int = 2):
    return RecurrentActorCritic(
        _space(obs_dim),
        n_actions,
        hidden_size=hidden_size,
        num_layers=num_layers,
    )


def test_sequence_forward_matches_stepwise_with_hidden_resets() -> None:
    torch.manual_seed(0)
    model = _model()
    batch, length = 3, 4
    obs = torch.randn(batch, length, 5)
    hidden = torch.randn(2, batch, 8)
    reset = torch.tensor(
        [
            [False, True, False, False],
            [False, False, False, True],
            [False, False, False, False],
        ]
    )
    with torch.no_grad():
        logits, values, final_hidden = model.sequence(obs, hidden, reset)
    step_logits, step_values = [], []
    state = hidden
    for t in range(length):
        logit, value, state = model.step(obs[:, t], state)
        step_logits.append(logit)
        step_values.append(value)
        keep = (~reset[:, t]).to(state.dtype).view(1, batch, 1)
        state = state * keep
    torch.testing.assert_close(logits, torch.stack(step_logits, dim=1))
    torch.testing.assert_close(values, torch.stack(step_values, dim=1))
    torch.testing.assert_close(final_hidden, state)


def test_checkpoint_round_trip_and_metadata(tmp_path: Path) -> None:
    torch.manual_seed(1)
    model = _model()
    config = RecurrentPPOConfig(
        total_timesteps=32,
        num_steps=8,
        sequence_length=4,
        hidden_size=8,
        num_layers=2,
        seed=3,
    )
    meta = {
        "game": "pacman",
        "obs_mode": "maze_turns",
        "obs_shape": [5],
        "n_actions": 4,
        "hidden_size": 8,
        "num_layers": 2,
        "recurrent": True,
    }
    path = tmp_path / "recurrent.pt"
    save_checkpoint(str(path), model, config, meta=meta)
    loaded, loaded_config, loaded_meta = load_checkpoint(str(path), device="cpu")
    assert loaded_meta == meta
    assert loaded_config == config
    for key, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)
    rng = np.random.default_rng(0)
    obs = rng.normal(size=5).astype(np.float32)
    hidden = model.initial_hidden(1, device="cpu")
    action, new_hidden = greedy_action(model, obs, hidden)
    loaded_action, loaded_hidden = greedy_action(loaded, obs, hidden)
    assert action == loaded_action
    torch.testing.assert_close(new_hidden, loaded_hidden)


def test_checkpoint_load_requires_recurrent_metadata(tmp_path: Path) -> None:
    path = tmp_path / "not_recurrent.pt"
    model = _model()
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {},
            "meta": {"obs_shape": [5], "n_actions": 4},
        },
        path,
    )
    with pytest.raises(ValueError, match="recurrent"):
        load_checkpoint(str(path))


def test_config_requires_sequence_length_to_divide_num_steps() -> None:
    with pytest.raises(ValueError, match="sequence_length"):
        RecurrentPPOConfig(num_steps=10, sequence_length=4)


class _EpisodeEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float32)
    action_space = gym.spaces.Discrete(3)

    def _info(self) -> dict:
        return {
            "score": self.t,
            "level_display": 1,
            "dots_eaten": self.t,
            "ghosts_eaten": 0,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.full(4, float(self.t), dtype=np.float32), self._info()

    def step(self, action):
        self.t += 1
        return (
            np.full(4, float(self.t), dtype=np.float32),
            1.0,
            self.t == 3,
            False,
            self._info(),
        )


def test_train_recurrent_sequence_batches_and_hidden_reset_masks(monkeypatch) -> None:
    calls = []
    original = RecurrentActorCritic.sequence

    def spy(self, obs, hidden, reset_after=None):
        calls.append((tuple(obs.shape), reset_after.detach().cpu().numpy().copy()))
        return original(self, obs, hidden, reset_after)

    monkeypatch.setattr(RecurrentActorCritic, "sequence", spy)
    config = RecurrentPPOConfig(
        total_timesteps=12,
        num_steps=6,
        sequence_length=2,
        update_epochs=1,
        num_minibatches=1,
        hidden_size=8,
        num_layers=1,
        normalize_rewards=False,
        device="cpu",
    )
    checkpoints = []
    records = []
    model = train_recurrent(
        lambda: gym.vector.SyncVectorEnv([_EpisodeEnv, _EpisodeEnv]),
        config,
        log_fn=records.append,
        on_checkpoint=lambda step, m, c: checkpoints.append((step, m)) or False,
        checkpoint_every=12,
    )
    assert checkpoints[-1][0] == 12
    assert len(calls) == 1
    shape, reset = calls[0]
    assert shape == (6, 2, 4)
    # Chunks start at steps 0, 2 and 4 for both envs. Rows 2 (episode end) and 3
    # (autoreset row) both reset the hidden state after their step. Chunk order is
    # shuffled, so compare the multiset of chunk masks.
    rows = [tuple(bool(value) for value in row) for row in reset]
    assert sorted(rows) == sorted([(False, False)] * 4 + [(True, True)] * 2)
    episodes = [record for record in records if record["type"] == "episode"]
    assert len(episodes) == 2
    assert all(record["length"] == 3 for record in episodes)
    assert not torch.equal(model.actor.weight, torch.zeros_like(model.actor.weight))


def test_train_recurrent_schedule_progress_and_stats() -> None:
    seen = []
    records = []

    def schedule(progress, env):
        seen.append(progress)
        return {"progress": progress}

    config = RecurrentPPOConfig(
        total_timesteps=24,
        num_steps=6,
        sequence_length=2,
        update_epochs=1,
        num_minibatches=1,
        hidden_size=8,
        num_layers=1,
        normalize_rewards=False,
        device="cpu",
    )
    train_recurrent(
        lambda: gym.vector.SyncVectorEnv([_EpisodeEnv, _EpisodeEnv]),
        config,
        log_fn=records.append,
        schedule_fn=schedule,
    )
    assert seen == [0.0, 1.0]
    updates = [record for record in records if record["type"] == "update"]
    assert [record["progress"] for record in updates] == [0.0, 1.0]


class _ClearEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros(3, dtype=np.float32), {
            "lives": 3,
            "level": 0,
            "level_display": 21,
            "score": 0,
        }

    def step(self, action):
        self.t += 1
        info = {
            "lives": 2 if self.t >= 2 else 3,
            "level": 0,
            "level_display": 22 if self.t >= 3 else 21,
            "score": 10 * self.t,
        }
        return np.full(3, float(self.t), dtype=np.float32), 1.0, self.t >= 3, False, info


def test_evaluate_policy_resets_hidden_and_reports_clears() -> None:
    model = _model(obs_dim=3, n_actions=2, hidden_size=8, num_layers=1)
    summary = evaluate_policy(model, _ClearEnv(), [1, 2], max_steps=10)
    assert summary["games"] == 2
    assert summary["cleared"] == 2
    assert summary["clear_rate"] == 1.0
    assert summary["mean_lives_lost"] == 1.0
    assert summary["mean_steps"] == 3.0
    assert [row["seed"] for row in summary["episodes"]] == [1, 2]


class _FakeStateEnv(gym.Env):
    observation_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self) -> None:
        self.sticky_action_prob = 0.0
        self.start_delay_max_frames = 0
        self.last_state = {
            "dots_remaining": 10,
            "ghosts_eaten": 0,
            "lives": 3,
            "level": 0,
            "score": 0,
        }
        self.next_state = dict(self.last_state)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.last_state = {
            "dots_remaining": 10,
            "ghosts_eaten": 0,
            "lives": 3,
            "level": 0,
            "score": 0,
        }
        self.next_state = dict(self.last_state)
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        self.last_state = dict(self.next_state)
        return np.zeros(1, dtype=np.float32), 7.0, False, False, {}


def _script_module():
    spec = importlib.util.spec_from_file_location(
        "train_sim_rl", HERE / "scripts" / "train_sim_rl.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_curriculum_wrapper_ramps_sticky_and_start_delay() -> None:
    module = _script_module()
    base = _FakeStateEnv()
    env = module.CurriculumEnv(
        base,
        sticky_start=0.0,
        sticky_end=0.25,
        delay_start=0,
        delay_end=30,
    )
    assert base.sticky_action_prob == 0.0
    assert base.start_delay_max_frames == 0
    result = env.set_progress(0.5)
    assert base.sticky_action_prob == pytest.approx(0.125)
    assert base.start_delay_max_frames == 15
    assert result["curriculum_progress"] == 0.5
    assert result["sticky_action_prob"] == pytest.approx(0.125)
    assert result["start_delay_max_frames"] == 15
    env.set_progress(2.0)
    assert base.sticky_action_prob == pytest.approx(0.25)
    assert base.start_delay_max_frames == 30


def test_curriculum_wrapper_holds_end_values_after_warmup() -> None:
    module = _script_module()
    base = _FakeStateEnv()
    env = module.CurriculumEnv(
        base,
        sticky_start=0.0,
        sticky_end=0.25,
        delay_start=0,
        delay_end=30,
        warmup=0.25,
    )
    env.set_progress(0.125)
    assert base.sticky_action_prob == pytest.approx(0.125)
    assert base.start_delay_max_frames == 15
    env.set_progress(0.5)
    assert base.sticky_action_prob == pytest.approx(0.25)
    assert base.start_delay_max_frames == 30
    env.set_progress(1.0)
    assert base.sticky_action_prob == pytest.approx(0.25)
    assert base.start_delay_max_frames == 30
    with pytest.raises(ValueError, match="warmup"):
        module.CurriculumEnv(
            _FakeStateEnv(),
            sticky_start=0.0,
            sticky_end=0.25,
            delay_start=0,
            delay_end=30,
            warmup=0.0,
        )


def test_reward_shaper_modes() -> None:
    module = _script_module()
    base = _FakeStateEnv()
    env = module.RewardShaper(
        base,
        mode="shaped",
        dot_reward=2.0,
        ghost_reward=5.0,
        death_penalty=-10.0,
        clear_bonus=20.0,
        score_weight=0.0,
        step_cost=-0.5,
    )
    env.reset()
    base.next_state = {
        "dots_remaining": 8,
        "ghosts_eaten": 1,
        "lives": 2,
        "level": 0,
        "score": 0,
    }
    _, reward, _, _, _ = env.step(0)
    assert reward == pytest.approx(2 * 2 + 5 * 1 - 10 * 1 - 0.5)
    base.next_state = {
        "dots_remaining": 8,
        "ghosts_eaten": 0,
        "lives": 2,
        "level": 1,
        "score": 0,
    }
    _, clear_reward, _, _, _ = env.step(0)
    assert clear_reward == pytest.approx(20 * 1 - 0.5)

    base2 = _FakeStateEnv()
    env2 = module.RewardShaper(base2, mode="env", step_cost=-0.25)
    env2.reset()
    _, reward2, _, _, _ = env2.step(0)
    assert reward2 == pytest.approx(6.75)


def test_reward_shaper_pays_terminal_death_once() -> None:
    module = _script_module()
    base = _FakeStateEnv()
    base.last_state["death_flag"] = 0
    base.next_state = dict(base.last_state)
    env = module.RewardShaper(
        base,
        mode="shaped",
        dot_reward=1.0,
        ghost_reward=0.0,
        death_penalty=-20.0,
        clear_bonus=50.0,
        step_cost=0.0,
    )
    env.reset()
    base.next_state = {
        "dots_remaining": 10,
        "ghosts_eaten": 0,
        "lives": 3,
        "level": 0,
        "score": 0,
        "death_flag": 1,
    }
    _, reward, _, _, _ = env.step(0)
    assert reward == pytest.approx(-20.0)
    base.next_state = {
        "dots_remaining": 10,
        "ghosts_eaten": 0,
        "lives": 2,
        "level": 0,
        "score": 0,
        "death_flag": 0,
    }
    _, reward, _, _, _ = env.step(0)
    assert reward == pytest.approx(0.0)


def test_reward_shaper_pays_single_level_clear_once() -> None:
    module = _script_module()
    base = _FakeStateEnv()
    base.last_state["death_flag"] = 0
    base.next_state = dict(base.last_state)
    env = module.RewardShaper(
        base,
        mode="shaped",
        dot_reward=1.0,
        ghost_reward=0.0,
        death_penalty=-20.0,
        clear_bonus=50.0,
        step_cost=0.0,
    )
    env.reset()
    base.next_state = {
        "dots_remaining": 0,
        "dots_eaten": 10,
        "ghosts_eaten": 0,
        "lives": 3,
        "level": 0,
        "score": 0,
        "death_flag": 0,
    }
    _, reward, _, _, _ = env.step(0)
    assert reward == pytest.approx(10.0 + 50.0)
    # Staying on the cleared board does not pay again.
    _, reward, _, _, _ = env.step(0)
    assert reward == pytest.approx(0.0)
    # Advancing the level after that clear does not pay the bonus twice.
    base.next_state = {
        "dots_remaining": 10,
        "dots_eaten": 0,
        "ghosts_eaten": 0,
        "lives": 3,
        "level": 1,
        "score": 0,
        "death_flag": 0,
    }
    _, reward, _, _, _ = env.step(0)
    assert reward == pytest.approx(0.0)
