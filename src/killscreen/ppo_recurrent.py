"""Recurrent actor-critic PPO for vectorized Gymnasium environments.

The policy and value network share a GRU over per-step observations, so the
agent can remember recent turns and timing under sticky actions. Training
splits rollouts into fixed-length sequences and uses truncated backpropagation
through time, with hidden states reset at episode boundaries.

This module is independent of the Pac-Man planner and route code. It learns
from environment observations, actions and rewards only.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from killscreen.ppo import compute_gae


@dataclass
class RecurrentPPOConfig:
    total_timesteps: int = 2_000_000
    learning_rate: float = 2.5e-4
    num_steps: int = 256
    sequence_length: int = 16
    update_epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.997
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    anneal_lr: bool = True
    # Cut returns at every lost life, so dying costs all that could still be
    # earned. The env plays on; it must report "lives" in its infos.
    life_loss_ends_return: bool = False
    # Updates at the start that train the critic alone.
    critic_warmup: int = 0
    hidden_size: int = 128
    num_layers: int = 1
    normalize_rewards: bool = True
    reward_scale: float = 1.0
    reward_clip: float = 10.0
    seed: int = 1
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.total_timesteps < 1:
            raise ValueError("total_timesteps must be positive")
        if self.sequence_length < 1:
            raise ValueError("sequence_length must be positive")
        if self.num_steps < self.sequence_length or self.num_steps % self.sequence_length != 0:
            raise ValueError("num_steps must be a positive multiple of sequence_length")
        if self.hidden_size < 1 or self.num_layers < 1:
            raise ValueError("hidden_size and num_layers must be positive")
        if self.num_minibatches < 1:
            raise ValueError("num_minibatches must be positive")


class RecurrentActorCritic(nn.Module):
    """MLP encoder, GRU core and separate actor and critic heads for vector observations."""

    def __init__(
        self,
        obs_space: gym.Space,
        n_actions: int,
        *,
        hidden_size: int = 128,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        if not isinstance(obs_space, gym.spaces.Box) or len(obs_space.shape) != 1:
            raise ValueError("RecurrentActorCritic supports one-dimensional Box observations only")
        self.obs_dim = int(obs_space.shape[0])
        self.n_actions = int(n_actions)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.encoder = nn.Sequential(
            nn.Linear(self.obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.gru = nn.GRU(
            hidden_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.actor = nn.Linear(hidden_size, n_actions)
        self.critic = nn.Linear(hidden_size, 1)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
        for name, param in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.orthogonal_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0.0)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.constant_(self.actor.bias, 0.0)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.constant_(self.critic.bias, 0.0)

    def initial_hidden(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        param = next(self.parameters())
        if device is None:
            device = param.device
        return torch.zeros(
            self.num_layers,
            batch_size,
            self.hidden_size,
            device=device,
            dtype=param.dtype,
        )

    def step(
        self, obs: torch.Tensor, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One time step for a batch: returns logits, value and the next hidden state."""
        features = self.encoder(obs.float()).unsqueeze(1)
        out, new_hidden = self.gru(features, hidden)
        out = out.squeeze(1)
        logits = self.actor(out)
        value = self.critic(out).squeeze(-1)
        return logits, value, new_hidden

    def sequence(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor,
        reset_after: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run a batch of sequences.

        obs is (batch, time, obs_dim), hidden is (num_layers, batch, hidden_size)
        and reset_after is a boolean (batch, time) mask that zeroes the hidden
        state after the marked steps.
        """
        batch_size, length, _ = obs.shape
        features = self.encoder(obs.reshape(batch_size * length, self.obs_dim).float())
        features = features.reshape(batch_size, length, self.hidden_size)
        state = hidden
        outputs = []
        for t in range(length):
            out, state = self.gru(features[:, t : t + 1, :], state)
            outputs.append(out.squeeze(1))
            if reset_after is not None:
                keep = (~reset_after[:, t]).to(state.dtype).view(1, batch_size, 1)
                state = state * keep
        out_seq = torch.stack(outputs, dim=1)
        logits = self.actor(out_seq)
        values = self.critic(out_seq).squeeze(-1)
        return logits, values, state

    def get_action_and_value_step(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, new_hidden = self.step(obs, hidden)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value, new_hidden

    def get_value_step(
        self, obs: torch.Tensor, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, value, new_hidden = self.step(obs, hidden)
        return value, new_hidden


class RunningRewardNormalizer:
    """Divides rewards by their running standard deviation. The mean stays in: in a game that
    ends, taking it out pays or charges every step survived, which changes the goal."""

    def __init__(self, clip: float = 10.0, epsilon: float = 1e-8) -> None:
        self.clip = float(clip)
        self.epsilon = float(epsilon)
        self.mean = 0.0
        self.var = 1.0
        # A prior of one sample at zero with unit variance keeps early batches stable.
        self.count = 1.0

    def update(self, values: np.ndarray) -> None:
        array = np.asarray(values, dtype=np.float64).reshape(-1)
        if array.size == 0:
            return
        batch_mean = float(array.mean())
        batch_var = float(array.var())
        batch_count = float(array.size)
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean = self.mean + delta * batch_count / total
        m2 = (
            self.var * self.count
            + batch_var * batch_count
            + delta * delta * self.count * batch_count / total
        )
        self.var = m2 / total
        self.count = total

    def __call__(self, values: np.ndarray) -> np.ndarray:
        self.update(values)
        array = np.asarray(values, dtype=np.float64)
        out = array / np.sqrt(self.var + self.epsilon)
        return np.clip(out, -self.clip, self.clip).astype(np.float32)


def auto_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _info_array(infos: dict[str, Any], key: str, num_envs: int) -> np.ndarray | None:
    values = infos.get(key)
    if values is None:
        return None
    return np.array([0 if v is None else v for v in values], dtype=np.int64)


def _obs_to_tensor(obs: Any, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(obs, dtype=torch.float32, device=device)


def train_recurrent(
    env_fn: Callable[[], gym.vector.VectorEnv],
    config: RecurrentPPOConfig,
    *,
    on_update: Callable[[int, dict[str, Any]], None] | None = None,
    on_checkpoint: Callable[[int, RecurrentActorCritic, RecurrentPPOConfig], bool | None]
    | None = None,
    checkpoint_every: int = 250_000,
    log_fn: Callable[[dict[str, Any]], None] | None = None,
    init_state_dict: dict[str, Any] | None = None,
    schedule_fn: Callable[[float, Any], dict[str, Any] | None] | None = None,
) -> RecurrentActorCritic:
    """Train recurrent PPO on a vector env built by env_fn.

    The env must use NEXT_STEP autoreset, the Gymnasium default. Rollouts are
    split into chunks of config.sequence_length steps per env, and chunks are
    shuffled across minibatches. Rows returned by the autoreset step are
    skipped in the loss and hidden states are zeroed across episode boundaries.

    schedule_fn, if given, is called at the start of every update with a
    progress value from 0.0 at the first update to 1.0 at the last update (0.0
    when there is a single update). It can update env settings and may return a
    dict of extra values to include in the update stats.
    """
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = torch.device(auto_device() if config.device == "auto" else config.device)
    env = env_fn()
    num_envs = env.num_envs
    batch_size = config.num_steps * num_envs
    n_updates = config.total_timesteps // batch_size
    if n_updates < 1:
        raise ValueError("total_timesteps must be at least num_steps * num_envs")
    obs_space = env.single_observation_space
    if not isinstance(obs_space, gym.spaces.Box) or len(obs_space.shape) != 1:
        raise ValueError("recurrent PPO supports one-dimensional Box observations only")
    n_actions = int(env.single_action_space.n)

    model = RecurrentActorCritic(
        obs_space,
        n_actions,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
    ).to(device)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)

    obs, infos = env.reset(seed=config.seed)
    next_obs = obs
    hidden = model.initial_hidden(num_envs, device=device)
    normalizer = (
        RunningRewardNormalizer(clip=config.reward_clip) if config.normalize_rewards else None
    )

    # Per-env episode trackers.
    ep_returns = np.zeros(num_envs, dtype=np.float64)
    ep_lengths = np.zeros(num_envs, dtype=np.int64)
    ep_dots = np.zeros(num_envs, dtype=np.int64)
    ep_ghosts = np.zeros(num_envs, dtype=np.int64)
    ep_levels_cleared = np.zeros(num_envs, dtype=np.int64)
    ep_highest_level = np.zeros(num_envs, dtype=np.int64)
    prev_dots = np.zeros(num_envs, dtype=np.int64)
    prev_ghosts = np.zeros(num_envs, dtype=np.int64)
    prev_level = _info_array(infos, "level_display", num_envs)
    if prev_level is None:
        prev_level = np.zeros(num_envs, dtype=np.int64)
    prev_lives = _info_array(infos, "lives", num_envs)
    if config.life_loss_ends_return and prev_lives is None:
        raise ValueError('life_loss_ends_return needs "lives" in the env infos')

    recent_returns: deque[float] = deque(maxlen=50)
    recent_scores: deque[float] = deque(maxlen=50)
    recent_levels: deque[float] = deque(maxlen=50)
    recent_dots: deque[float] = deque(maxlen=50)
    recent_ghosts: deque[float] = deque(maxlen=50)
    recent_cleared: deque[float] = deque(maxlen=50)
    global_step = 0
    start_time = time.perf_counter()
    last_checkpoint = 0

    steps_per_update = config.num_steps
    obs_dim = int(obs_space.shape[0])
    buf_obs = torch.zeros((steps_per_update, num_envs, obs_dim), dtype=torch.float32)
    buf_actions = torch.zeros((steps_per_update, num_envs), dtype=torch.long)
    buf_logprobs = torch.zeros((steps_per_update, num_envs))
    buf_rewards = torch.zeros((steps_per_update, num_envs))
    buf_dones = torch.zeros((steps_per_update, num_envs))
    buf_values = torch.zeros((steps_per_update, num_envs))
    buf_hidden = torch.zeros(
        (
            steps_per_update,
            config.num_layers,
            num_envs,
            config.hidden_size,
        )
    )
    # NEXT_STEP autoreset rows are not real transitions and are skipped.
    buf_skip = np.zeros((steps_per_update, num_envs), dtype=bool)
    # Hidden state is zeroed after a real episode end and after the autoreset row.
    buf_reset_after = np.zeros((steps_per_update, num_envs), dtype=bool)
    done = np.zeros(num_envs, dtype=bool)
    idle = np.zeros(num_envs, dtype=bool)

    for update in range(1, n_updates + 1):
        if config.anneal_lr:
            frac = 1.0 - (update - 1.0) / n_updates
            optimizer.param_groups[0]["lr"] = frac * config.learning_rate
        extra_stats: dict[str, Any] = {}
        if schedule_fn is not None:
            progress = 0.0 if n_updates == 1 else (update - 1.0) / (n_updates - 1.0)
            result = schedule_fn(progress, env)
            if result:
                extra_stats.update(result)

        for step in range(steps_per_update):
            global_step += num_envs
            autoreset_row = done
            skip_row = done | idle
            buf_skip[step] = skip_row
            obs_t = _obs_to_tensor(next_obs, device)
            with torch.no_grad():
                action, logprob, _, value, new_hidden = model.get_action_and_value_step(
                    obs_t, hidden
                )
            buf_obs[step] = torch.as_tensor(next_obs, dtype=torch.float32)
            buf_actions[step] = action.cpu()
            buf_logprobs[step] = logprob.cpu()
            buf_values[step] = value.cpu()
            buf_hidden[step] = hidden.cpu()

            next_obs, reward, terminations, truncations, infos = env.step(
                action.cpu().numpy()
            )
            env_done = np.logical_or(terminations, truncations)
            scaled_reward = np.asarray(reward, dtype=np.float64) * config.reward_scale
            if normalizer is not None:
                scaled_reward = normalizer(scaled_reward)
            cut = truncations & ~terminations
            if cut.any():
                # The game would have gone on, so what the critic expects of it still counts.
                with torch.no_grad():
                    beyond, _ = model.get_value_step(_obs_to_tensor(next_obs, device), new_hidden)
                    beyond = beyond.cpu().numpy()
                scaled_reward = scaled_reward + config.gamma * beyond * cut
            buf_rewards[step] = torch.as_tensor(scaled_reward, dtype=torch.float32)

            return_ends = env_done
            if config.life_loss_ends_return:
                lives = _info_array(infos, "lives", num_envs)
                return_ends = env_done | (lives < prev_lives)
                prev_lives = lives
            buf_dones[step] = torch.as_tensor(return_ends, dtype=torch.float32)

            reset_after = env_done | autoreset_row
            buf_reset_after[step] = reset_after
            hidden = new_hidden
            if reset_after.any():
                keep = torch.as_tensor(~reset_after, device=device).view(
                    1, num_envs, 1
                )
                hidden = hidden * keep.to(hidden.dtype)
            done = env_done
            if "idle" in infos:
                idle = infos["idle"].astype(bool)
            else:
                idle = np.zeros(num_envs, dtype=bool)

            ep_returns += reward
            ep_lengths += 1

            cur_dots = _info_array(infos, "dots_eaten", num_envs)
            cur_ghosts = _info_array(infos, "ghosts_eaten", num_envs)
            cur_level = _info_array(infos, "level_display", num_envs)
            if cur_level is None:
                cur_level = _info_array(infos, "level", num_envs)
            if cur_level is None:
                cur_level = np.zeros(num_envs, dtype=np.int64)
            dots_delta = np.where(cur_dots >= prev_dots, cur_dots - prev_dots, cur_dots)
            ghost_delta = np.where(cur_ghosts >= prev_ghosts, cur_ghosts - prev_ghosts, cur_ghosts)
            played = ~skip_row
            ep_dots += dots_delta * played
            ep_ghosts += ghost_delta * played
            ep_levels_cleared += np.maximum(0, cur_level - prev_level) * played
            ep_highest_level = np.maximum(ep_highest_level, cur_level)
            prev_dots, prev_ghosts, prev_level = cur_dots, cur_ghosts, cur_level

            practice_start = _info_array(infos, "practice_start", num_envs)
            if practice_start is None:
                practice_start = np.zeros(num_envs, dtype=np.int64)
            final_infos = infos.get("final_info")
            for i in range(num_envs):
                if not env_done[i]:
                    continue
                fi = final_infos[i] if final_infos is not None else None
                final_score = (
                    fi.get("score") if fi else infos.get("score", [0] * num_envs)[i]
                )
                final_level = (
                    fi.get("level_display", fi.get("level")) if fi else int(cur_level[i])
                )
                highest = max(int(ep_highest_level[i]), int(final_level or 0))
                record = {
                    "type": "episode",
                    "step": global_step,
                    "env": i,
                    "return": float(ep_returns[i]),
                    "score": int(final_score or 0),
                    "level": int(final_level or 0),
                    "highest_level": highest,
                    "levels_cleared": int(ep_levels_cleared[i]),
                    "dots_eaten": int(ep_dots[i]),
                    "ghosts_eaten": int(ep_ghosts[i]),
                    "length": int(ep_lengths[i]),
                    "practice_start": bool(practice_start[i]),
                }
                if "cleared" in infos:
                    record["cleared"] = int(infos["cleared"][i])
                if "lives" in infos:
                    record["lives"] = int(infos["lives"][i])
                if log_fn is not None:
                    log_fn(record)
                ep_returns[i] = 0.0
                ep_lengths[i] = 0
                ep_dots[i] = 0
                ep_ghosts[i] = 0
                ep_levels_cleared[i] = 0
                ep_highest_level[i] = 0
                if practice_start[i]:
                    continue
                recent_returns.append(record["return"])
                recent_scores.append(record["score"])
                recent_levels.append(record["highest_level"])
                recent_dots.append(record["dots_eaten"])
                recent_ghosts.append(record["ghosts_eaten"])
                recent_cleared.append(record["levels_cleared"])

        with torch.no_grad():
            next_value, _ = model.get_value_step(_obs_to_tensor(next_obs, device), hidden)
            next_value = next_value.cpu()
        advantages = compute_gae(
            buf_rewards, buf_values, buf_dones, next_value, config.gamma, config.gae_lambda
        )
        returns = advantages + buf_values

        valid = ~buf_skip
        flat_adv = advantages[valid]
        flat_ret = returns[valid]
        if flat_adv.numel() > 0 and flat_ret.var() > 0:
            explained = (1 - flat_adv.var() / flat_ret.var()).item()
        else:
            explained = 0.0

        chunks = [
            (env_id, start)
            for env_id in range(num_envs)
            for start in range(0, steps_per_update, config.sequence_length)
        ]
        pg_losses, v_losses, entropy_losses, kls = [], [], [], []
        for _ in range(config.update_epochs):
            order = np.random.permutation(len(chunks))
            for mb in np.array_split(order, config.num_minibatches):
                if len(mb) == 0:
                    continue
                env_ids = np.array([chunks[int(index)][0] for index in mb])
                starts = np.array([chunks[int(index)][1] for index in mb])
                length = config.sequence_length
                mb_obs = torch.stack(
                    [
                        buf_obs[start : start + length, env_id]
                        for start, env_id in zip(starts, env_ids, strict=True)
                    ],
                    dim=0,
                ).to(device)
                mb_hidden = torch.stack(
                    [
                        buf_hidden[start, :, env_id, :]
                        for start, env_id in zip(starts, env_ids, strict=True)
                    ],
                    dim=1,
                ).to(device)
                mb_reset = torch.as_tensor(
                    np.stack(
                        [
                            buf_reset_after[start : start + length, env_id]
                            for start, env_id in zip(starts, env_ids, strict=True)
                        ],
                        axis=0,
                    ),
                    dtype=torch.bool,
                    device=device,
                )
                mb_actions = torch.stack(
                    [
                        buf_actions[start : start + length, env_id]
                        for start, env_id in zip(starts, env_ids, strict=True)
                    ],
                    dim=0,
                ).to(device)
                mb_oldlogprobs = torch.stack(
                    [
                        buf_logprobs[start : start + length, env_id]
                        for start, env_id in zip(starts, env_ids, strict=True)
                    ],
                    dim=0,
                ).to(device)
                mb_advantages = torch.stack(
                    [
                        advantages[start : start + length, env_id]
                        for start, env_id in zip(starts, env_ids, strict=True)
                    ],
                    dim=0,
                ).to(device)
                mb_returns = torch.stack(
                    [
                        returns[start : start + length, env_id]
                        for start, env_id in zip(starts, env_ids, strict=True)
                    ],
                    dim=0,
                ).to(device)
                mb_mask = torch.as_tensor(
                    np.stack(
                        [
                            valid[start : start + length, env_id]
                            for start, env_id in zip(starts, env_ids, strict=True)
                        ],
                        axis=0,
                    ),
                    dtype=torch.bool,
                    device=device,
                )
                if not mb_mask.any():
                    continue
                logits, newvalues, _ = model.sequence(mb_obs, mb_hidden, mb_reset)
                dist = Categorical(logits=logits)
                newlogprob = dist.log_prob(mb_actions)
                entropy = dist.entropy()
                mask = mb_mask
                adv = mb_advantages[mask]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                logratio = newlogprob[mask] - mb_oldlogprobs[mask]
                ratio = logratio.exp()
                pg_loss1 = -adv * ratio
                pg_loss2 = -adv * torch.clamp(
                    ratio, 1 - config.clip_coef, 1 + config.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                v_loss = 0.5 * ((newvalues[mask] - mb_returns[mask]) ** 2).mean()
                entropy_loss = entropy[mask].mean()
                loss = config.vf_coef * v_loss
                if update > config.critic_warmup:
                    loss = loss + pg_loss - config.ent_coef * entropy_loss
                optimizer.zero_grad()
                loss.backward()
                if update <= config.critic_warmup:
                    # The encoder and GRU are shared, so training them would change the play.
                    for name, param in model.named_parameters():
                        if not name.startswith("critic."):
                            param.grad = None
                nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                entropy_losses.append(entropy_loss.item())
                kls.append((ratio - 1 - logratio).mean().item())

        stats = {
            "type": "update",
            "step": global_step,
            "sps": int(global_step / max(time.perf_counter() - start_time, 1e-9)),
            "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "v_loss": float(np.mean(v_losses)) if v_losses else 0.0,
            "entropy": float(np.mean(entropy_losses)) if entropy_losses else 0.0,
            "kl": float(np.mean(kls[-config.num_minibatches :])) if kls else 0.0,
            "explained_variance": explained,
            "mean_return": float(np.mean(recent_returns)) if recent_returns else 0.0,
            "mean_score": float(np.mean(recent_scores)) if recent_scores else 0.0,
            "mean_highest_level": float(np.mean(recent_levels)) if recent_levels else 0.0,
            "max_highest_level": float(np.max(recent_levels)) if recent_levels else 0.0,
            "mean_dots_eaten": float(np.mean(recent_dots)) if recent_dots else 0.0,
            "mean_ghosts_eaten": float(np.mean(recent_ghosts)) if recent_ghosts else 0.0,
            "mean_levels_cleared": float(np.mean(recent_cleared)) if recent_cleared else 0.0,
        }
        if normalizer is not None:
            stats["reward_mean"] = float(normalizer.mean)
            stats["reward_std"] = float(np.sqrt(normalizer.var))
        stats.update(extra_stats)
        if log_fn is not None:
            log_fn(stats)
        if on_update is not None:
            on_update(global_step, stats)
        if on_checkpoint is not None and global_step - last_checkpoint >= checkpoint_every:
            last_checkpoint = global_step
            if on_checkpoint(global_step, model, config) is True:
                break

    if on_checkpoint is not None and global_step > last_checkpoint:
        on_checkpoint(global_step, model, config)
    env.close()
    return model


def save_checkpoint(
    path: str,
    model: RecurrentActorCritic,
    config: RecurrentPPOConfig,
    *,
    meta: dict[str, Any] | None = None,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "meta": meta or {},
        },
        path,
    )


def load_checkpoint(
    path: str, device: str = "cpu"
) -> tuple[RecurrentActorCritic, RecurrentPPOConfig, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    meta = dict(ckpt.get("meta", {}))
    config_data = ckpt.get("config", {})
    known = {field.name for field in fields(RecurrentPPOConfig)}
    config_kwargs = {key: value for key, value in config_data.items() if key in known}
    config = RecurrentPPOConfig(**config_kwargs)
    if not meta.get("recurrent", False):
        raise ValueError("checkpoint is not a recurrent PPO checkpoint")
    if "obs_shape" not in meta or "n_actions" not in meta:
        raise ValueError("recurrent checkpoint meta needs obs_shape and n_actions")
    obs_space = gym.spaces.Box(
        -np.inf, np.inf, shape=tuple(meta["obs_shape"]), dtype=np.float32
    )
    hidden_size = int(meta.get("hidden_size", config.hidden_size))
    num_layers = int(meta.get("num_layers", config.num_layers))
    model = RecurrentActorCritic(
        obs_space,
        int(meta["n_actions"]),
        hidden_size=hidden_size,
        num_layers=num_layers,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, config, meta


def widen_inputs(state_dict: dict[str, Any], size: int) -> dict[str, Any]:
    """Weights of a recurrent model for a wider vector view whose new values are at the end.

    The extra input columns of the first encoder layer start at zero, so the model plays
    the same until they are trained.
    """
    wide = dict(state_dict)
    name = "encoder.0.weight"
    weight = wide[name]
    old_size = int(weight.shape[1])
    if size < old_size:
        raise ValueError(f"cannot narrow recurrent inputs from {old_size} to {size}")
    if size == old_size:
        return wide
    added = weight.new_zeros(weight.shape[0], size - old_size)
    wide[name] = torch.cat([weight, added], dim=1)
    return wide


def greedy_action(
    model: RecurrentActorCritic,
    obs: Any,
    hidden: torch.Tensor | None = None,
    device: str = "cpu",
) -> tuple[int, torch.Tensor]:
    """Greedy action and next hidden state for one observation."""
    target = torch.device(device)
    model = model.to(target)
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=target).reshape(1, -1)
    if hidden is None:
        hidden = model.initial_hidden(1, device=target)
    else:
        hidden = hidden.to(target)
    with torch.no_grad():
        logits, _, new_hidden = model.step(obs_t, hidden)
    return int(logits.argmax(dim=-1).item()), new_hidden


def evaluate_policy(
    model: RecurrentActorCritic,
    env: gym.Env,
    seeds: list[int],
    *,
    max_steps: int = 30_000,
    device: str = "cpu",
) -> dict[str, Any]:
    """Play greedy episodes with hidden state reset at each reset and report clears."""
    rows = []
    model.eval()
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        hidden = model.initial_hidden(1, device=device)
        steps = 0
        base_level = int(info.get("level_display", info.get("level", 0)) or 0)
        lives = int(info.get("lives", 3) or 0)
        lives_lost = 0
        cleared = 0
        score = int(info.get("score", 0) or 0)
        while steps < max_steps:
            action, hidden = greedy_action(model, obs, hidden, device=device)
            obs, _, terminated, truncated, info = env.step(action)
            steps += 1
            new_lives = int(info.get("lives", lives) or 0)
            if new_lives < lives:
                lives_lost += lives - new_lives
            lives = new_lives
            score = int(info.get("score", score) or 0)
            level = int(info.get("level_display", info.get("level", base_level)) or base_level)
            if level > base_level:
                cleared = 1
                break
            if terminated or truncated:
                break
        rows.append(
            {
                "seed": seed,
                "level": base_level,
                "cleared": cleared,
                "steps": steps,
                "lives": lives,
                "lives_lost": lives_lost,
                "score": score,
            }
        )
    games = len(rows)
    cleared_count = sum(row["cleared"] for row in rows)
    return {
        "episodes": rows,
        "games": games,
        "cleared": cleared_count,
        "clear_rate": cleared_count / max(1, games),
        "mean_lives_lost": float(np.mean([row["lives_lost"] for row in rows])) if rows else 0.0,
        "mean_steps": float(np.mean([row["steps"] for row in rows])) if rows else 0.0,
    }
