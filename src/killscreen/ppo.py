"""Single-file CleanRL-style PPO.

Decoupled from the Killscreen env package: this module only knows Gymnasium
vector envs (Box pixel observations, a Dict with "pixels" and "ram", or a
plain float vector) and PyTorch. Any pipeline can drive it with its own env factory.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


@dataclass
class PPOConfig:
    total_timesteps: int = 2_000_000
    learning_rate: float = 2.5e-4
    num_steps: int = 128
    update_epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    anneal_lr: bool = True
    # Cut returns at every lost life, so dying costs all that could still be
    # earned. The env plays on; it must report "lives" in its infos.
    life_loss_ends_return: bool = False
    # Updates at the start that train the critic alone, for resumed weights whose critic
    # learned another reward.
    critic_warmup: int = 0
    seed: int = 1
    device: str = "auto"


class _Encoder(nn.Module):
    """Small nature-CNN over stacked frames, optionally with RAM features, or a
    two-layer net when the observation is a plain vector."""

    def __init__(self, obs_space: gym.Space, features_dim: int = 512) -> None:
        super().__init__()
        self.ram_dim = 0
        self.conv: nn.Module | None = None
        if len(obs_space.shape or ()) == 1:
            self.fc = nn.Sequential(
                nn.Linear(obs_space.shape[0], 256),
                nn.ReLU(),
                nn.Linear(256, features_dim),
                nn.ReLU(),
            )
            return
        if isinstance(obs_space, gym.spaces.Dict):
            pixel_space = obs_space["pixels"]
            self.ram_dim = int(np.prod(obs_space["ram"].shape))
        else:
            pixel_space = obs_space
        channels, height, width = pixel_space.shape
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            conv_out = self.conv(torch.zeros(1, channels, height, width)).shape[1]
        self.fc = nn.Sequential(
            nn.Linear(conv_out + self.ram_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
        if isinstance(obs, dict):
            pixels = obs["pixels"].float() / 255.0
            features = self.conv(pixels)
            return self.fc(torch.cat([features, obs["ram"].float()], dim=1))
        if self.conv is None:
            return self.fc(obs)
        return self.fc(self.conv(obs.float() / 255.0))


class ActorCritic(nn.Module):
    def __init__(self, obs_space: gym.Space, n_actions: int) -> None:
        super().__init__()
        self.actor = nn.Sequential(_Encoder(obs_space), nn.Linear(512, n_actions))
        self.critic = nn.Sequential(_Encoder(obs_space), nn.Linear(512, 1))
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def get_value(self, obs: Any) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self, obs: Any, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(obs).squeeze(-1)


class _ResidualBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.fc2 = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.relu(self.norm1(self.fc1(x)))
        y = self.norm2(self.fc2(y))
        return torch.relu(x + y)


class _ResidualEncoder(nn.Module):
    def __init__(
        self,
        obs_space: gym.Space,
        features_dim: int = 512,
        width: int = 384,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        if len(obs_space.shape or ()) != 1:
            raise ValueError("the residual encoder needs a flat vector observation")
        self.input = nn.Linear(obs_space.shape[0], width)
        self.input_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList([_ResidualBlock(width) for _ in range(blocks)])
        self.output = nn.Linear(width, features_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.input_norm(self.input(obs)))
        for block in self.blocks:
            x = block(x)
        return self.output(x)


class ResidualActorCritic(nn.Module):
    """Separate residual-MLP actor and critic, for testing capacity on vector views."""

    def __init__(self, obs_space: gym.Space, n_actions: int) -> None:
        super().__init__()
        self.actor = nn.Sequential(_ResidualEncoder(obs_space), nn.Linear(512, n_actions))
        self.critic = nn.Sequential(_ResidualEncoder(obs_space), nn.Linear(512, 1))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def get_value(self, obs: Any) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self, obs: Any, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(obs).squeeze(-1)


class _HybridEncoder(nn.Module):
    def __init__(
        self,
        obs_space: gym.Space,
        features_dim: int = 512,
        vector_dim: int = 300,
        spatial_shape: tuple[int, int, int] = (4, 31, 28),
    ) -> None:
        super().__init__()
        self.vector_dim = int(vector_dim)
        self.spatial_shape = tuple(int(v) for v in spatial_shape)
        channels, height, width = self.spatial_shape
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            spatial_out = self.spatial(torch.zeros(1, channels, height, width)).shape[1]
        self.spatial_fc = nn.Sequential(nn.Linear(spatial_out, 256), nn.ReLU())
        self.vector_fc = nn.Sequential(
            nn.Linear(self.vector_dim, 256),
            nn.ReLU(),
            nn.Linear(256, features_dim),
            nn.ReLU(),
        )
        self.fc = nn.Sequential(nn.Linear(256 + features_dim, features_dim), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        vector = obs[:, : self.vector_dim]
        spatial = obs[:, self.vector_dim :].reshape(-1, *self.spatial_shape)
        return self.fc(
            torch.cat([self.spatial_fc(self.spatial(spatial)), self.vector_fc(vector)], dim=1)
        )


class HybridActorCritic(nn.Module):
    """Actor and critic over the 300-value vector plus a 4x31x28 spatial grid."""

    def __init__(
        self,
        obs_space: gym.Space,
        n_actions: int,
        vector_dim: int = 300,
        spatial_shape: tuple[int, int, int] = (4, 31, 28),
    ) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            _HybridEncoder(obs_space, 512, vector_dim, spatial_shape),
            nn.Linear(512, n_actions),
        )
        self.critic = nn.Sequential(
            _HybridEncoder(obs_space, 512, vector_dim, spatial_shape),
            nn.Linear(512, 1),
        )
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def get_value(self, obs: Any) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self, obs: Any, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(obs).squeeze(-1)


def auto_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _info_array(infos: dict[str, Any], key: str, num_envs: int) -> np.ndarray | None:
    values = infos.get(key)
    if values is None:
        return None
    return np.array([0 if v is None else v for v in values], dtype=np.int64)


def _obs_to_tensor(obs: Any, device: torch.device) -> Any:
    if isinstance(obs, dict):
        return {k: torch.as_tensor(v, device=device) for k, v in obs.items()}
    return torch.as_tensor(obs, device=device)


def _batch_obs(obs: Any, device: torch.device) -> Any:
    if isinstance(obs, dict):
        return {k: _obs_to_tensor(v, device) for k, v in obs.items()}
    return _obs_to_tensor(obs, device)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> torch.Tensor:
    """GAE over (num_steps, num_envs) rollouts; dones[t] is the done returned by step t."""
    advantages = torch.zeros_like(rewards)
    lastgaelam = torch.zeros_like(next_value)
    nextvalues = next_value
    for t in reversed(range(len(rewards))):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * nextvalues * nonterminal - values[t]
        lastgaelam = delta + gamma * gae_lambda * nonterminal * lastgaelam
        advantages[t] = lastgaelam
        nextvalues = values[t]
    return advantages


def train(
    env_fn: Callable[[], gym.vector.VectorEnv],
    config: PPOConfig,
    *,
    on_update: Callable[[int, dict[str, Any]], None] | None = None,
    on_checkpoint: Callable[[int, ActorCritic, PPOConfig], bool | None] | None = None,
    checkpoint_every: int = 250_000,
    log_fn: Callable[[dict[str, Any]], None] | None = None,
    init_state_dict: dict[str, Any] | None = None,
) -> ActorCritic:
    """Train PPO on a vector env built by env_fn.

    The env must use NEXT_STEP autoreset, the Gymnasium default.

    Episode metrics are read from the env's info dicts: score, level,
    dots_eaten, ghosts_eaten, dots_remaining. Episode return is the sum of
    env rewards. Calls on_checkpoint(global_step, model, config) every
    checkpoint_every timesteps, and ends the run early if that returns True;
    on_update(global_step, stats) per update; log_fn(record) for JSONL logging.
    """
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = torch.device(auto_device() if config.device == "auto" else config.device)
    env = env_fn()
    num_envs = env.num_envs
    batch_size = config.num_steps * num_envs
    n_updates = config.total_timesteps // batch_size

    model = ActorCritic(env.single_observation_space, env.single_action_space.n).to(device)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)

    obs, infos = env.reset(seed=config.seed)
    next_obs = obs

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

    def rollout(space: gym.Space) -> torch.Tensor:
        dtype = torch.uint8 if space.dtype == np.uint8 else torch.float32
        return torch.zeros((config.num_steps, num_envs, *space.shape), dtype=dtype)

    obs_space = env.single_observation_space
    if isinstance(obs_space, gym.spaces.Dict):
        buf_obs: Any = {k: rollout(v) for k, v in obs_space.spaces.items()}
    else:
        buf_obs = rollout(obs_space)
    buf_actions = torch.zeros((config.num_steps, num_envs), dtype=torch.long)
    buf_logprobs = torch.zeros((config.num_steps, num_envs))
    buf_rewards = torch.zeros((config.num_steps, num_envs))
    buf_dones = torch.zeros((config.num_steps, num_envs))
    buf_values = torch.zeros((config.num_steps, num_envs))
    # NEXT_STEP autoreset ignores the action on the step after a done, so those
    # rows are not real transitions and must not be trained on.
    buf_is_reset = np.zeros((config.num_steps, num_envs), dtype=bool)
    done = np.zeros(num_envs, dtype=bool)
    # Envs may mark observations where no move counts with "idle" in their infos. Those rows
    # are not trained on either.
    idle = np.zeros(num_envs, dtype=bool)

    for update in range(1, n_updates + 1):
        if config.anneal_lr:
            frac = 1.0 - (update - 1.0) / n_updates
            optimizer.param_groups[0]["lr"] = frac * config.learning_rate

        for step in range(config.num_steps):
            global_step += num_envs
            buf_obs_step = _obs_to_tensor(next_obs, device)
            with torch.no_grad():
                action, logprob, _, value = model.get_action_and_value(buf_obs_step)
            if isinstance(buf_obs, dict):
                for k in buf_obs:
                    buf_obs[k][step] = torch.as_tensor(next_obs[k])
            else:
                buf_obs[step] = torch.as_tensor(next_obs)
            buf_actions[step] = action.cpu()
            buf_logprobs[step] = logprob.cpu()
            buf_values[step] = value.cpu()
            buf_is_reset[step] = done | idle

            next_obs, reward, terminations, truncations, infos = env.step(action.cpu().numpy())
            done = np.logical_or(terminations, truncations)
            if "idle" in infos:
                idle = infos["idle"].astype(bool)
            buf_rewards[step] = torch.as_tensor(reward, dtype=torch.float32)
            cut = truncations & ~terminations
            if cut.any():
                # The game would have gone on, so what the critic expects of it still counts.
                with torch.no_grad():
                    beyond = model.get_value(_obs_to_tensor(next_obs, device)).cpu()
                buf_rewards[step] += config.gamma * beyond * torch.as_tensor(cut)
            return_ends = done
            if config.life_loss_ends_return:
                lives = _info_array(infos, "lives", num_envs)
                return_ends = done | (lives < prev_lives)
                prev_lives = lives
            buf_dones[step] = torch.as_tensor(return_ends, dtype=torch.float32)

            ep_returns += reward
            ep_lengths += 1

            # Track per-level counters (dots_eaten / ghosts_eaten reset on new
            # level / new energizer, so negative deltas mean a reset).
            cur_dots = _info_array(infos, "dots_eaten", num_envs)
            cur_ghosts = _info_array(infos, "ghosts_eaten", num_envs)
            cur_level = _info_array(infos, "level_display", num_envs)
            if cur_level is None:
                cur_level = _info_array(infos, "level", num_envs)
            if cur_level is None:
                cur_level = np.zeros(num_envs, dtype=np.int64)
            dots_delta = np.where(cur_dots >= prev_dots, cur_dots - prev_dots, cur_dots)
            ghost_delta = np.where(cur_ghosts >= prev_ghosts, cur_ghosts - prev_ghosts, cur_ghosts)
            # A reset row compares two episodes, and a practice start begins
            # with dots already eaten, so nothing there was earned.
            played = ~buf_is_reset[step]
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
                if not done[i]:
                    continue
                fi = final_infos[i] if final_infos is not None else None
                final_score = fi.get("score") if fi else infos.get("score", [0] * num_envs)[i]
                final_level = fi.get("level_display", fi.get("level")) if fi else int(cur_level[i])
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
            next_value = model.get_value(_obs_to_tensor(next_obs, device)).cpu()
        advantages = compute_gae(
            buf_rewards, buf_values, buf_dones, next_value, config.gamma, config.gae_lambda
        )
        returns = advantages + buf_values

        flat_obs = (
            {k: v.reshape((-1, *v.shape[2:])) for k, v in buf_obs.items()}
            if isinstance(buf_obs, dict)
            else buf_obs.reshape((-1, *buf_obs.shape[2:]))
        )
        flat_actions = buf_actions.reshape(-1)
        flat_logprobs = buf_logprobs.reshape(-1)
        flat_advantages = advantages.reshape(-1)
        flat_returns = returns.reshape(-1)

        pg_losses, v_losses, entropy_losses, kls = [], [], [], []
        indices = np.flatnonzero(~buf_is_reset.reshape(-1))
        explained = 1 - (flat_advantages[indices].var() / flat_returns[indices].var()).item()
        for _ in range(config.update_epochs):
            np.random.shuffle(indices)
            for mb in np.array_split(indices, config.num_minibatches):
                mb_obs = (
                    {k: v[mb] for k, v in flat_obs.items()}
                    if isinstance(flat_obs, dict)
                    else flat_obs[mb]
                )
                mb_obs = _batch_obs(mb_obs, device)
                _, newlogprob, entropy, newvalue = model.get_action_and_value(
                    mb_obs, flat_actions[mb].to(device)
                )
                logratio = newlogprob - flat_logprobs[mb].to(device)
                ratio = logratio.exp()
                mb_adv = flat_advantages[mb].to(device)
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - config.clip_coef, 1 + config.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                v_loss = 0.5 * ((newvalue - flat_returns[mb].to(device)) ** 2).mean()
                entropy_loss = entropy.mean()
                loss = config.vf_coef * v_loss
                if update > config.critic_warmup:
                    loss = loss + pg_loss - config.ent_coef * entropy_loss
                optimizer.zero_grad()
                loss.backward()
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
            "pg_loss": float(np.mean(pg_losses)),
            "v_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropy_losses)),
            "kl": float(np.mean(kls[-config.num_minibatches :])),
            "explained_variance": explained,
            "mean_return": float(np.mean(recent_returns)) if recent_returns else 0.0,
            "mean_score": float(np.mean(recent_scores)) if recent_scores else 0.0,
            "mean_highest_level": float(np.mean(recent_levels)) if recent_levels else 0.0,
            "max_highest_level": float(np.max(recent_levels)) if recent_levels else 0.0,
            "mean_dots_eaten": float(np.mean(recent_dots)) if recent_dots else 0.0,
            "mean_ghosts_eaten": float(np.mean(recent_ghosts)) if recent_ghosts else 0.0,
            "mean_levels_cleared": float(np.mean(recent_cleared)) if recent_cleared else 0.0,
        }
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


class NetsByTurn(nn.Module):
    """Several trained nets played as one, each from its own part of a Dict observation.

    `obs["turn"]` says who picks the action: 1 for the first net, 2 for the second and so on, and
    0 for nobody, which gives action 0. A net reads only as many values as it was trained
    with, so a view may gain values at its end.
    """

    def __init__(self, shapes: dict[str, list[int]], n_actions: int) -> None:
        super().__init__()
        self.shapes = shapes
        self.nets = nn.ModuleDict(
            {
                name: ActorCritic(gym.spaces.Box(-np.inf, np.inf, tuple(shape)), n_actions)
                for name, shape in shapes.items()
            }
        )
        self.n_actions = n_actions

    def actor(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        turn = obs["turn"][:, 0]
        logits = nn.functional.one_hot(torch.zeros_like(turn).long(), self.n_actions).float()
        for i, (name, net) in enumerate(self.nets.items(), start=1):
            rows = turn == i
            if rows.any():
                logits[rows] = net.actor(obs[name][rows, : self.shapes[name][0]])
        return logits


def join_checkpoints(paths: dict[str, str], out: str) -> None:
    """Save checkpoints of plain-vector nets as one that plays them by turn, in the order
    given. `paths` maps each one's obs_mode to its file; the first gives the env settings. A
    second net for the same view goes under that obs_mode with "later_" before it."""
    parts = {n: torch.load(p, map_location="cpu", weights_only=True) for n, p in paths.items()}
    first = next(iter(parts.values()))["meta"]
    for name, part in parts.items():
        meta = part["meta"]
        view = name.removeprefix("later_")
        if meta["obs_mode"] != view:
            raise ValueError(f"{paths[name]} plays from {meta['obs_mode']}, not {view}")
        for key in ("game", "frame_skip", "n_actions"):
            if meta[key] != first[key]:
                raise ValueError(f"{paths[name]} has {key}={meta[key]}, the first {first[key]}")
    torch.save(
        {
            "model_state_dict": {
                f"nets.{name}.{key}": weights
                for name, part in parts.items()
                for key, weights in part["model_state_dict"].items()
            },
            "config": {name: part["config"] for name, part in parts.items()},
            "meta": first
            | {
                "obs_mode": "+".join(parts),
                "obs_shape": {name: part["meta"]["obs_shape"] for name, part in parts.items()},
            },
        },
        out,
    )


def save_checkpoint(
    path: str,
    model: ActorCritic,
    config: PPOConfig,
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
) -> tuple[ActorCritic | ResidualActorCritic | NetsByTurn, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    meta = ckpt.get("meta", {})
    # Checkpoints from before this setting were trained on nearest-pixel frames.
    meta.setdefault("downscale", "nearest")
    # And those from before this one were trained on steps of a fixed length.
    meta.setdefault("until_ready", False)
    encoder = meta.get("encoder", "mlp")
    if isinstance(meta["obs_shape"], dict):
        model = NetsByTurn(meta["obs_shape"], meta["n_actions"]).to(device)
    elif encoder == "residual":
        model = ResidualActorCritic(_space_from_meta(meta), meta["n_actions"]).to(device)
    elif encoder == "hybrid":
        model = HybridActorCritic(
            _space_from_meta(meta),
            meta["n_actions"],
            vector_dim=int(meta["vector_dim"]),
            spatial_shape=tuple(int(v) for v in meta["spatial_shape"]),
        ).to(device)
    else:
        model = ActorCritic(_space_from_meta(meta), meta["n_actions"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, meta


def widen_inputs(state_dict: dict[str, Any], size: int) -> dict[str, Any]:
    """Weights of a vector-view model for a view with values added at the end. The new
    inputs start at zero weight, so it plays the same until it is trained."""
    wide = dict(state_dict)
    for name in ("actor.0.fc.0.weight", "critic.0.fc.0.weight"):
        weight = wide[name]
        added = weight.new_zeros(weight.shape[0], size - weight.shape[1])
        wide[name] = torch.cat([weight, added], dim=1)
    return wide


def _space_from_meta(meta: dict[str, Any]) -> gym.Space:
    obs_shape = meta["obs_shape"]
    if len(obs_shape) == 1:
        return gym.spaces.Box(-np.inf, np.inf, shape=tuple(obs_shape), dtype=np.float32)
    if meta["obs_mode"] == "pixels":
        return gym.spaces.Box(0, 255, shape=tuple(obs_shape), dtype=np.uint8)
    return gym.spaces.Dict(
        {
            "pixels": gym.spaces.Box(0, 255, shape=tuple(obs_shape), dtype=np.uint8),
            "ram": gym.spaces.Box(0.0, 1.0, shape=(meta["ram_dim"],), dtype=np.float32),
        }
    )


def greedy_action(model: ActorCritic | NetsByTurn, obs: Any, device: str = "cpu") -> int:
    with torch.no_grad():
        obs_t = _obs_to_tensor(obs, torch.device(device))
        logits = model.actor(
            obs_t.unsqueeze(0)
            if not isinstance(obs_t, dict)
            else {k: v.unsqueeze(0) for k, v in obs_t.items()}
        )
        return int(logits.argmax(dim=-1).item())
