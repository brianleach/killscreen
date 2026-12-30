"""Spatial prior/value model used by the L21+ Rust search prototype.

Input is the Rust-computed feature vector: four 31x28 planes (walls, dots/energizers,
Pac-Man, ghosts) followed by 13 normalized scalars (eight state fields and a one-hot last
played action). The policy head gives action priors; the value head predicts survival times
progress.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from killscreen.env import resolve_game

GRID_CHANNELS = 4
SCALAR_NAMES = (
    "level",
    "level_substate",
    "death_flag",
    "dots_eaten",
    "dots_remaining",
    "ghosts_eaten",
    "lives",
    "score",
)
SCALAR_DIM = 130


def grid_shape(game_name: str = "pacman") -> tuple[int, int]:
    spec = resolve_game(game_name).text
    assert spec is not None
    return spec.grid_height, spec.grid_width


def spatial_dim(game_name: str = "pacman") -> int:
    height, width = grid_shape(game_name)
    return GRID_CHANNELS * height * width


def survival_progress_values(
    states: np.ndarray, keys: list[str] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row survival-to-clear and progress targets from one recorded game.

    Returns `(survive, value)` where `survive` is 1 when no death occurs after the row and
    the game cleared, and `value = survive * (0.5 + 0.5 * progress)`.
    """
    names = [str(k) for k in keys]
    index = {name: i for i, name in enumerate(names)}
    rows = len(states) - 1
    level = np.asarray(states[:, index["level"]], dtype=np.int64)
    lives = np.asarray(states[:, index["lives"]], dtype=np.int64)
    death_flag = np.asarray(states[:, index["death_flag"]], dtype=np.int64)
    dots = np.asarray(states[:, index["dots_remaining"]], dtype=np.float32)
    cleared = bool(level[-1] > level[0])
    death_starts = np.flatnonzero((death_flag[1:] != 0) & (death_flag[:-1] == 0))
    survive = np.ones(rows, dtype=np.float32)
    for start in death_starts:
        survive[: int(start) + 1] = 0.0
    if not cleared:
        survive[:] = 0.0
    initial = max(float(dots[0]), 1.0)
    progress = np.clip(1.0 - dots[:rows] / initial, 0.0, 1.0)
    value = survive * (0.5 + 0.5 * progress)
    # A life loss is visible in `lives` too; keep any row before a decrease at zero.
    for at in np.flatnonzero(np.diff(lives) < 0):
        survive[: int(at) + 1] = 0.0
    value = survive * (0.5 + 0.5 * progress)
    return survive, value.astype(np.float32)


class SpatialPriorValue(nn.Module):
    def __init__(
        self,
        height: int = 31,
        width: int = 28,
        scalar_dim: int = SCALAR_DIM,
        channels: int = 16,
        hidden: int = 256,
    ) -> None:
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.scalar_dim = int(scalar_dim)
        self.channels = int(channels)
        self.hidden = int(hidden)
        self.spatial_dim = GRID_CHANNELS * self.height * self.width
        self.spatial = nn.Sequential(
            nn.Conv2d(GRID_CHANNELS, channels, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            probe = torch.zeros(1, GRID_CHANNELS, self.height, self.width)
            spatial_out = self.spatial(probe).shape[1]
        self.spatial_fc = nn.Sequential(nn.Linear(spatial_out, hidden), nn.ReLU())
        self.scalar_fc = nn.Sequential(
            nn.Linear(self.scalar_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(nn.Linear(hidden + 64, hidden), nn.ReLU())
        self.policy = nn.Linear(hidden, 5)
        self.value = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grid = obs[:, : self.spatial_dim].reshape(-1, GRID_CHANNELS, self.height, self.width)
        scalars = obs[:, self.spatial_dim :]
        spatial = self.spatial_fc(self.spatial(grid))
        state = self.scalar_fc(scalars)
        hidden = self.trunk(torch.cat([spatial, state], dim=1))
        return self.policy(hidden), self.value(hidden).squeeze(-1)


def save_spatial_prior(path: str | Path, model: SpatialPriorValue, meta: dict[str, Any]) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "height": model.height,
                "width": model.width,
                "scalar_dim": model.scalar_dim,
                "channels": model.channels,
                "hidden": model.hidden,
            },
            "meta": meta,
        },
        path,
    )


def load_spatial_prior(
    path: str | Path, device: str = "cpu"
) -> tuple[SpatialPriorValue, dict[str, Any]]:
    checkpoint = torch.load(str(path), map_location=device, weights_only=True)
    config = dict(checkpoint["config"])
    state = checkpoint["state_dict"]
    config.setdefault("channels", int(state["spatial.0.weight"].shape[0]))
    config.setdefault("hidden", int(state["policy.weight"].shape[1]))
    model = SpatialPriorValue(**config).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, checkpoint.get("meta", {})


def make_prior_value_callback(model: SpatialPriorValue, device: str = "cpu"):
    """Callback for `PySim.gumbel_action_with_model(payload_bytes, last_action)`."""

    def callback(payload: bytes, last_action: int) -> tuple[list[float], float]:
        del last_action
        values = np.frombuffer(payload, dtype=np.float32)
        obs = torch.from_numpy(values).to(device).unsqueeze(0)
        with torch.no_grad():
            logits, value = model(obs)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy().astype(float).tolist()
            scalar = float(value[0].item())
        return probs, scalar

    return callback
