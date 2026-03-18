"""Standalone inference for the dogfight model (bypasses RLlib runtime)."""

import numpy as np
import torch

from models.dogfight_model import DogfightModel
from env.dogfight_env import (
    OWN_DIM, FRIENDLY_DIM, ENEMY_DIM,
    MAX_FRIENDLY_SLOTS, MAX_ENEMY_SLOTS,
)

_MIN_LOG_STD = -5.0
_MAX_LOG_STD = 2.0
_INF_LOG_STD_CAP = 0.10


def _squash(raw: torch.Tensor, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    t = torch.tanh(raw)
    action = (high + low) / 2 + (high - low) / 2 * t.cpu().numpy()
    return np.clip(action, low, high).astype(np.float32)


def _make_obs_space():
    import gymnasium as gym
    return gym.spaces.Dict({
        "own": gym.spaces.Box(-1, 1, (OWN_DIM,), np.float32),
        "friendlies": gym.spaces.Box(-1, 1, (MAX_FRIENDLY_SLOTS, FRIENDLY_DIM), np.float32),
        "friendly_mask": gym.spaces.Box(0, 1, (MAX_FRIENDLY_SLOTS,), np.float32),
        "enemies": gym.spaces.Box(-1, 1, (MAX_ENEMY_SLOTS, ENEMY_DIM), np.float32),
        "enemy_mask": gym.spaces.Box(0, 1, (MAX_ENEMY_SLOTS,), np.float32),
    })


class StandaloneDogfightPolicy:
    """Load RLlib weights and run inference without RLlib."""

    def __init__(self, weights: dict, device: str = "cpu"):
        rllib_w = weights.get("weights", weights) if isinstance(weights, dict) else weights
        policy_w = rllib_w.get("shared_policy", rllib_w)
        if not policy_w:
            raise ValueError("No shared_policy in weights dict")

        self.device = torch.device(device)
        # action space: [speed 0-1, heading -1..1, fire 0-1]  → 3-dim  → 6 outputs (mean+logstd)
        self._low = np.array([0.0, -1.0, 0.0], dtype=np.float32)
        self._high = np.array([1.0, 1.0, 1.0], dtype=np.float32)

        obs_space = _make_obs_space()
        act_stub = type("A", (), {"shape": (3,)})()

        self.model = DogfightModel(obs_space, act_stub, 6, {}, "standalone")
        state = {
            k: torch.tensor(v, dtype=torch.float32) if isinstance(v, np.ndarray) else v.clone()
            for k, v in policy_w.items()
            if not k.startswith("_value_branch")
        }
        self.model.load_state_dict(state, strict=False)
        self.model.to(self.device)
        self.model.eval()

    def act(self, obs: dict) -> np.ndarray:
        with torch.no_grad():
            logits, _ = self.model.forward({"obs": obs}, [], None)
            mean = logits[0, :3]
            log_std = torch.clamp(logits[0, 3:6], _MIN_LOG_STD, _INF_LOG_STD_CAP)
            std = torch.exp(log_std)
            raw = torch.distributions.Normal(mean, std).rsample()
            return _squash(raw, self._low, self._high)
