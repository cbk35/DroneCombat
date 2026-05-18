"""Standalone inference for the dogfight model (bypasses RLlib runtime)."""

import os

import numpy as np
import torch

from models.dogfight_model import DogfightModel
from env.dogfight_env import (
    OWN_DIM, FRIENDLY_DIM, ENEMY_DIM,
    MAX_FRIENDLY_SLOTS, MAX_ENEMY_SLOTS,
)

_MIN_LOG_STD = -5.0
_MAX_LOG_STD = 2.0
# Must match train_worker defaults so rollout behavior matches training clamps.
_DEFAULT_BLUE_MAX_LOG_STD = 0.035
_DEFAULT_RED_MAX_LOG_STD = 0.065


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
    """Load RLlib weights and run inference without RLlib.

    Supports both the old single shared policy and the new asymmetric
    blue/red policies. The caller must pass `agent_id` to `act` so we
    can route to the correct team policy.
    """

    def __init__(self, weights: dict, device: str = "cpu"):
        rllib_w = weights.get("weights", weights) if isinstance(weights, dict) else weights

        self.device = torch.device(device)
        # Deterministic actions by default for stable simulation playback.
        sample_actions = str(os.environ.get("SWARMCON_POLICY_SAMPLE_ACTIONS", "0")).strip().lower()
        self._sample_actions = sample_actions in ("1", "true", "yes", "on")
        # [throttle, heading, climb, fire] → 4 dims → 8 outputs (mean+logstd)
        self._low = np.array([0.0, -1.0, -1.0, 0.0], dtype=np.float32)
        self._high = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)

        obs_space = _make_obs_space()
        act_stub = type("A", (), {"shape": (4,)})()

        # Red-only training (current): only red policy exists.
        if "red_policy" in rllib_w:
            policy_keys = {"red": "red_policy"}
        # Legacy: single shared policy.
        elif "shared_policy" in rllib_w:
            policy_keys = {"red": "shared_policy"}
        else:
            # Backward compatibility with older blue/red checkpoints.
            policy_keys = {"red": "red_policy" if "red_policy" in rllib_w else "blue_policy"}

        self._models: dict[str, DogfightModel] = {}
        for team, pkey in policy_keys.items():
            pw = rllib_w.get(pkey)
            if pw is None:
                raise ValueError(f"Missing policy weights for '{pkey}'")
            if team == "blue":
                cap = float(os.environ.get("SWARMCON_BLUE_MAX_LOG_STD", str(_DEFAULT_BLUE_MAX_LOG_STD)))
            else:
                cap = float(os.environ.get("SWARMCON_RED_MAX_LOG_STD", str(_DEFAULT_RED_MAX_LOG_STD)))
            model_cfg = {
                "custom_model_config": {
                    "mask_convoy_target_features": team == "red",
                    "max_log_std": cap,
                    "min_log_std": _MIN_LOG_STD,
                }
            }
            model = DogfightModel(obs_space, act_stub, 8, model_cfg, f"standalone_{team}")
            state = {
                k: torch.tensor(v, dtype=torch.float32) if isinstance(v, np.ndarray) else v.clone()
                for k, v in pw.items()
                if not k.startswith("_value_branch")
            }
            model.load_state_dict(state, strict=False)
            model.to(self.device)
            model.eval()
            self._models[team] = model

    def _model_for(self, agent_id: str) -> DogfightModel:
        team = "blue" if str(agent_id).startswith("blue") else "red"
        if team not in self._models:
            # Blue is scripted in current env; default to red model if queried.
            team = "red"
        return self._models[team]

    def act(self, obs: dict, agent_id: str) -> np.ndarray:
        with torch.no_grad():
            model = self._model_for(agent_id)
            logits, _ = model.forward({"obs": obs}, [], None)
            mean = logits[0, :4]
            if self._sample_actions:
                # Optional stochastic mode for parity experiments.
                log_std = logits[0, 4:8]
                std = torch.exp(log_std)
                raw = torch.distributions.Normal(mean, std).rsample()
            else:
                raw = mean
            return _squash(raw, self._low, self._high)
