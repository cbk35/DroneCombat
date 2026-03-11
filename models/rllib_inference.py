"""
Standalone RLlib policy inference - bypasses RLlib for simulation.
Uses SwarmFlexModel directly with SquashedNormal action decoding.
Matches training: samples from the policy distribution (same as RLlib explore=True).
Using mean (deterministic) caused drift: when policy has high variance at center,
mean can be biased toward heading_norm=0 -> right; sampling produces diverse actions.
"""

import numpy as np
import torch

from models.swarm_model import SwarmFlexModel

# Match RLlib TorchSquashedGaussian log_std clipping
_MIN_LOG_NN_OUTPUT = -5.0
_MAX_LOG_NN_OUTPUT = 2.0
# Inference: cap log_std to reduce "vibrating" in safe zone while keeping exploration
_INFERENCE_LOG_STD_MAX = 0.15


def _squash_raw_to_bounds(raw: torch.Tensor, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Squash raw (pre-tanh) values to action bounds. Matches RLlib TorchSquashedGaussian._squash."""
    t = torch.tanh(raw)
    action = (high + low) / 2 + (high - low) / 2 * t.cpu().numpy()
    return np.clip(action, low, high).astype(np.float32)


def _make_dict_space(num_slots: int):
    """Minimal dict space for model init."""
    import gymnasium as gym
    return gym.spaces.Dict({
        "own": gym.spaces.Box(-1.0, 1.0, (7,), dtype=np.float32),
        "neighbors": gym.spaces.Box(-1.0, 1.0, (num_slots, 3), dtype=np.float32),
        "mask": gym.spaces.Box(0.0, 1.0, (num_slots,), dtype=np.float32),
    })


class StandaloneRLlibPolicy:
    """
    Runs SwarmFlexModel inference without RLlib.
    Loads weights from RLlib format and produces actions matching training.
    """

    def __init__(self, weights: dict, device: str = "cpu"):
        rllib_w = weights.get("weights", weights) if isinstance(weights, dict) else weights
        policy_w = rllib_w.get("shared_policy", rllib_w)
        if not policy_w:
            raise ValueError("No shared_policy in RLlib weights")

        self.device = torch.device(device)
        self._action_space_low = np.array([0.0, -1.0], dtype=np.float32)
        self._action_space_high = np.array([1.0, 1.0], dtype=np.float32)

        obs_space = _make_dict_space(51)
        action_space = type("ActSpace", (), {"shape": (2,)})()

        self.model = SwarmFlexModel(
            obs_space=obs_space,
            action_space=action_space,
            num_outputs=4,
            model_config={},
            name="standalone",
        )
        state = {
            k: torch.tensor(v, dtype=torch.float32) if isinstance(v, np.ndarray) else v.clone()
            for k, v in policy_w.items()
            if not k.startswith("_value_branch")
        }
        self.model.load_state_dict(state, strict=False)
        self.model.to(self.device)
        self.model.eval()

    def act(self, obs: dict) -> np.ndarray:
        """Return action [speed_norm, heading_norm] for single-agent obs.
        Samples from the policy distribution (exploration) with a flat
        clamp on log_std at 0.15 (no state-dependent scaling in simulation)."""
        with torch.no_grad():
            input_dict = {"obs": obs}
            logits, _ = self.model.forward(input_dict, [], None)
            mean, log_std = logits[0, :2], logits[0, 2:4]
            # Flat clamp: training range, then cap upper end for inference.
            log_std = torch.clamp(log_std, _MIN_LOG_NN_OUTPUT, _INFERENCE_LOG_STD_MAX)
            std = torch.exp(log_std)

            dist = torch.distributions.Normal(mean, std)
            raw_sample = dist.rsample()
            return _squash_raw_to_bounds(raw_sample, self._action_space_low, self._action_space_high)
