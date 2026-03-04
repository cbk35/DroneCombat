"""
Standalone RLlib policy inference - bypasses RLlib for simulation.
Uses SwarmFlexModel directly with SquashedNormal action decoding.
Fixes mismatch where RLlib compute_single_action produces different output than training.
"""

import numpy as np
import torch

from models.swarm_model import SwarmFlexModel


def _squash_to_bounds(logits_mean: torch.Tensor, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Squash logits (mean) to action bounds via tanh. Matches RLlib SquashedNormal."""
    t = torch.tanh(logits_mean)
    action = (high + low) / 2 + (high - low) / 2 * t.cpu().numpy()
    return np.clip(action, low, high).astype(np.float32)


def _make_dict_space(num_slots: int):
    """Minimal dict space for model init."""
    import gymnasium as gym
    return gym.spaces.Dict({
        "own": gym.spaces.Box(-1.0, 1.0, (6,), dtype=np.float32),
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
        """Return action [speed_norm, heading_norm] for single-agent obs."""
        with torch.no_grad():
            input_dict = {"obs": obs}
            logits, _ = self.model.forward(input_dict, [], None)
            mean = logits[0, :2]
            return _squash_to_bounds(mean, self._action_space_low, self._action_space_high)
