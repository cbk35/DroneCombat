"""Custom RLlib Torch model for flexible swarm observation (Dict: own, neighbors, mask)."""

import torch
import torch.nn as nn
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2


class SwarmFlexModel(TorchModelV2, nn.Module):
    """
    Processes flexible Dict observation: own (6), neighbors (M, 4), mask (M).
    Uses masked mean pooling over neighbors, then MLP on [own, agg].
    Works with any number of agents (observation size is fixed).
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        own_dim = 6
        agg_dim = 4  # masked mean over neighbors yields 4 dims
        fc_input_dim = own_dim + agg_dim  # 10

        self._fc = nn.Sequential(
            nn.Linear(fc_input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, num_outputs),
        )
        self._value_branch = nn.Sequential(
            nn.Linear(fc_input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self._value_out = None

    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"]

        # Support both dict (raw) and flattened obs
        if isinstance(obs, dict):
            want_own = obs["own"]
            want_neighbors = obs["neighbors"]
            want_mask = obs["mask"]
        else:
            # Flattened: use restore_original_dimensions if needed
            from ray.rllib.models.modelv2 import restore_original_dimensions

            obs_restored = restore_original_dimensions(obs, self.obs_space, tensorlib="torch")
            want_own = obs_restored["own"]
            want_neighbors = obs_restored["neighbors"]
            want_mask = obs_restored["mask"]

        # Ensure tensors
        if not isinstance(want_own, torch.Tensor):
            want_own = torch.from_numpy(want_own).float()
        if not isinstance(want_neighbors, torch.Tensor):
            want_neighbors = torch.from_numpy(want_neighbors).float()
        if not isinstance(want_mask, torch.Tensor):
            want_mask = torch.from_numpy(want_mask).float()

        # Handle device
        if next(self.parameters()).is_cuda:
            want_own = want_own.cuda()
            want_neighbors = want_neighbors.cuda()
            want_mask = want_mask.cuda()

        # Masked mean over neighbor slots
        mask_exp = want_mask.unsqueeze(-1)
        masked_sum = (want_neighbors * mask_exp).sum(dim=1)
        mask_sum = want_mask.sum(dim=1, keepdim=True).clamp(min=1e-6)
        agg = masked_sum / mask_sum

        x = torch.cat([want_own, agg], dim=-1)
        logits = self._fc(x)
        self._value_out = self._value_branch(x).squeeze(-1)
        return logits, state

    def value_function(self):
        return self._value_out
