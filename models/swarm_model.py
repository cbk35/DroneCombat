"""Custom RLlib Torch model for flexible swarm observation (Dict: own, neighbors, mask)."""

import torch
import torch.nn as nn
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2

# Permutation-invariant: matches DronePolicy (no node IDs, order-independent)
NEIGHBOR_DIM = 3  # [rel_x, rel_y, connected] - we only know connected vs disconnected
NEIGHBOR_ENC_DIM = 32


class SwarmFlexModel(TorchModelV2, nn.Module):
    """
    Processes flexible Dict observation: own (6), neighbors (M, 3), mask (M).
    Permutation-invariant: per-neighbor encoder, sum over neighbors (masked), then MLP.
    Independent of node IDs and neighbor ordering.
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        own_dim = 6
        fc_input_dim = own_dim + NEIGHBOR_ENC_DIM  # 38

        self._neighbor_encoder = nn.Linear(NEIGHBOR_DIM, NEIGHBOR_ENC_DIM)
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

        # Handle batched (B, ...) vs single (...,) obs
        if want_own.dim() == 1:
            want_own = want_own.unsqueeze(0)
            want_neighbors = want_neighbors.unsqueeze(0)
            want_mask = want_mask.unsqueeze(0)

        # Per-neighbor encoding, then sum over neighbors (permutation-invariant)
        enc = torch.relu(self._neighbor_encoder(want_neighbors))
        enc = enc * want_mask.unsqueeze(-1)
        neighbor_vec = enc.sum(dim=1)

        x = torch.cat([want_own, neighbor_vec], dim=-1)
        logits = self._fc(x)
        self._value_out = self._value_branch(x).squeeze(-1)
        return logits, state

    def value_function(self):
        return self._value_out
