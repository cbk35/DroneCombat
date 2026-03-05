"""Custom RLlib Torch model for flexible swarm observation (Dict: own, neighbors, mask)."""

import math
import torch
import torch.nn as nn
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2

# Permutation-invariant: matches DronePolicy (no node IDs, order-independent)
NEIGHBOR_DIM = 3  # [rel_x, rel_y, connected] - we only know connected vs disconnected
NEIGHBOR_ENC_DIM = 32


class SwarmFlexModel(TorchModelV2, nn.Module):
    """
    Processes flexible Dict observation: own (7), neighbors (M, 3), mask (M).
    Permutation-invariant: per-neighbor encoder, attention-weighted aggregation, then MLP.
    Query from own state lets the model weight neighbors by relevance.
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        own_dim = 7  # [x, y, vx, vy, norm_energy, norm_dist_to_border, norm_component_ratio]
        fc_input_dim = own_dim + NEIGHBOR_ENC_DIM  # 7 + 32 = 39

        self._neighbor_encoder = nn.Linear(NEIGHBOR_DIM, NEIGHBOR_ENC_DIM)
        self._query_proj = nn.Linear(own_dim, NEIGHBOR_ENC_DIM)  # own state -> attention query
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

        # Sanitize NaN/Inf in observations (prevents ValueError in Normal distribution)
        want_own = torch.nan_to_num(want_own, nan=0.0, posinf=1.0, neginf=-1.0)
        want_neighbors = torch.nan_to_num(want_neighbors, nan=0.0, posinf=1.0, neginf=-1.0)
        want_mask = torch.nan_to_num(want_mask, nan=0.0, posinf=1.0, neginf=0.0)

        # Per-neighbor encoding, then attention-weighted aggregation (permutation-invariant)
        enc = torch.relu(self._neighbor_encoder(want_neighbors))  # (B, N, D)
        enc = enc * want_mask.unsqueeze(-1)
        query = self._query_proj(want_own)  # (B, D)
        scores = torch.bmm(query.unsqueeze(1), enc.transpose(1, 2)).squeeze(1) / math.sqrt(NEIGHBOR_ENC_DIM)
        scores = scores.masked_fill(want_mask == 0, float("-inf"))
        attn = torch.softmax(scores, dim=1)
        attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)
        neighbor_vec = torch.bmm(attn.unsqueeze(1), enc).squeeze(1)

        x = torch.cat([want_own, neighbor_vec], dim=-1)
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        logits = self._fc(x)
        # Clamp logits to prevent extreme values that cause training instability
        logits = torch.clamp(logits, -10.0, 10.0)
        self._value_out = self._value_branch(x).squeeze(-1)
        self._value_out = torch.nan_to_num(self._value_out, nan=0.0, posinf=0.0, neginf=0.0)
        return logits, state

    def value_function(self):
        return self._value_out
