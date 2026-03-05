"""Standalone policy network for evolutionary training (no RLlib dependency)."""

import math
import torch
import torch.nn as nn
import numpy as np


# Permutation-invariant: no node IDs, order-independent via attention
NEIGHBOR_DIM = 3  # [rel_x, rel_y, connected] - we only know connected vs disconnected
NEIGHBOR_ENC_DIM = 32  # encoded representation per neighbor, aggregated by attention


class DronePolicy(nn.Module):
    """
    Deterministic policy for a single drone.
    Permutation-invariant: encodes each neighbor, attention-weighted aggregation,
    then MLP on [own, aggregated_neighbors] for action [speed_norm, heading_norm].
    Query from own state lets the model weight neighbors by relevance.
    """

    def __init__(self, seed: int | None = None):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)

        own_dim = 7  # [x, y, vx, vy, norm_energy, norm_dist_to_border, norm_component_ratio]
        fc_input_dim = own_dim + NEIGHBOR_ENC_DIM  # 7 + 32 = 39

        self._neighbor_encoder = nn.Linear(NEIGHBOR_DIM, NEIGHBOR_ENC_DIM)
        self._query_proj = nn.Linear(own_dim, NEIGHBOR_ENC_DIM)  # own state -> attention query
        self._fc = nn.Sequential(
            nn.Linear(fc_input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, obs: dict) -> torch.Tensor:
        """obs: dict with 'own', 'neighbors', 'mask' arrays/tensors."""
        want_own = obs["own"]
        want_neighbors = obs["neighbors"]
        want_mask = obs["mask"]

        if not isinstance(want_own, torch.Tensor):
            want_own = torch.from_numpy(np.asarray(want_own, dtype=np.float32))
        if not isinstance(want_neighbors, torch.Tensor):
            want_neighbors = torch.from_numpy(np.asarray(want_neighbors, dtype=np.float32))
        if not isinstance(want_mask, torch.Tensor):
            want_mask = torch.from_numpy(np.asarray(want_mask, dtype=np.float32))

        device = next(self.parameters()).device
        want_own = want_own.float().to(device)
        want_neighbors = want_neighbors.float().to(device)
        want_mask = want_mask.float().to(device)

        # Handle batched (B, ...) vs single (...,) obs
        if want_own.dim() == 1:
            want_own = want_own.unsqueeze(0)
            want_neighbors = want_neighbors.unsqueeze(0)
            want_mask = want_mask.unsqueeze(0)

        # Per-neighbor encoding, then attention-weighted aggregation (permutation-invariant)
        enc = torch.relu(self._neighbor_encoder(want_neighbors))  # (B, N, 32)
        enc = enc * want_mask.unsqueeze(-1)  # zero out padding
        query = self._query_proj(want_own)  # (B, 32)
        scores = torch.bmm(query.unsqueeze(1), enc.transpose(1, 2)).squeeze(1) / math.sqrt(NEIGHBOR_ENC_DIM)
        scores = scores.masked_fill(want_mask == 0, float("-inf"))
        attn = torch.softmax(scores, dim=1)
        attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)
        neighbor_vec = torch.bmm(attn.unsqueeze(1), enc).squeeze(1)  # (B, 32)

        x = torch.cat([want_own, neighbor_vec], dim=-1)
        raw = self._fc(x)
        speed_norm = torch.sigmoid(raw[..., 0])
        heading_norm = torch.tanh(raw[..., 1])
        return torch.stack([speed_norm, heading_norm], dim=-1)

    def act(self, obs: dict, explore: bool = False, noise_std: float = 0.05) -> np.ndarray:
        """Return action as numpy array [speed_norm, heading_norm]."""
        self.eval()
        with torch.no_grad():
            out = self.forward(obs)
            if out.dim() > 1:
                out = out.squeeze(0)
            action = out.cpu().numpy()
        if explore and noise_std > 0:
            action = action + np.random.normal(0, noise_std, size=action.shape).astype(np.float32)
            action[0] = np.clip(action[0], 0.0, 1.0)
            action[1] = np.clip(action[1], -1.0, 1.0)
        return action.astype(np.float32)
