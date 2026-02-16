"""Standalone policy network for evolutionary training (no RLlib dependency)."""

import torch
import torch.nn as nn
import numpy as np


# Number of nearest neighbors to process individually (preserves per-neighbor info)
N_NEIGHBOR_SLOTS = 8
NEIGHBOR_DIM = 4
NEIGHBOR_ENC_DIM = 8


class DronePolicy(nn.Module):
    """
    Deterministic policy for a single drone.
    Processes top-K neighbors individually (per-neighbor encoder) to preserve spatial info,
    then MLP on [own, encoded_neighbors] for action [speed_norm, heading_norm].
    """

    def __init__(self, seed: int | None = None):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)

        own_dim = 6
        neighbor_enc_dim = N_NEIGHBOR_SLOTS * NEIGHBOR_ENC_DIM  # 8 * 8 = 64
        fc_input_dim = own_dim + neighbor_enc_dim  # 70

        self._neighbor_encoder = nn.Linear(NEIGHBOR_DIM, NEIGHBOR_ENC_DIM)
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

        # Per-neighbor encoding: top N_NEIGHBOR_SLOTS (nearest first)
        top_neighbors = want_neighbors[:, :N_NEIGHBOR_SLOTS, :]  # (B, 8, 4)
        top_mask = want_mask[:, :N_NEIGHBOR_SLOTS]  # (B, 8)
        enc = torch.relu(self._neighbor_encoder(top_neighbors))  # (B, 8, 8)
        enc = enc * top_mask.unsqueeze(-1)  # zero out padding
        neighbor_vec = enc.reshape(enc.shape[0], -1)  # (B, 64)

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
