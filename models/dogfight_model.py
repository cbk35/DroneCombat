"""RLlib custom model for the dogfight environment.

Dual-attention architecture:
  own (18 + target slots) ─┐
               ├─ concat ─ MLP ─ logits / value
  friend_agg ─┤
  enemy_agg  ─┘

Each aggregation uses per-slot encoding + attention weighted by a query
projected from `own`, making the representation permutation-invariant.
"""

import math
import torch
import torch.nn as nn
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2

from env.dogfight_env import (
    OWN_DIM,
    FRIENDLY_DIM,
    ENEMY_DIM,
    OWN_IDX_TARGET_REL_X,
    OWN_IDX_TARGET_REL_Y,
    OWN_IDX_TARGET_REL_Z,
)

ENC_DIM = 32


class DogfightModel(TorchModelV2, nn.Module):

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        cmc = (model_config or {}).get("custom_model_config") or {}
        # Red policy: strip convoy target channels so the network cannot use them even if mis-set.
        self._mask_convoy_target_features = bool(cmc.get("mask_convoy_target_features", False))
        # Upper bound on log_std halves zigzag from Gaussian sampling (training + rollout).
        # Typical RLlib default allows ~2.0 → very noisy actions; keep this low.
        self._max_log_std = float(cmc.get("max_log_std", 0.06))
        self._min_log_std = float(cmc.get("min_log_std", -5.0))

        self._friend_enc = nn.Linear(FRIENDLY_DIM, ENC_DIM)
        self._friend_query = nn.Linear(OWN_DIM, ENC_DIM)

        self._enemy_enc = nn.Linear(ENEMY_DIM, ENC_DIM)
        self._enemy_query = nn.Linear(OWN_DIM, ENC_DIM)

        fc_in = OWN_DIM + ENC_DIM * 2
        self._fc = nn.Sequential(
            nn.Linear(fc_in, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, num_outputs),
        )
        self._value_branch = nn.Sequential(
            nn.Linear(fc_in, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self._value_out = None

    @staticmethod
    def _attend(encoder, query_proj, own, slots, mask):
        enc = torch.relu(encoder(slots))
        enc = enc * mask.unsqueeze(-1)
        query = query_proj(own)
        scores = torch.bmm(query.unsqueeze(1), enc.transpose(1, 2)).squeeze(1) / math.sqrt(ENC_DIM)
        scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = torch.softmax(scores, dim=1)
        attn = torch.nan_to_num(attn, nan=0.0)
        return torch.bmm(attn.unsqueeze(1), enc).squeeze(1)

    def _extract(self, input_dict):
        obs = input_dict["obs"]
        if isinstance(obs, dict):
            return obs["own"], obs["friendlies"], obs["friendly_mask"], obs["enemies"], obs["enemy_mask"]
        from ray.rllib.models.modelv2 import restore_original_dimensions
        r = restore_original_dimensions(obs, self.obs_space, tensorlib="torch")
        return r["own"], r["friendlies"], r["friendly_mask"], r["enemies"], r["enemy_mask"]

    def _to_device_batch(self, *tensors):
        dev = next(self.parameters()).device
        out = []
        for t in tensors:
            if not isinstance(t, torch.Tensor):
                t = torch.from_numpy(t).float()
            if t.device != dev:
                t = t.to(dev)
            if t.dim() == 1 or (t.dim() == 2 and t.shape[0] != 1 and len(t.shape) == 2 and t.shape[1] in (OWN_DIM,)):
                t = t.unsqueeze(0) if t.dim() == 1 else t
            if t.dim() == 2 and t.shape[-1] in (FRIENDLY_DIM, ENEMY_DIM):
                t = t.unsqueeze(0)
            out.append(torch.nan_to_num(t, nan=0.0, posinf=1.0, neginf=-1.0))
        return out

    def forward(self, input_dict, state, seq_lens):
        own, friends, fmask, enemies, emask = self._extract(input_dict)
        own, friends, fmask, enemies, emask = self._to_device_batch(own, friends, fmask, enemies, emask)

        if own.dim() == 1:
            own = own.unsqueeze(0)
        if friends.dim() == 2:
            friends = friends.unsqueeze(0)
        if fmask.dim() == 1:
            fmask = fmask.unsqueeze(0)
        if enemies.dim() == 2:
            enemies = enemies.unsqueeze(0)
        if emask.dim() == 1:
            emask = emask.unsqueeze(0)

        if self._mask_convoy_target_features and own.shape[-1] > OWN_IDX_TARGET_REL_Z:
            own = own.clone()
            own[..., OWN_IDX_TARGET_REL_X] = 0.0
            own[..., OWN_IDX_TARGET_REL_Y] = 0.0
            own[..., OWN_IDX_TARGET_REL_Z] = 0.0

        friend_vec = self._attend(self._friend_enc, self._friend_query, own, friends, fmask)
        enemy_vec = self._attend(self._enemy_enc, self._enemy_query, own, enemies, emask)

        x = torch.cat([own, friend_vec, enemy_vec], dim=-1)
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        logits = torch.clamp(self._fc(x), -10.0, 10.0)
        # Split mean vs log_std (Gaussian policy: num_outputs = 2 * action_dim).
        half = logits.shape[-1] // 2
        mean_part = logits[..., :half]
        log_std_part = torch.clamp(
            logits[..., half:], self._min_log_std, self._max_log_std
        )
        logits = torch.cat([mean_part, log_std_part], dim=-1)
        self._value_out = self._value_branch(x).squeeze(-1)
        self._value_out = torch.nan_to_num(self._value_out, nan=0.0)
        return logits, state

    def value_function(self):
        return self._value_out
