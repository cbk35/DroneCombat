"""Inference-only checks using the validation-best checkpoint (no training)."""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from env.dogfight_env import DogfightEnv
from models.dogfight_inference import StandaloneDogfightPolicy


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_rollout_with_best_weights_smoke():
    """Load train_weights_best.pkl and run a short red-policy rollout."""
    root = _repo_root()
    best_path = root / "train_weights_best.pkl"
    if not best_path.is_file():
        pytest.skip(
            "train_weights_best.pkl not found — place best checkpoint in repo root for this test"
        )

    with best_path.open("rb") as f:
        weights = pickle.load(f)
    policy = StandaloneDogfightPolicy(weights, device="cpu")

    cfg = {
        "composition": {
            "blue": {"cargo": 2, "armed": 0, "interceptor": 0, "armed_interceptor": 0},
            "red": {"cargo": 0, "armed": 3, "interceptor": 0, "armed_interceptor": 0},
        },
        "blue_team_size": 2,
        "red_team_size": 3,
        "max_steps": 150,
        "random_blue_cargo_each_episode": False,
        "reward_scale": 0.1,
        "num_targets": 2,
        "kpi_log_path": "",
    }
    env = DogfightEnv(cfg)
    obs, _ = env.reset(seed=0)
    for _ in range(80):
        actions = {
            aid: policy.act(o, aid)
            for aid, o in obs.items()
            if str(aid).startswith("red")
        }
        obs, _, term, _, _ = env.step(actions)
        if term.get("__all__"):
            break
