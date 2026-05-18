"""Sanity checks for team-size sweep configuration (large fixed opponent = 5)."""

from __future__ import annotations

from experiments.run_team_size_sweep import (
    LARGE_FIXED_OPPONENT,
    _env_config,
)
from env.dogfight_env import DogfightEnv


def test_large_fixed_opponent_is_five():
    assert LARGE_FIXED_OPPONENT == 5


def test_env_five_vs_five_instantiates_and_steps():
    cfg = _env_config(5, 5, max_steps=120, num_targets=2)
    env = DogfightEnv(cfg)
    obs, _ = env.reset(seed=0)
    assert len(obs) >= 1
    actions = {a: env.action_spaces[a].sample() for a in obs if str(a).startswith("red")}
    env.step(actions)
