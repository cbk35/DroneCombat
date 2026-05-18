"""Fast regression tests for DogfightEnv (no RLlib).

Run from repo root:
  pytest tests/test_dogfight_env.py -q
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from env.dogfight_env import OWN_DIM, DogfightEnv


def _minimal_config(max_steps: int = 300) -> dict:
    return {
        "composition": {
            "blue": {"cargo": 2, "armed": 0, "interceptor": 0, "armed_interceptor": 0},
            "red": {"cargo": 0, "armed": 3, "interceptor": 0, "armed_interceptor": 0},
        },
        "blue_team_size": 2,
        "red_team_size": 3,
        "max_steps": max_steps,
        "random_blue_cargo_each_episode": False,
        "reward_scale": 0.1,
        "num_targets": 2,
        "kpi_log_path": "",
    }


def test_reset_returns_red_observations():
    env = DogfightEnv(_minimal_config())
    obs, info = env.reset(seed=42)
    assert not obs or all(str(a).startswith("red") for a in obs)
    for aid, slot in obs.items():
        assert slot["own"].shape == (OWN_DIM,)
        assert slot["enemies"].ndim == 2
        assert np.all(np.isfinite(slot["own"]))


def test_random_rollout_terminates():
    env = DogfightEnv(_minimal_config(max_steps=400))
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(0)
    done = False
    steps = 0
    while not done and steps < 2000:
        actions = {}
        for aid in obs:
            if not str(aid).startswith("red"):
                continue
            actions[aid] = np.array(
                [
                    float(rng.uniform(0.2, 1.0)),
                    float(rng.uniform(-1.0, 1.0)),
                    float(rng.uniform(-0.5, 0.5)),
                    float(rng.uniform(0.0, 1.0)),
                ],
                dtype=np.float32,
            )
        obs, _, terminated, _, _ = env.step(actions)
        done = bool(terminated.get("__all__", False))
        steps += 1
    assert done, "episode should terminate (objective or horizon)"
    assert env._winner in ("red", "blue", "draw", None)
    if env._game_over:
        assert env._winner is not None


def test_apply_external_deaths_sets_winner_when_all_blues_killed():
    env = DogfightEnv(_minimal_config(max_steps=500))
    env.reset(seed=1)
    assert not env._game_over
    for aid in env.blue_ids:
        env.apply_external_deaths([aid], record_events=False)
    assert env._game_over
    assert env._winner == "red"


def test_kpi_jsonl_line_shape(tmp_path):
    kpi_path = tmp_path / "k.jsonl"
    cfg = _minimal_config(max_steps=80)
    cfg["kpi_log_path"] = str(kpi_path)
    env = DogfightEnv(cfg)
    obs, _ = env.reset(seed=2)
    rng = np.random.default_rng(1)
    for _ in range(500):
        actions = {
            a: rng.uniform([0.3, -1, -1, 0], [1, 1, 1, 1]).astype(np.float32)
            for a in obs if str(a).startswith("red")
        }
        obs, _, term, _, _ = env.step(actions)
        if term.get("__all__"):
            break
    assert kpi_path.exists()
    lines = [ln for ln in kpi_path.read_text().splitlines() if ln.strip()]
    assert lines
    row = json.loads(lines[-1])
    assert "winner" in row
    assert "cargo_intercepted" in row
    assert "steps_total" in row
    assert "red_team_size" in row
    assert "blue_team_size" in row
    assert "red_kills" in row
    assert "red_kills_blue_rate" in row
    assert "red_kills_per_attacker" in row
    assert "red_eliminated" in row
    assert "time_to_attacker_elim_steps" in row
    assert "blue_collective_energy_remaining" in row
    assert "red_collective_energy_remaining" in row
    for key in ("blue_collective_energy_remaining", "red_collective_energy_remaining"):
        e = float(row[key])
        assert 0.0 <= e <= 1.0, f"{key} must be a mean fraction in [0,1], got {e}"
