"""Eval-only: best weights, attacker kill vs defender count, combined row figure."""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.best_weights_kill_time_plot import (
    plot_attacker_kill_vs_defender_count,
    run_best_weights_kill_eval,
)


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_best_weights_kill_vs_defender_count_plot(tmp_path):
    root = _root()
    if not (root / "train_weights_best.pkl").is_file():
        pytest.skip("train_weights_best.pkl missing")

    log = tmp_path / "kill_eval.jsonl"
    # 30 episodes per cell; defender sweep 1..10 (env red); attacker panel sizes {1,5} (env blue).
    run_best_weights_kill_eval(
        30,
        seed=42,
        log_path=log,
        defenders_min=1,
        defenders_max=10,
        attacker_counts=(1, 5),
        max_steps=200,
        num_targets=2,
        device="cpu",
    )
    out = tmp_path / "combined_kill_vs_d.png"
    paths = plot_attacker_kill_vs_defender_count(
        log,
        attacker_counts=(1, 5),
        defenders_min=1,
        defenders_max=10,
        out_path=out,
    )
    assert paths == [out]
    assert out.is_file()
