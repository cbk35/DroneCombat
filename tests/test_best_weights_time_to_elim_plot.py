"""Eval-only: defender win time vs attacker team size (best weights)."""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.best_weights_kill_time_plot import run_best_weights_kill_eval
from experiments.best_weights_time_to_elim_plot import plot_time_to_full_elim


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_time_to_elim_plot_conditional(tmp_path):
    root = _root()
    if not (root / "train_weights_best.pkl").is_file():
        pytest.skip("train_weights_best.pkl missing")

    log = tmp_path / "time_elim.jsonl"
    run_best_weights_kill_eval(
        2,
        seed=7,
        log_path=log,
        defenders_min=1,
        defenders_max=3,
        attacker_counts=(1, 5),
        max_steps=120,
        num_targets=2,
        device="cpu",
    )
    out = tmp_path / "time_elim.png"
    paths = plot_time_to_full_elim(
        log,
        attacker_counts=(1, 5),
        defenders_min=1,
        defenders_max=3,
        max_steps=120,
        lost_handling="conditional",
        out_path=out,
    )
    assert paths == [out]
    assert out.is_file()


def test_time_to_elim_plot_censor(tmp_path):
    root = _root()
    if not (root / "train_weights_best.pkl").is_file():
        pytest.skip("train_weights_best.pkl missing")

    log = tmp_path / "time_elim2.jsonl"
    run_best_weights_kill_eval(
        2,
        seed=8,
        log_path=log,
        defenders_min=1,
        defenders_max=2,
        attacker_counts=(1,),
        max_steps=80,
        num_targets=2,
        device="cpu",
    )
    out = tmp_path / "time_elim_censor.png"
    plot_time_to_full_elim(
        log,
        attacker_counts=(1,),
        defenders_min=1,
        defenders_max=2,
        max_steps=80,
        lost_handling="censor",
        out_path=out,
    )
    assert out.is_file()
