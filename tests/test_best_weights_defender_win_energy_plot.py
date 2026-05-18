"""Eval-only: defender energy vs attacker team size (best weights)."""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.best_weights_defender_win_energy_plot import (
    _mean_defender_energy_frac_on_defender_win,
    plot_defender_win_collective_energy,
)
from experiments.best_weights_kill_time_plot import run_best_weights_kill_eval


def test_mean_defender_energy_frac_legacy_sum_normalized():
    row_new = {"winner": "red", "red_team_size": 5, "red_collective_energy_remaining": 0.72}
    assert _mean_defender_energy_frac_on_defender_win(row_new) == pytest.approx(0.72)
    row_legacy = {"winner": "red", "red_team_size": 5, "red_collective_energy_remaining": 3.6}
    assert _mean_defender_energy_frac_on_defender_win(row_legacy) == pytest.approx(0.72)
    assert (
        _mean_defender_energy_frac_on_defender_win(
            {"winner": "blue", "red_team_size": 5, "red_collective_energy_remaining": 3.6}
        )
        is None
    )


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_defender_win_energy_plot(tmp_path):
    root = _root()
    if not (root / "train_weights_best.pkl").is_file():
        pytest.skip("train_weights_best.pkl missing")

    log = tmp_path / "energy_eval.jsonl"
    run_best_weights_kill_eval(
        2,
        seed=3,
        log_path=log,
        defenders_min=1,
        defenders_max=3,
        attacker_counts=(1, 5),
        max_steps=120,
        num_targets=2,
        device="cpu",
    )
    out = tmp_path / "energy.png"
    paths = plot_defender_win_collective_energy(
        log,
        attacker_counts=(1, 5),
        defenders_min=1,
        defenders_max=3,
        out_path=out,
    )
    assert paths == [out]
    assert out.is_file()
