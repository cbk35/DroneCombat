"""Pick a checkpoint for offline evaluation: prefer best validation, then latest."""

from __future__ import annotations

from pathlib import Path


def resolve_eval_weights_path(
    project_root: Path | None = None,
    explicit: Path | str | None = None,
) -> Path:
    """
    Return path to weights for paper eval and scripts. Order:
      1) explicit path if provided and exists
      2) train_weights_best.pkl
      3) train_weights.pkl

    Pytest policy smoke test (``tests/test_best_weights_rollout.py``) uses **only**
    ``train_weights_best.pkl`` and skips if that file is missing — no training is started.
    """
    root = project_root or Path(__file__).resolve().parents[1]
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Weights not found: {p}")
        return p.resolve()
    best = root / "train_weights_best.pkl"
    latest = root / "train_weights.pkl"
    if best.is_file():
        return best.resolve()
    if latest.is_file():
        return latest.resolve()
    raise FileNotFoundError(
        f"No weights in {root}: add train_weights_best.pkl or train_weights.pkl"
    )