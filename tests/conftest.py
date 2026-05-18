"""Pytest hooks: regenerate experiment figures after a successful test run.

Policy smoke test ``test_best_weights_rollout`` runs inference from ``train_weights_best.pkl``
only (skips if absent); nothing here starts RL training.
"""

from __future__ import annotations


def pytest_sessionfinish(session, exitstatus: int) -> None:
    if exitstatus != 0:
        return
    try:
        from experiments.build_charts import main as build_charts_main
    except ImportError as e:
        print(f"\n[pytest] charts skipped (import): {e}", flush=True)
        return
    print("\n[pytest] rebuilding experiment charts (experiments.build_charts)...", flush=True)
    try:
        build_charts_main()
    except Exception as exc:
        print(f"\n[pytest] chart build failed (tests still passed): {exc}", flush=True)
