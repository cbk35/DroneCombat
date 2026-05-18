"""
Monte Carlo evaluation of the trained dogfight policy.

Rolls out N episodes with StandaloneDogfightPolicy + DogfightEnv, writes CSV for
tables / significance testing in the paper.

Run from repo root:
  python -m experiments.run_dogfight_eval --episodes 64 --seed 0

Requires: torch (same as training stack)

Weights: uses train_weights_best.pkl if present, else train_weights.pkl.
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
from pathlib import Path

import numpy as np

from env.dogfight_env import DogfightEnv


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiment_results"


def _default_env_config(team_size: int, max_steps: int) -> dict:
    red_count = max(2, team_size)
    blue_cargo_max = max(1, red_count // 2)
    return {
        "composition": {
            "blue": {
                "cargo": blue_cargo_max,
                "armed": 0,
                "interceptor": 0,
                "armed_interceptor": 0,
            },
            "red": {
                "cargo": 0,
                "armed": red_count,
                "interceptor": 0,
                "armed_interceptor": 0,
            },
        },
        "random_blue_cargo_each_episode": True,
        "random_blue_cargo_min": 1,
        "random_blue_cargo_max": blue_cargo_max,
        "blue_team_size": blue_cargo_max,
        "red_team_size": red_count,
        "max_steps": max_steps,
        "reward_scale": 0.1,
        "num_targets": int(os.environ.get("SWARMCON_NUM_TARGETS", "3")),
        "kpi_log_path": "",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--team-size", type=int, default=int(os.environ.get("SWARMCON_TEAM_SIZE", "10")))
    parser.add_argument("--max-steps", type=int, default=int(os.environ.get("SWARMCON_MAX_STEPS", "500")))
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "dogfight_eval_runs.csv")
    args = parser.parse_args()

    from experiments.resolve_eval_weights import resolve_eval_weights_path

    try:
        wpath = resolve_eval_weights_path(ROOT, args.weights)
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from e
    print(f"[eval] weights file: {wpath}", flush=True)

    from models.dogfight_inference import StandaloneDogfightPolicy

    with wpath.open("rb") as f:
        weights = pickle.load(f)
    policy = StandaloneDogfightPolicy(weights, device=args.device)

    cfg = _default_env_config(args.team_size, args.max_steps)
    env = DogfightEnv(cfg)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    fieldnames = [
        "episode",
        "seed",
        "winner",
        "steps",
        "red_alive_end",
        "blue_alive_end",
        "cargo_alive_end",
    ]
    rows: list[dict] = []

    for ep in range(args.episodes):
        ep_seed = int(rng.integers(0, 2**31 - 1))
        obs, _ = env.reset(seed=ep_seed)
        steps = 0
        done = False
        while not done and steps < args.max_steps + 50:
            actions = {}
            for aid, o in obs.items():
                if not str(aid).startswith("red"):
                    continue
                actions[aid] = policy.act(o, aid)
            obs, _, term, _, _ = env.step(actions)
            done = bool(term.get("__all__", False))
            steps += 1

        winner = str(env._winner or "")
        red_a = sum(1 for a in env.red_ids if env._is_alive(a))
        blue_a = sum(1 for a in env.blue_ids if env._is_alive(a))
        cargo_a = sum(1 for c in env._blue_cargo_ids if env._is_alive(c))
        rows.append({
            "episode": ep,
            "seed": ep_seed,
            "winner": winner,
            "steps": env._step_count,
            "red_alive_end": red_a,
            "blue_alive_end": blue_a,
            "cargo_alive_end": cargo_a,
        })

    with args.output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    wins_red = sum(1 for r in rows if r["winner"] == "red")
    print(f"Wrote {args.output} ({args.episodes} episodes, red_win_rate={wins_red / max(1,len(rows)):.3f})")


if __name__ == "__main__":
    main()
