"""
Extract training curves (episode return and loss) from Ray results for plotting.

Reads all JSON result files under `ray_results/*/result.json` and writes a CSV with:
  - experiment_name
  - iteration
  - episodes_total
  - timesteps_total
  - ep_return_mean_per_drone
  - total_loss

Run from repo root:
  python -m experiments.extract_training_curves
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAY_RESULTS_DIR = ROOT / "ray_results"
OUTPUT_PATH = ROOT / "experiment_results" / "training_curves.csv"
OUTPUT_PATH.parent.mkdir(exist_ok=True)


def iter_result_files():
    if not RAY_RESULTS_DIR.exists():
        return
    for exp_dir in sorted(RAY_RESULTS_DIR.iterdir()):
        if not exp_dir.is_dir():
            continue
        res = exp_dir / "result.json"
        if res.exists():
            yield exp_dir.name, res


def main():
    with OUTPUT_PATH.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "experiment",
                "iteration",
                "episodes_total",
                "timesteps_total",
                "ep_return_mean_per_drone",
                "total_loss",
            ]
        )

        for exp_name, path in iter_result_files():
            with path.open("r") as rf:
                for line in rf:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    iteration = rec.get("training_iteration") or rec.get("iteration") or rec.get("timesteps_total")
                    episodes_total = int(
                        rec.get("episodes_total")
                        or rec.get("num_episodes")
                        or rec.get("env_runners", {}).get("num_episodes_lifetime")
                        or 0
                    )
                    timesteps_total = int(
                        rec.get("agent_timesteps_total", rec.get("timesteps_total", 0)) or 0
                    )

                    # Episode return: use env_runners.episode_reward_mean when available
                    er = rec.get("env_runners") or {}
                    raw_return = float(er.get("episode_reward_mean") or er.get("episode_return_mean") or 0.0)
                    # Fallback to top-level
                    if raw_return == 0.0:
                        raw_return = float(
                            rec.get("episode_reward_mean") or rec.get("episode_return_mean") or 0.0
                        )

                    # num_agents: try to infer from env config if stored; otherwise assume it was normalized in worker.
                    # In your worker, episode_reward_mean is already per drone, so treat as such.
                    ep_return_mean_per_drone = raw_return

                    total_loss = None
                    info = rec.get("info") or {}
                    learner = info.get("learner") or {}
                    policy_stats = learner.get("shared_policy") or learner.get("default_policy") or {}
                    stats = policy_stats.get("learner_stats") or policy_stats
                    if "total_loss" in stats:
                        try:
                            total_loss = float(stats["total_loss"])
                        except (TypeError, ValueError):
                            total_loss = None

                    writer.writerow(
                        [
                            exp_name,
                            iteration,
                            episodes_total,
                            timesteps_total,
                            ep_return_mean_per_drone,
                            "" if total_loss is None else total_loss,
                        ]
                    )

    print(f"Wrote training curves to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

