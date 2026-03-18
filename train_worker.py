"""
Training worker for dogfight self-play PPO.
Runs in a separate process.  All drones (both teams) share a single policy
so the same network learns to play from either side.
"""
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np


def _run_rllib(data_dir: str, team_size: int, max_steps: int,
               progress_path: str, weights_path: str, stop_path: str):
    import ray
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.models import ModelCatalog
    from ray.rllib.policy.policy import PolicySpec

    from env.recording_env import RecordingDogfightEnv
    from models.dogfight_model import DogfightModel

    ModelCatalog.register_custom_model("DogfightModel", DogfightModel)

    import os as _os
    _os.environ.setdefault("RAY_RESULTS", "/tmp/ray_results")

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False,
                 _temp_dir="/tmp/ray")

    import torch
    use_gpu = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if use_gpu else "CPU"
    print(f"[WORKER] Device: {device_name}", flush=True)

    env_config = {
        "team_size": team_size,
        "randomize_composition": True,
        # Uniform over drone types each episode.
        "randomize_type_probs": [0.25, 0.25, 0.25, 0.25],
        "max_steps": max_steps,
        "reward_scale": 0.1,
    }

    config = (
        PPOConfig()
        .environment(
            env=RecordingDogfightEnv,
            env_config=env_config,
            disable_env_checking=True,
        )
        .framework("torch")
        .api_stack(enable_rl_module_and_learner=False,
                   enable_env_runner_and_connector_v2=False)
        .training(
            train_batch_size=9600 if use_gpu else 4800,
            lr=3e-4,
            entropy_coeff=0.01,
            grad_clip=1.0,
            vf_clip_param=5000.0,
            model={"custom_model": "DogfightModel",
                   "_disable_preprocessor_api": True},
        )
        .multi_agent(
            policies={"shared_policy": PolicySpec()},
            policy_mapping_fn=lambda agent_id, *a, **kw: "shared_policy",
        )
    )

    num_env_runners = 8
    try:
        config = config.env_runners(num_env_runners=num_env_runners)
    except Exception:
        pass
    if use_gpu:
        try:
            config = config.resources(num_gpus=1)
        except Exception:
            pass

    algo = config.build()

    if os.path.exists(weights_path):
        try:
            with open(weights_path, "rb") as f:
                w = pickle.load(f)
            if isinstance(w, dict) and w.get("_mode") == "rllib":
                algo.set_weights(w.get("weights", w))
                print("[WORKER] Loaded weights for continue training", flush=True)
        except Exception as e:
            print(f"[WORKER] Could not load weights: {e!r}", flush=True)

    with open(progress_path, "w") as f:
        json.dump({
            "status": "training", "train_mode": "rllib",
            "episodes_total": 0, "timesteps_total": 0,
            "episode_reward_mean": 0.0, "iteration": 0,
            "device": device_name,
            "log_line": "[WORKER] Dogfight PPO self-play started",
        }, f)

    print("[WORKER] Dogfight PPO self-play started!", flush=True)

    iteration = 0
    ep_cum = 0
    ts_cum = 0
    prev_rl_ep = 0
    prev_rl_ts = 0
    best_mean_reward = float("-inf")
    best_iteration = 0
    best_episodes = 0
    best_timesteps = 0
    best_weights_path = os.path.join(data_dir, "train_weights_best.pkl")
    iterations_since_best = 0
    AUTO_PAUSE_ITERS = 80

    while True:
        if os.path.exists(stop_path):
            break

        iteration += 1
        try:
            result = algo.train()
        except Exception as e:
            print(f"[WORKER] train() error: {e}", flush=True)
            break

        er = result.get("env_runners") or {}
        rl_ep = int(result.get("episodes_total") or
                     result.get("num_episodes") or
                     er.get("num_episodes_lifetime") or 0)
        ep_this = int(er.get("num_episodes") or 0)
        rl_ts = int(result.get("agent_timesteps_total",
                               result.get("timesteps_total", 0)) or 0)
        ep_delta = max(0, rl_ep - prev_rl_ep) if rl_ep > 0 else ep_this
        ts_delta = max(0, rl_ts - prev_rl_ts)
        if ep_delta == 0 and ts_delta > 0:
            steps_per_ep = team_size * 2 * max_steps
            ep_delta = max(1, ts_delta // steps_per_ep) if steps_per_ep > 0 else 1
        prev_rl_ep = rl_ep
        prev_rl_ts = rl_ts
        ep_cum += ep_delta
        ts_cum += ts_delta
        episodes = ep_cum
        timesteps = ts_cum

        raw_return = 0.0
        from_agent = False
        if isinstance(er, dict):
            raw_return = float(er.get("episode_return_mean") or
                               er.get("episode_reward_mean") or 0.0)
        if raw_return == 0.0:
            ar = er.get("agent_episode_returns_mean") or {}
            if isinstance(ar, dict) and ar:
                vals = [float(v) for v in ar.values() if v is not None]
                raw_return = sum(vals) / len(vals) if vals else 0.0
                from_agent = True
        if raw_return == 0.0:
            raw_return = float(result.get("episode_reward_mean") or 0.0)
        n_agents = team_size * 2
        mean_reward = raw_return if from_agent else (raw_return / n_agents if n_agents else raw_return)

        loss_str = ""
        try:
            info = result.get("info") or {}
            learner = info.get("learner") or {}
            ps = learner.get("shared_policy") or learner.get("default_policy") or {}
            stats = ps.get("learner_stats") or ps
            tl = stats.get("total_loss")
            if tl is not None:
                loss_str = f" loss={float(tl):.3f}"
        except (TypeError, KeyError):
            pass

        if mean_reward > best_mean_reward:
            best_mean_reward = mean_reward
            best_iteration = iteration
            best_episodes = episodes
            best_timesteps = timesteps
            iterations_since_best = 0
            try:
                with open(best_weights_path, "wb") as f:
                    pickle.dump({"_mode": "rllib", "weights": algo.get_weights()}, f)
            except OSError:
                pass
        else:
            if best_iteration > 0:
                iterations_since_best += 1

        log_line = (f"[WORKER] iter={iteration} ep={episodes} ts={timesteps} "
                    f"envs={num_env_runners} reward_mean={mean_reward:.2f}{loss_str}")
        progress = {
            "status": "training", "train_mode": "rllib",
            "episodes_total": episodes, "timesteps_total": timesteps,
            "episode_reward_mean": mean_reward, "iteration": iteration,
            "best_episode_reward_mean": best_mean_reward,
            "best_iteration": best_iteration,
            "best_episodes_total": best_episodes,
            "best_timesteps_total": best_timesteps,
            "device": device_name, "log_line": log_line,
        }
        with open(progress_path, "w") as f:
            json.dump(progress, f)

        try:
            with open(weights_path, "wb") as f:
                pickle.dump({"_mode": "rllib", "weights": algo.get_weights()}, f)
        except OSError as e:
            print(f"[WORKER] Failed to save weights: {e}", flush=True)
            break

        print(log_line, flush=True)

        if best_iteration > 0 and iterations_since_best >= AUTO_PAUSE_ITERS:
            progress["status"] = "paused"
            progress["log_line"] = (
                f"[WORKER] Auto-paused (no improvement for {AUTO_PAUSE_ITERS} iters). "
                f"Best at iter={best_iteration}. Click Start to resume."
            )
            with open(progress_path, "w") as f:
                json.dump(progress, f)
            print(progress["log_line"], flush=True)
            break


def main():
    data_dir = os.environ.get("SWARMCON_DATA_DIR",
                              os.path.dirname(os.path.abspath(__file__)))
    progress_path = os.path.join(data_dir, "train_progress.json")
    weights_path = os.path.join(data_dir, "train_weights.pkl")
    stop_path = os.path.join(data_dir, "train_stop.flag")
    team_size = int(os.environ.get("SWARMCON_TEAM_SIZE", "5"))
    max_steps = int(os.environ.get("SWARMCON_MAX_STEPS", "500"))

    if os.path.exists(stop_path):
        os.remove(stop_path)

    print(f"[WORKER] Dogfight PPO  team_size={team_size}  max_steps={max_steps}", flush=True)
    _run_rllib(data_dir, team_size, max_steps, progress_path, weights_path, stop_path)

    canceled_flag = os.path.join(data_dir, "train_canceled.flag")
    was_canceled = os.path.exists(canceled_flag)
    try:
        with open(progress_path, "r") as f:
            progress = json.load(f)
    except Exception:
        progress = {}
    progress["status"] = "idle" if was_canceled else "paused"
    with open(progress_path, "w") as f:
        json.dump(progress, f)

    if was_canceled:
        best_weights_path = os.path.join(data_dir, "train_weights_best.pkl")
        for path in [weights_path, best_weights_path]:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        try:
            os.remove(canceled_flag)
        except OSError:
            pass

    print("[WORKER] Done", flush=True)


if __name__ == "__main__":
    main()
