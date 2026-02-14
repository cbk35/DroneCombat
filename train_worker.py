"""
Training worker - runs in a separate process so Ray/RLlib can use full CPU
without Flask interference. Communicates via progress.json and weights.pkl.
"""
import json
import os
import pickle
import sys
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ray
from env import DroneSwarmEnv
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.models import ModelCatalog
from ray.rllib.policy.policy import PolicySpec

from models.swarm_model import SwarmFlexModel

ModelCatalog.register_custom_model("SwarmFlexModel", SwarmFlexModel)


def main():
    data_dir = os.environ.get("SWARMCON_DATA_DIR", os.path.dirname(os.path.abspath(__file__)))
    progress_path = os.path.join(data_dir, "train_progress.json")
    weights_path = os.path.join(data_dir, "train_weights.pkl")
    stop_path = os.path.join(data_dir, "train_stop.flag")
    num_agents = int(os.environ.get("SWARMCON_NUM_AGENTS", "8"))

    # Remove stop flag from previous run
    if os.path.exists(stop_path):
        os.remove(stop_path)

    print("[WORKER] Initializing Ray...", flush=True)
    ray.init(
        ignore_reinit_error=True,
        include_dashboard=False,
        log_to_driver=False,
    )

    # Check GPU availability
    device_name = "CPU"
    try:
        import torch
        use_gpu = torch.cuda.is_available()
        if use_gpu:
            device_name = torch.cuda.get_device_name(0) or "GPU"
            print(f"[WORKER] GPU detected: {device_name}", flush=True)
        else:
            print("[WORKER] No GPU, using CPU", flush=True)
    except Exception:
        use_gpu = False

    print("[WORKER] Building PPO...", flush=True)
    config = (
        PPOConfig()
        .environment(
            env=DroneSwarmEnv,
            # Shorter training episodes for faster feedback in the UI.
            # Test simulations still use up to 2000 steps.
            env_config={
                "num_agents": num_agents,
                "max_steps": 200,
                "max_neighbors": 50,
            },
            disable_env_checking=True,
        )
        .framework("torch")
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        # ~2000 agent timesteps per episode (10 agents × 200 steps). 4 env runners
        # collect a few episodes per iteration so progress updates frequently.
        .training(
            train_batch_size=3200 if use_gpu else 2400,
            lr=1e-4,
            model={
                "custom_model": "SwarmFlexModel",
                "_disable_preprocessor_api": True,
            },
        )
        .multi_agent(
            policies={"shared_policy": PolicySpec()},
            policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy",
        )
    )
    try:
        config = config.env_runners(num_env_runners=4)
    except Exception:
        pass

    # Enable GPU for training
    if use_gpu:
        try:
            config = config.resources(num_gpus=1)
            print("[WORKER] GPU enabled (num_gpus=1)", flush=True)
        except Exception:
            try:
                config = config.learners(num_gpus_per_learner=1)
                print("[WORKER] GPU enabled for learner", flush=True)
            except Exception as e:
                print(f"[WORKER] GPU config failed, using CPU: {e}", flush=True)

    algo = config.build()
    if os.path.exists(weights_path):
        try:
            with open(weights_path, "rb") as f:
                weights = pickle.load(f)
            if isinstance(weights, dict) and weights:
                algo.set_weights(weights)
                print("[WORKER] Loaded weights for continue training", flush=True)
        except Exception as e:
            print(f"[WORKER] Could not load weights, starting fresh: {e!r}", flush=True)
    print("[WORKER] Training started!", flush=True)

    # Write initial progress so UI gets device info before first iteration
    with open(progress_path, "w") as f:
        json.dump({
            "status": "training",
            "episodes_total": 0,
            "timesteps_total": 0,
            "episode_reward_mean": 0.0,
            "iteration": 0,
            "device": device_name,
        }, f)

    iteration = 0
    while True:
        if os.path.exists(stop_path):
            print("[WORKER] Stop flag detected, exiting", flush=True)
            break

        iteration += 1
        try:
            result = algo.train()
            if iteration == 1:
                # Debug: log result structure to find reward key
                flat = {k: v for k, v in result.items() if not isinstance(v, (dict, list))}
                reward_keys = [k for k in result.keys() if "reward" in k.lower() or "return" in k.lower()]
                print(f"[WORKER] result reward-related keys: {reward_keys}", flush=True)
                if "env_runners" in result and isinstance(result["env_runners"], dict):
                    er = result["env_runners"]
                    print(f"[WORKER] env_runners keys: {list(er.keys())[:15]}", flush=True)
        except Exception as e:
            print(f"[WORKER] train() error: {e}", flush=True)
            break

        episodes = int(
            result.get("episodes_total")
            or result.get("num_episodes")
            or result.get("training_iteration", 0)
            or 0
        )
        timesteps = int(
            result.get("agent_timesteps_total", result.get("timesteps_total", 0)) or 0
        )
        # RLlib result structure varies; try multiple paths for mean reward
        mean_reward = 0.0
        env_runners = result.get("env_runners") or {}
        if isinstance(env_runners, dict):
            mean_reward = float(
                env_runners.get("episode_return_mean")
                or env_runners.get("episode_reward_mean")
                or 0.0
            )
        if mean_reward == 0.0:
            # Multi-agent: average agent returns if present
            agent_returns = env_runners.get("agent_episode_returns_mean") or {}
            if isinstance(agent_returns, dict) and agent_returns:
                vals = [float(v) for v in agent_returns.values() if v is not None]
                mean_reward = sum(vals) / len(vals) if vals else 0.0
        if mean_reward == 0.0:
            mean_reward = float(
                result.get("episode_reward_mean")
                or result.get("episode_return_mean")
                or 0.0
            )

        progress = {
            "status": "training",
            "episodes_total": episodes,
            "timesteps_total": timesteps,
            "episode_reward_mean": mean_reward,
            "iteration": iteration,
            "device": device_name,
        }
        with open(progress_path, "w") as f:
            json.dump(progress, f)

        with open(weights_path, "wb") as f:
            pickle.dump(algo.get_weights(), f)

        if iteration % 5 == 0:
            print(f"[WORKER] iter={iteration} episodes={episodes} ts={timesteps} reward={mean_reward:.2f}", flush=True)

    # Write final stopped status
    try:
        with open(progress_path, "r") as f:
            progress = json.load(f)
    except Exception:
        progress = {}
    progress["status"] = "paused"
    progress["device"] = device_name
    with open(progress_path, "w") as f:
        json.dump(progress, f)

    print("[WORKER] Done", flush=True)


if __name__ == "__main__":
    main()
