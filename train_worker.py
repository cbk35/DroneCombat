"""
Training worker - runs in a separate process.
Supports three modes (via SWARMCON_TRAIN_MODE):
- "evolutionary": per-drone policies, run 10 episodes per eval, average reward, replicate top
- "evolutionary_shared": population of policies, all drones use same policy per episode, evolve population
- "rllib": RLlib PPO with shared policy across all drones
"""
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from env import DroneSwarmEnv
from env.recording_env import RecordingDroneSwarmEnv
from models.drone_policy import DronePolicy

TRAIN_MODE_EVOLUTIONARY = "evolutionary"
TRAIN_MODE_EVOLUTIONARY_SHARED = "evolutionary_shared"
TRAIN_MODE_RLLIB = "rllib"


def _run_evolutionary(data_dir: str, num_agents: int, max_steps: int, progress_path: str, weights_path: str, stop_path: str):
    """Evolutionary training: per-drone policies, replicate top reward."""
    device_name = "CPU"
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        device_name = torch.cuda.get_device_name(0) or "GPU"
    if use_gpu:
        print(f"[WORKER] GPU detected: {device_name}", flush=True)
    else:
        print("[WORKER] No GPU, using CPU", flush=True)
    device = torch.device("cuda" if use_gpu else "cpu")

    policies: dict[str, DronePolicy] = {}
    for i in range(num_agents):
        aid = f"drone_{i}"
        policies[aid] = DronePolicy(seed=i).to(device)

    if os.path.exists(weights_path):
        try:
            with open(weights_path, "rb") as f:
                loaded = pickle.load(f)
            if isinstance(loaded, dict) and "_mode" not in loaded:
                for aid, state in loaded.items():
                    if aid in policies and isinstance(state, dict):
                        try:
                            policies[aid].load_state_dict(state)
                        except Exception:
                            pass
                print("[WORKER] Loaded evolutionary weights for continue training", flush=True)
        except Exception as e:
            print(f"[WORKER] Could not load weights, starting fresh: {e!r}", flush=True)

    env = RecordingDroneSwarmEnv({"num_agents": num_agents, "max_steps": max_steps, "max_neighbors": 50})
    mutation_std = 0.08
    top_fraction = 0.5

    episodes_per_eval = 10
    episode = 0
    with open(progress_path, "w") as f:
        json.dump({
            "status": "training",
            "train_mode": TRAIN_MODE_EVOLUTIONARY,
            "episodes_total": 0,
            "timesteps_total": 0,
            "episode_reward_mean": 0.0,
            "iteration": 0,
            "device": device_name,
            "log_line": "[WORKER] Evolutionary training started",
        }, f)
    timesteps_total = 0
    reward_history: list[float] = []

    while True:
        if os.path.exists(stop_path):
            break

        # Accumulate rewards over N episodes per drone
        agent_ids = list(policies.keys())
        drone_reward_sums: dict[str, list[float]] = {aid: [] for aid in agent_ids}

        for _ in range(episodes_per_eval):
            if os.path.exists(stop_path):
                break
            obs, _ = env.reset()
            episode_rewards: dict[str, float] = {aid: 0.0 for aid in env.agents}

            while True:
                actions = {}
                for aid, a_obs in obs.items():
                    if env.lifetimes.get(aid, 0.0) <= 0.0:
                        actions[aid] = np.array([0.0, 0.0], dtype=np.float32)
                    else:
                        actions[aid] = policies[aid].act(a_obs, explore=True, noise_std=0.14)

                obs, rewards, terminateds, _, infos = env.step(actions)
                timesteps_total += len(env.agents)

                if terminateds.get("__all__", False):
                    for aid in env.agents:
                        episode_rewards[aid] = infos.get(aid, {}).get("cumulative_total", 0.0)
                    break

            for aid in agent_ids:
                drone_reward_sums[aid].append(episode_rewards.get(aid, 0.0))
            episode += 1

        if os.path.exists(stop_path):
            break

        n_ep = len(drone_reward_sums[agent_ids[0]])
        if n_ep == 0:
            continue

        # Average reward per drone over the N episodes
        avg_rewards: dict[str, float] = {
            aid: sum(drone_reward_sums[aid]) / len(drone_reward_sums[aid])
            for aid in agent_ids
        }

        ranked = sorted(agent_ids, key=lambda a: avg_rewards[a], reverse=True)
        n_top = max(1, int(len(ranked) * top_fraction))
        top_ids = ranked[:n_top]
        bottom_ids = ranked[n_top:]

        for i, bot_id in enumerate(bottom_ids):
            src_id = top_ids[i % len(top_ids)]
            src_state = policies[src_id].state_dict()
            new_state = {}
            for k, v in src_state.items():
                v_copy = v.clone()
                if mutation_std > 0 and v.dtype in (torch.float32, torch.float64):
                    v_copy = v_copy + torch.randn_like(v_copy, device=v.device) * mutation_std
                new_state[k] = v_copy
            policies[bot_id].load_state_dict(new_state)

        mean_reward = sum(avg_rewards.values()) / len(avg_rewards)
        reward_history.append(mean_reward)
        if len(reward_history) > 100:
            reward_history.pop(0)

        log_line = f"[WORKER] ep={episode} ts={timesteps_total} ep_return_mean={mean_reward:.2f} (avg of {episodes_per_eval} ep/eval)"
        progress = {
            "status": "training",
            "train_mode": TRAIN_MODE_EVOLUTIONARY,
            "episodes_total": episode,
            "timesteps_total": timesteps_total,
            "episode_reward_mean": float(np.mean(reward_history)),
            "iteration": episode,
            "device": device_name,
            "log_line": log_line,
        }
        with open(progress_path, "w") as f:
            json.dump(progress, f)

        weights = {aid: p.state_dict() for aid, p in policies.items()}
        try:
            with open(weights_path, "wb") as f:
                pickle.dump(weights, f)
        except OSError as e:
            if os.path.exists(weights_path):
                try:
                    os.remove(weights_path)
                except OSError:
                    pass
            print(f"[WORKER] Failed to save weights: {e}", flush=True)
            raise

        if episode % episodes_per_eval == 0:
            print(f"[WORKER] ep={episode} ts={timesteps_total} ep_return_mean={mean_reward:.2f} (avg of {episodes_per_eval} ep/eval)", flush=True)

    return progress_path, device_name


def _run_evolutionary_shared(data_dir: str, num_agents: int, max_steps: int, progress_path: str, weights_path: str, stop_path: str):
    """Evolutionary training with shared policy: population of policies, all drones use same policy per episode."""
    device_name = "CPU"
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        device_name = torch.cuda.get_device_name(0) or "GPU"
    if use_gpu:
        print(f"[WORKER] GPU detected: {device_name}", flush=True)
    else:
        print("[WORKER] No GPU, using CPU", flush=True)
    device = torch.device("cuda" if use_gpu else "cpu")

    population_size = 8
    policies: list[DronePolicy] = [DronePolicy(seed=i).to(device) for i in range(population_size)]

    if os.path.exists(weights_path):
        try:
            with open(weights_path, "rb") as f:
                loaded = pickle.load(f)
            if isinstance(loaded, dict) and loaded.get("_mode") == TRAIN_MODE_EVOLUTIONARY_SHARED:
                pop = loaded.get("population")
                if isinstance(pop, list) and len(pop) >= population_size:
                    for i, state in enumerate(pop[:population_size]):
                        if isinstance(state, dict):
                            try:
                                policies[i].load_state_dict(state)
                            except Exception:
                                pass
                    print("[WORKER] Loaded evolutionary_shared weights for continue training", flush=True)
                elif "policy" in loaded and isinstance(loaded["policy"], dict):
                    for p in policies:
                        try:
                            p.load_state_dict(loaded["policy"])
                        except Exception:
                            pass
                    print("[WORKER] Loaded evolutionary_shared single policy for continue training", flush=True)
        except Exception as e:
            print(f"[WORKER] Could not load weights, starting fresh: {e!r}", flush=True)

    env = RecordingDroneSwarmEnv({"num_agents": num_agents, "max_steps": max_steps, "max_neighbors": 50})
    mutation_std = 0.12
    top_fraction = 0.5
    noise_std = 0.12

    generation = 0
    with open(progress_path, "w") as f:
        json.dump({
            "status": "training",
            "train_mode": TRAIN_MODE_EVOLUTIONARY_SHARED,
            "episodes_total": 0,
            "timesteps_total": 0,
            "episode_reward_mean": 0.0,
            "iteration": 0,
            "device": device_name,
            "log_line": "[WORKER] Evolutionary (shared) training started",
        }, f)
    timesteps_total = 0
    reward_history: list[float] = []

    while True:
        if os.path.exists(stop_path):
            break

        policy_rewards: list[tuple[int, float]] = []
        for policy_idx in range(population_size):
            if os.path.exists(stop_path):
                break
            obs, _ = env.reset()
            episode_rewards: dict[str, float] = {aid: 0.0 for aid in env.agents}
            policy = policies[policy_idx]

            while True:
                actions = {}
                for aid, a_obs in obs.items():
                    if env.lifetimes.get(aid, 0.0) <= 0.0:
                        actions[aid] = np.array([0.0, 0.0], dtype=np.float32)
                    else:
                        actions[aid] = policy.act(a_obs, explore=True, noise_std=noise_std)
                obs, rewards, terminateds, _, infos = env.step(actions)
                timesteps_total += len(env.agents)
                if terminateds.get("__all__", False):
                    for aid in env.agents:
                        episode_rewards[aid] = infos.get(aid, {}).get("cumulative_total", 0.0)
                    break

            mean_r = sum(episode_rewards.values()) / len(episode_rewards)
            policy_rewards.append((policy_idx, mean_r))
            reward_history.append(mean_r)
            if len(reward_history) > 100:
                reward_history.pop(0)

        if os.path.exists(stop_path):
            break

        ranked = sorted(policy_rewards, key=lambda x: x[1], reverse=True)
        n_top = max(1, int(population_size * top_fraction))
        top_indices = [ranked[i][0] for i in range(n_top)]
        bottom_indices = [ranked[i][0] for i in range(n_top, population_size)]

        for i, bot_idx in enumerate(bottom_indices):
            src_idx = top_indices[i % len(top_indices)]
            src_state = policies[src_idx].state_dict()
            new_state = {}
            for k, v in src_state.items():
                v_copy = v.clone()
                if mutation_std > 0 and v.dtype in (torch.float32, torch.float64):
                    v_copy = v_copy + torch.randn_like(v_copy, device=v.device) * mutation_std
                new_state[k] = v_copy
            policies[bot_idx].load_state_dict(new_state)

        generation += 1
        mean_reward = sum(r for _, r in policy_rewards) / len(policy_rewards)
        best_reward = ranked[0][1]

        log_line = f"[WORKER] gen={generation} ep={generation * population_size} ts={timesteps_total} ep_return_mean={mean_reward:.2f} best={best_reward:.2f}"
        progress = {
            "status": "training",
            "train_mode": TRAIN_MODE_EVOLUTIONARY_SHARED,
            "episodes_total": generation * population_size,
            "timesteps_total": timesteps_total,
            "episode_reward_mean": float(np.mean(reward_history)),
            "iteration": generation,
            "device": device_name,
            "log_line": log_line,
        }
        with open(progress_path, "w") as f:
            json.dump(progress, f)

        population_weights = [p.state_dict() for p in policies]
        best_policy_state = policies[ranked[0][0]].state_dict()
        try:
            with open(weights_path, "wb") as f:
                pickle.dump({
                    "_mode": TRAIN_MODE_EVOLUTIONARY_SHARED,
                    "population": population_weights,
                    "policy": best_policy_state,
                }, f)
        except OSError as e:
            if os.path.exists(weights_path):
                try:
                    os.remove(weights_path)
                except OSError:
                    pass
            print(f"[WORKER] Failed to save weights: {e}", flush=True)
            raise

        if generation % 5 == 0:
            print(f"[WORKER] gen={generation} ep={generation * population_size} ts={timesteps_total} ep_return_mean={mean_reward:.2f} best={best_reward:.2f}", flush=True)

    return progress_path, device_name


def _run_rllib(data_dir: str, num_agents: int, max_steps: int, progress_path: str, weights_path: str, stop_path: str):
    """RLlib PPO training: shared policy across all drones."""
    import ray
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.models import ModelCatalog
    from ray.rllib.policy.policy import PolicySpec
    from models.swarm_model import SwarmFlexModel

    ModelCatalog.register_custom_model("SwarmFlexModel", SwarmFlexModel)

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)

    device_name = "CPU"
    try:
        import torch as t
        use_gpu = t.cuda.is_available()
        if use_gpu:
            device_name = t.cuda.get_device_name(0) or "GPU"
            print(f"[WORKER] GPU detected: {device_name}", flush=True)
        else:
            print("[WORKER] No GPU, using CPU", flush=True)
    except Exception:
        use_gpu = False

    env_config = {
        "num_agents": num_agents,
        "max_steps": max_steps,
        "max_neighbors": 50,
        "reward_scale": 0.01,  # Scale rewards so returns ~[-50,1]; vf_clip_param must match
    }
    # LR schedule: decay after ~200–300 iters to avoid post-peak collapse (timestep = agent steps)
    # ~38k agent steps/iter → 2e6 ≈ 52 iters, 5e6 ≈ 130 iters, 1e7 ≈ 260 iters
    lr_schedule = [[0, 1e-4], [2e6, 6e-5], [5e6, 3e-5], [1e7, 1.5e-5]]
    config = (
        PPOConfig()
        .environment(
            env=RecordingDroneSwarmEnv,
            env_config=env_config,
            disable_env_checking=True,
        )
        .framework("torch")
        .api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
        .training(
            train_batch_size=6400 if use_gpu else 4800,
            lr=1e-4,
            lr_schedule=lr_schedule,
            entropy_coeff=0.01,
            grad_clip=1.0,  # Was 0.5 - too tight, slowed policy updates
            vf_clip_param=5000.0,  # Must exceed max squared value error; returns ~-50 → (50)^2=2500
            model={"custom_model": "SwarmFlexModel", "_disable_preprocessor_api": True},
        )
        .multi_agent(
            policies={"shared_policy": PolicySpec()},
            policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy",
        )
    )
    num_env_runners = 4
    try:
        config = config.env_runners(num_env_runners=num_env_runners)
    except Exception:
        pass

    if use_gpu:
        try:
            config = config.resources(num_gpus=1)
        except Exception:
            try:
                config = config.learners(num_gpus_per_learner=1)
            except Exception:
                pass

    algo = config.build()

    if os.path.exists(weights_path):
        try:
            with open(weights_path, "rb") as f:
                w = pickle.load(f)
            if isinstance(w, dict) and "_mode" in w and w["_mode"] == TRAIN_MODE_RLLIB:
                algo.set_weights(w.get("weights", w))
                print("[WORKER] Loaded RLlib weights for continue training", flush=True)
        except Exception as e:
            print(f"[WORKER] Could not load weights: {e!r}", flush=True)

    with open(progress_path, "w") as f:
        json.dump({
            "status": "training",
            "train_mode": TRAIN_MODE_RLLIB,
            "episodes_total": 0,
            "timesteps_total": 0,
            "episode_reward_mean": 0.0,
            "iteration": 0,
            "device": device_name,
            "log_line": "[WORKER] RLlib PPO training started",
        }, f)

    print("[WORKER] RLlib PPO training started!", flush=True)
    iteration = 0
    ep_cum = 0
    ts_cum = 0
    prev_rl_ep = 0
    prev_rl_ts = 0
    best_mean_reward = float("-inf")
    best_iteration = 0
    best_weights_path = os.path.join(data_dir, "train_weights_best.pkl")
    iterations_since_best = 0
    AUTO_PAUSE_ITERS = 100  # auto-pause when mean return below best for this many iters (not cancel)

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
        rl_ep = int(
            result.get("episodes_total")
            or result.get("num_episodes")
            or er.get("num_episodes_lifetime")
            or 0
        )
        ep_this_iter = int(er.get("num_episodes") or 0)  # per-iteration count
        rl_ts = int(result.get("agent_timesteps_total", result.get("timesteps_total", 0)) or 0)
        ep_delta = max(0, rl_ep - prev_rl_ep) if rl_ep > 0 else ep_this_iter
        ts_delta = max(0, rl_ts - prev_rl_ts)
        # Fallback: estimate episodes from timesteps when RLlib doesn't report them
        if ep_delta == 0 and ts_delta > 0:
            steps_per_ep = num_agents * max_steps
            if steps_per_ep > 0:
                ep_delta = max(1, ts_delta // steps_per_ep)
        prev_rl_ep = rl_ep
        prev_rl_ts = rl_ts
        ep_cum += ep_delta
        ts_cum += ts_delta
        episodes = ep_cum
        timesteps = ts_cum
        raw_return = 0.0
        from_agent_returns = False
        er = result.get("env_runners") or {}
        if isinstance(er, dict):
            raw_return = float(er.get("episode_return_mean") or er.get("episode_reward_mean") or 0.0)
        if raw_return == 0.0:
            ar = er.get("agent_episode_returns_mean") or {}
            if isinstance(ar, dict) and ar:
                vals = [float(v) for v in ar.values() if v is not None]
                raw_return = sum(vals) / len(vals) if vals else 0.0
                from_agent_returns = True
        if raw_return == 0.0:
            raw_return = float(result.get("episode_reward_mean") or result.get("episode_return_mean") or 0.0)
        # RLlib multi-agent episode_return is sum of all agents; convert to mean per agent for comparability
        mean_reward = raw_return if from_agent_returns else (raw_return / num_agents if num_agents > 0 else raw_return)

        # Extract learner stats (total_loss, policy_loss, vf_loss) if available
        loss_str = ""
        try:
            info = result.get("info") or {}
            learner = info.get("learner") or {}
            policy_stats = learner.get("shared_policy") or learner.get("default_policy") or {}
            stats = policy_stats.get("learner_stats") or policy_stats
            total_loss = stats.get("total_loss")
            if total_loss is not None:
                loss_str = f" loss={float(total_loss):.3f}"
        except (TypeError, KeyError):
            pass

        if mean_reward > best_mean_reward:
            best_mean_reward = mean_reward
            best_iteration = iteration
            iterations_since_best = 0
            try:
                with open(best_weights_path, "wb") as f:
                    pickle.dump({"_mode": TRAIN_MODE_RLLIB, "weights": algo.get_weights()}, f)
                print(f"[WORKER] New best ep_return_mean={mean_reward:.2f} at iter={iteration}", flush=True)
            except OSError:
                pass
        else:
            if best_iteration > 0:
                iterations_since_best += 1

        log_line = f"[WORKER] iter={iteration} ep={episodes} ts={timesteps} envs={num_env_runners} ep_return_mean={mean_reward:.2f}{loss_str}"
        progress = {
            "status": "training",
            "train_mode": TRAIN_MODE_RLLIB,
            "episodes_total": episodes,
            "timesteps_total": timesteps,
            "episode_reward_mean": mean_reward,
            "iteration": iteration,
            "best_episode_reward_mean": best_mean_reward,
            "best_iteration": best_iteration,
            "device": device_name,
            "log_line": log_line,
        }
        with open(progress_path, "w") as f:
            json.dump(progress, f)

        rllib_weights = algo.get_weights()
        try:
            with open(weights_path, "wb") as f:
                pickle.dump({"_mode": TRAIN_MODE_RLLIB, "weights": rllib_weights}, f)
        except OSError as e:
            if os.path.exists(weights_path):
                try:
                    os.remove(weights_path)
                except OSError:
                    pass
            print(f"[WORKER] Failed to save weights: {e}", flush=True)
            raise

        if iteration % 5 == 0:
            print(f"[WORKER] iter={iteration} ep={episodes} ts={timesteps} envs={num_env_runners} ep_return_mean={mean_reward:.2f}{loss_str}", flush=True)

        if best_iteration > 0 and iterations_since_best >= AUTO_PAUSE_ITERS:
            progress["status"] = "paused"
            progress["log_line"] = f"[WORKER] Auto-paused (no improvement for {AUTO_PAUSE_ITERS} iters). Best at iter={best_iteration}. Click Start to resume."
            with open(progress_path, "w") as f:
                json.dump(progress, f)
            print(progress["log_line"], flush=True)
            break

    return progress_path, device_name


def main():
    data_dir = os.environ.get("SWARMCON_DATA_DIR", os.path.dirname(os.path.abspath(__file__)))
    progress_path = os.path.join(data_dir, "train_progress.json")
    weights_path = os.path.join(data_dir, "train_weights.pkl")
    stop_path = os.path.join(data_dir, "train_stop.flag")
    num_agents = int(os.environ.get("SWARMCON_NUM_AGENTS", "8"))
    max_steps = int(os.environ.get("SWARMCON_MAX_STEPS", "300"))
    train_mode = (os.environ.get("SWARMCON_TRAIN_MODE", "evolutionary")).lower().strip()

    if train_mode not in (TRAIN_MODE_EVOLUTIONARY, TRAIN_MODE_EVOLUTIONARY_SHARED, TRAIN_MODE_RLLIB):
        train_mode = TRAIN_MODE_EVOLUTIONARY

    if os.path.exists(stop_path):
        os.remove(stop_path)

    print(f"[WORKER] Training mode: {train_mode} num_agents={num_agents} max_steps={max_steps}", flush=True)

    if train_mode == TRAIN_MODE_RLLIB:
        _run_rllib(data_dir, num_agents, max_steps, progress_path, weights_path, stop_path)
    elif train_mode == TRAIN_MODE_EVOLUTIONARY_SHARED:
        _run_evolutionary_shared(data_dir, num_agents, max_steps, progress_path, weights_path, stop_path)
    else:
        _run_evolutionary(data_dir, num_agents, max_steps, progress_path, weights_path, stop_path)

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
        for path, name in [(weights_path, "train_weights.pkl"), (best_weights_path, "train_weights_best.pkl")]:
            if os.path.exists(path):
                try:
                    os.remove(path)
                    print(f"[WORKER] Removed {name} (canceled)", flush=True)
                except OSError as e:
                    print(f"[WORKER] Could not remove {name}: {e}", flush=True)
        try:
            os.remove(canceled_flag)
        except OSError:
            pass

    print("[WORKER] Done", flush=True)


if __name__ == "__main__":
    main()
