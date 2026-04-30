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
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np


def _safe_float(value, default: float = 0.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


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

    # By default this will start a local Ray runtime on the machine where
    # the Flask server runs. To run training on a remote GPU cluster, set
    # `SWARMCON_RAY_ADDRESS` to the Ray head address (e.g. "HOST:6379")
    # so we connect instead of starting local Ray.
    if not ray.is_initialized():
        ray_address = os.environ.get("SWARMCON_RAY_ADDRESS") or os.environ.get("RAY_ADDRESS")
        if ray_address:
            print(f"[WORKER] Connecting to remote Ray at: {ray_address}", flush=True)
            ray.init(
                address=ray_address,
                ignore_reinit_error=True,
                include_dashboard=False,
                log_to_driver=False,
                _temp_dir="/tmp/ray",
            )
        else:
            print("[WORKER] Starting local Ray runtime (no SWARMCON_RAY_ADDRESS set).", flush=True)
            ray.init(
                ignore_reinit_error=True,
                include_dashboard=False,
                log_to_driver=False,
                _temp_dir="/tmp/ray",
            )

    import torch
    use_gpu = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if use_gpu else "CPU"
    print(f"[WORKER] Device: {device_name}", flush=True)

    curriculum_path = os.path.join(data_dir, "train_curriculum.json")

    # UI team_size is interpreted as TOTAL agents; split evenly across teams.
    total_agents = max(2, int(team_size))
    per_team = max(1, total_agents // 2)
    total_agents = per_team * 2

    def _curriculum_active_red(iteration: int) -> int:
        _ = iteration
        # Fixed lineup mode: keep all red drones active.
        return per_team

    # Training composition is fixed by request:
    # - Blue convoy is cargo-only.
    # - Red blockade is armed-only.
    env_config = {
        "composition": {
            "blue": {
                "cargo": per_team,
                "armed": 0,
                "interceptor": 0,
                "armed_interceptor": 0,
            },
            "red": {
                "cargo": 0,
                "armed": per_team,
                "interceptor": 0,
                "armed_interceptor": 0,
            },
        },
        "max_steps": max_steps,
        "reward_scale": 0.1,
        "num_targets": int(os.environ.get("SWARMCON_NUM_TARGETS", "3")),
        "curriculum_enabled": False,
        "curriculum_file": curriculum_path,
    }

    # Keep env team-size settings consistent with fixed composition split.
    env_config["blue_team_size"] = per_team
    env_config["red_team_size"] = per_team

    try:
        with open(curriculum_path, "w") as f:
            json.dump({
                "iteration": 1,
                "active_red_count": _curriculum_active_red(1),
            }, f)
    except OSError as e:
        print(f"[WORKER] Could not write initial curriculum: {e!r}", flush=True)

    # Keep early iterations responsive so UI status updates arrive quickly
    # instead of sitting at "Starting..." for several minutes.
    train_batch_size = 800 if use_gpu else 400

    # Train only a shared red policy; blue convoy is scripted in the environment.
    red_entropy = float(os.environ.get("SWARMCON_RED_ENTROPY_COEFF", "0.012"))
    red_max_log_std = float(os.environ.get("SWARMCON_RED_MAX_LOG_STD", "0.065"))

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
            train_batch_size=train_batch_size,
            lr=3e-4,
            # Baseline entropy for the shared red policy.
            entropy_coeff=red_entropy,
            grad_clip=1.0,
            vf_clip_param=5000.0,
            model={"custom_model": "DogfightModel",
                   "_disable_preprocessor_api": True},
        )
        .multi_agent(
            policies={
                "red_policy": PolicySpec(
                    config={
                        "entropy_coeff": red_entropy,
                        "model": {
                            "custom_model_config": {
                                "mask_convoy_target_features": True,
                                "max_log_std": red_max_log_std,
                            },
                        },
                    }
                ),
            },
            policy_mapping_fn=lambda agent_id, *a, **kw: "red_policy",
            policies_to_train=["red_policy"],
        )
    )

    # Use local sampling by default to avoid remote rollout worker instability in
    # constrained deployments (worker flaps can cause zero-sample iterations).
    num_env_runners = 0
    try:
        config = config.env_runners(
            num_env_runners=num_env_runners,
            sample_timeout_s=180,
            rollout_fragment_length=100,
        )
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
                loaded = w.get("weights", w)
                if isinstance(loaded, dict):
                    # Backward compatibility with older blue/red or shared checkpoints.
                    if "red_policy" in loaded:
                        loaded = {"red_policy": loaded["red_policy"]}
                    elif "shared_policy" in loaded:
                        loaded = {"red_policy": loaded["shared_policy"]}
                algo.set_weights(loaded)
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
    ema_reward: float | None = None
    EMA_ALPHA = 0.2

    while True:
        if os.path.exists(stop_path):
            break

        iteration += 1
        active_red = _curriculum_active_red(iteration)
        try:
            with open(curriculum_path, "w") as f:
                json.dump({"iteration": iteration, "active_red_count": active_red}, f)
        except OSError as e:
            print(f"[WORKER] Could not write curriculum: {e!r}", flush=True)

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
            steps_per_ep = total_agents * max_steps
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
            raw_return = _safe_float(
                er.get("episode_return_mean"),
                _safe_float(er.get("episode_reward_mean"), 0.0),
            )
        if abs(raw_return) <= 1e-12:
            ar = er.get("agent_episode_returns_mean") or {}
            if isinstance(ar, dict) and ar:
                vals = [_safe_float(v, float("nan")) for v in ar.values() if v is not None]
                vals = [v for v in vals if math.isfinite(v)]
                raw_return = sum(vals) / len(vals) if vals else 0.0
                from_agent = True
        if abs(raw_return) <= 1e-12:
            raw_return = _safe_float(result.get("episode_reward_mean"), 0.0)
        n_agents = total_agents
        mean_reward = raw_return if from_agent else (raw_return / n_agents if n_agents else raw_return)
        mean_reward = _safe_float(mean_reward, 0.0)

        loss_str = ""
        try:
            info = result.get("info") or {}
            learner = info.get("learner") or {}
            ps = learner.get("shared_policy") or learner.get("default_policy") or {}
            stats = ps.get("learner_stats") or ps
            tl = stats.get("total_loss")
            if tl is not None:
                tl_f = _safe_float(tl, float("nan"))
                if math.isfinite(tl_f):
                    loss_str = f" loss={tl_f:.3f}"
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

        if not math.isfinite(mean_reward):
            mean_reward = 0.0
        ema_reward = mean_reward if ema_reward is None else (EMA_ALPHA * mean_reward + (1.0 - EMA_ALPHA) * ema_reward)
        log_line = (f"[WORKER] iter={iteration} ep={episodes} ts={timesteps} "
                    f"envs={num_env_runners} reward_mean={mean_reward:.2f} ema={ema_reward:.2f} "
                    f"best={best_mean_reward:.2f}{loss_str}")
        progress = {
            "status": "training", "train_mode": "rllib",
            "episodes_total": episodes, "timesteps_total": timesteps,
            "episode_reward_mean": float(mean_reward), "iteration": iteration,
            "episode_reward_ema": float(ema_reward),
            "best_episode_reward_mean": _safe_float(best_mean_reward, 0.0),
            "best_iteration": best_iteration,
            "best_episodes_total": best_episodes,
            "best_timesteps_total": best_timesteps,
            "curriculum_active_red": active_red,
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

    per_team = max(1, max(2, team_size) // 2)
    print(
        f"[WORKER] Dogfight PPO  total_agents={per_team*2}  "
        f"blue_team={per_team}  red_team={per_team}  max_steps={max_steps}",
        flush=True,
    )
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
