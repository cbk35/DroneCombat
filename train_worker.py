"""
Training worker for red-policy PPO in the dogfight scenario.
Runs in a separate process. Blue convoy drones are scripted by the env,
and only red agents are controlled/trained by RL.
"""
import json
import os
import pickle
import sys
import time
import math
import fcntl
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np


def _safe_float(value, default: float = 0.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


def _acquire_single_worker_lock(lock_path: str):
    """
    Acquire an exclusive non-blocking lock file for this worker process.
    Returns an open file handle that must stay alive for the process lifetime.
    """
    lock_file = open(lock_path, "w")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock_file.close()
        raise
    lock_file.seek(0)
    lock_file.truncate()
    lock_file.write(str(os.getpid()))
    lock_file.flush()
    return lock_file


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

    worker_mode = (os.environ.get("SWARMCON_WORKER_MODE", "local") or "local").strip().lower()
    ray_address = (os.environ.get("SWARMCON_RAY_ADDRESS") or os.environ.get("RAY_ADDRESS") or "").strip()
    if worker_mode not in ("local", "remote"):
        print(f"[WORKER] Invalid SWARMCON_WORKER_MODE={worker_mode!r}; expected local|remote", flush=True)
        return
    if worker_mode == "remote" and not ray_address:
        print("[WORKER] SWARMCON_WORKER_MODE=remote but no SWARMCON_RAY_ADDRESS provided.", flush=True)
        return

    # Decide local vs remote explicitly per run via SWARMCON_WORKER_MODE.
    if not ray.is_initialized():
        if worker_mode == "remote":
            print(f"[WORKER] Connecting to remote Ray at: {ray_address}", flush=True)
            ray.init(
                address=ray_address,
                ignore_reinit_error=True,
                include_dashboard=False,
                log_to_driver=False,
                _temp_dir="/tmp/ray",
            )
        else:
            print("[WORKER] Starting local Ray runtime (SWARMCON_WORKER_MODE=local).", flush=True)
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

    # UI team_size is interpreted as RED drone count.
    red_count = max(2, int(team_size))
    blue_cargo_max = max(1, red_count // 2)

    def _curriculum_active_red(iteration: int) -> int:
        _ = iteration
        # Current training setup keeps all configured red drones active.
        return red_count

    # Training composition is fixed by request:
    # - Blue convoy is cargo-only.
    # - Red blockade is armed-only.
    # Match simulation baseline speed unless explicitly overridden.
    red_max_speed = float(os.environ.get("SWARMCON_RED_MAX_SPEED", "30.0"))
    red_max_accel = float(os.environ.get("SWARMCON_RED_MAX_ACCEL", "5.0"))
    env_config = {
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
        "red_max_speed": red_max_speed,
        "red_max_accel": red_max_accel,
        "red_pursuit_lead_sec": float(os.environ.get("SWARMCON_RED_PURSUIT_LEAD_SEC", "0.55")),
        # Lower floor improves terminal hold and reduces overshoot near cargo.
        "red_min_speed_frac": float(os.environ.get("SWARMCON_RED_MIN_SPEED_FRAC", "0.22")),
        # Slightly tighter command filtering; urgency pipeline pulls alpha lower under maneuver stress.
        "red_action_smoothing": float(os.environ.get("SWARMCON_RED_ACTION_SMOOTHING", "0.17")),
        "red_action_smoothing_urgent": float(os.environ.get("SWARMCON_RED_ACTION_SMOOTHING_URGENT", "0.006")),
        "red_action_deadband": float(os.environ.get("SWARMCON_RED_ACTION_DEADBAND", "0.007")),
        "red_action_deadband_climb": float(os.environ.get("SWARMCON_RED_ACTION_DEADBAND_CLIMB", "0.006")),
        # ~138° max yaw per 0.1s step at full lateral stick (before turn_mul boost).
        "red_max_turn_rad_step": float(os.environ.get("SWARMCON_RED_MAX_TURN_RAD_STEP", str(math.pi * 2.0 / 2.58))),
        "red_fire_threshold": float(os.environ.get("SWARMCON_RED_FIRE_THRESHOLD", "0.25")),
        "red_fire_stops_movement": bool(int(os.environ.get("SWARMCON_RED_FIRE_STOPS_MOVEMENT", "0"))),
        "max_steps": max_steps,
        "reward_scale": float(os.environ.get("SWARMCON_REWARD_SCALE", "0.12")),
        "num_targets": int(os.environ.get("SWARMCON_NUM_TARGETS", "3")),
        "curriculum_enabled": False,
        "curriculum_file": curriculum_path,
        "kpi_log_path": os.path.join(data_dir, "train_episode_kpis.jsonl"),
    }

    # Keep env team-size settings consistent with fixed composition split.
    env_config["blue_team_size"] = blue_cargo_max
    env_config["red_team_size"] = red_count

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
    train_batch_size = 1200 if use_gpu else 600

    # Train only a shared red policy; blue convoy is scripted in the environment.
    # Red has global visibility/objective priors, so default to lower exploration noise.
    red_entropy = float(os.environ.get("SWARMCON_RED_ENTROPY_COEFF", "0.004"))
    red_max_log_std = float(os.environ.get("SWARMCON_RED_MAX_LOG_STD", "0.02"))
    # By default, hide convoy objective/target channels from red policy so it
    # must infer interception from live convoy state instead of leaked targets.
    mask_convoy_target_features = str(
        os.environ.get("SWARMCON_MASK_CONVOY_TARGET_FEATURES", "1")
    ).strip().lower() in ("1", "true", "yes", "on")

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
                                "mask_convoy_target_features": mask_convoy_target_features,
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

    # Remote rollout workers (env_runners) can be tuned via env vars.
    # Defaults target distributed sampling while allowing runtime override.
    default_num_env_runners = 2 if worker_mode == "remote" else 0
    num_env_runners = max(0, int(os.environ.get("SWARMCON_NUM_ENV_RUNNERS", str(default_num_env_runners))))
    sample_timeout_s = max(30, int(os.environ.get("SWARMCON_SAMPLE_TIMEOUT_S", "180")))
    rollout_fragment_length = max(50, int(os.environ.get("SWARMCON_ROLLOUT_FRAGMENT_LENGTH", "100")))
    try:
        config = config.env_runners(
            num_env_runners=num_env_runners,
            sample_timeout_s=sample_timeout_s,
            rollout_fragment_length=rollout_fragment_length,
        )
    except Exception:
        pass
    if use_gpu:
        try:
            config = config.resources(num_gpus=1)
        except Exception:
            pass

    algo = config.build()

    # Optional hard reset path for orchestrators that require guaranteed fresh policy starts.
    force_fresh_start = str(os.environ.get("SWARMCON_FORCE_FRESH_START", "0")).strip().lower() in (
        "1", "true", "yes", "on"
    )
    if force_fresh_start:
        best_weights_path = os.path.join(data_dir, "train_weights_best.pkl")
        removed = 0
        for p in (weights_path, best_weights_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                    removed += 1
                except OSError:
                    pass
        if removed > 0:
            print(f"[WORKER] Fresh start enabled; removed {removed} stale weight file(s).", flush=True)

    if os.path.exists(weights_path):
        try:
            with open(weights_path, "rb") as f:
                w = pickle.load(f)
            if isinstance(w, dict) and w.get("_mode") == "rllib":
                loaded = w.get("weights", w)
                if isinstance(loaded, dict):
                    # Compatibility with older checkpoint key names.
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
            # Compatibility aliases used by external smoke scripts/tools.
            "reward_mean": 0.0, "reward_ema": 0.0,
            "intercept_rate": 0.0, "escape_rate": 0.0,
            "device": device_name,
            "log_line": "[WORKER] Dogfight PPO red-policy training started",
        }, f)

    print("[WORKER] Dogfight PPO red-policy training started!", flush=True)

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
    kpi_log_path = os.path.join(data_dir, "train_episode_kpis.jsonl")
    kpi_read_offset = 0
    kpi_window_size = max(20, int(os.environ.get("SWARMCON_KPI_WINDOW_EPISODES", "100")))
    recent_winners = deque(maxlen=kpi_window_size)
    recent_intercepts = deque(maxlen=kpi_window_size)
    recent_escapes = deque(maxlen=kpi_window_size)
    recent_tti = deque(maxlen=kpi_window_size)
    recent_in_range_frac = deque(maxlen=kpi_window_size)
    recent_min_dist = deque(maxlen=kpi_window_size)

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
        # Training is red-only; normalize mean reward by trained agents.
        n_agents = max(1, red_count)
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

        # Pull episode KPIs generated by DogfightEnv and keep a rolling window.
        try:
            if os.path.exists(kpi_log_path):
                with open(kpi_log_path, "r") as kf:
                    kf.seek(kpi_read_offset)
                    for line in kf:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        winner = str(row.get("winner") or "")
                        recent_winners.append(winner)
                        recent_intercepts.append(1 if int(row.get("cargo_intercepted", 0) or 0) > 0 else 0)
                        recent_escapes.append(1 if int(row.get("cargo_escaped", 0) or 0) > 0 else 0)
                        tti = row.get("time_to_intercept_steps")
                        if tti is not None:
                            tti_f = _safe_float(tti, float("nan"))
                            if math.isfinite(tti_f):
                                recent_tti.append(float(tti_f))
                        recent_in_range_frac.append(_safe_float(row.get("cargo_in_range_fraction"), 0.0))
                        recent_min_dist.append(_safe_float(row.get("avg_min_red_cargo_dist"), 0.0))
                    kpi_read_offset = kf.tell()
        except OSError:
            pass

        wins_red = sum(1 for w in recent_winners if w == "red")
        wins_blue = sum(1 for w in recent_winners if w == "blue")
        draws = sum(1 for w in recent_winners if w not in ("red", "blue"))
        kpi_n = max(1, len(recent_winners))
        intercept_rate = float(sum(recent_intercepts) / max(1, len(recent_intercepts)))
        escape_rate = float(sum(recent_escapes) / max(1, len(recent_escapes)))
        mean_time_to_intercept = float(sum(recent_tti) / len(recent_tti)) if recent_tti else 0.0
        cargo_in_range_fraction = float(sum(recent_in_range_frac) / len(recent_in_range_frac)) if recent_in_range_frac else 0.0
        avg_min_red_cargo_dist = float(sum(recent_min_dist) / len(recent_min_dist)) if recent_min_dist else 0.0

        log_line = (f"[WORKER] iter={iteration} ep={episodes} ts={timesteps} "
                    f"envs={num_env_runners} reward_mean={mean_reward:.2f} ema={ema_reward:.2f} "
                    f"best={best_mean_reward:.2f} int={intercept_rate:.2f} esc={escape_rate:.2f}{loss_str}")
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
            "worker_mode": worker_mode,
            "num_env_runners": num_env_runners,
            "kpi_window_episodes": kpi_window_size,
            "kpi_window_count": len(recent_winners),
            "cargo_intercept_rate": intercept_rate,
            "cargo_escape_rate": escape_rate,
            "mean_time_to_intercept_steps": mean_time_to_intercept,
            "kpi_wins_red": wins_red,
            "kpi_wins_blue": wins_blue,
            "kpi_draws": draws,
            "cargo_in_range_fraction": cargo_in_range_fraction,
            "avg_min_red_cargo_distance": avg_min_red_cargo_dist,
            "device": device_name, "log_line": log_line,
            # Compatibility aliases for dashboards/scripts expecting short names.
            "reward_mean": float(mean_reward),
            "reward_ema": float(ema_reward),
            "intercept_rate": intercept_rate,
            "escape_rate": escape_rate,
            "fraction_steps_cargo_in_range": cargo_in_range_fraction,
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
    lock_path = os.path.join(data_dir, "train_progress.lock")
    kpi_log_path = os.path.join(data_dir, "train_episode_kpis.jsonl")
    team_size = int(os.environ.get("SWARMCON_TEAM_SIZE", "5"))
    max_steps = int(os.environ.get("SWARMCON_MAX_STEPS", "500"))

    try:
        lock_file = _acquire_single_worker_lock(lock_path)
    except OSError:
        print("[WORKER] Another worker owns train_progress.lock; refusing to start.", flush=True)
        try:
            with open(progress_path, "w") as f:
                json.dump({
                    "status": "error",
                    "train_mode": "rllib",
                    "log_line": "[WORKER] Startup aborted: another worker is already running.",
                }, f)
        except OSError:
            pass
        return

    if os.path.exists(stop_path):
        os.remove(stop_path)
    if os.path.exists(kpi_log_path):
        try:
            os.remove(kpi_log_path)
        except OSError:
            pass

    red_count = max(2, int(team_size))
    blue_cargo_max = max(1, red_count // 2)
    print(
        f"[WORKER] Dogfight PPO red_team={red_count} "
        f"blue_cargo_range=1..{blue_cargo_max} red_max_speed={float(os.environ.get('SWARMCON_RED_MAX_SPEED', '30.0')):.1f} "
        f"red_max_accel={float(os.environ.get('SWARMCON_RED_MAX_ACCEL', '5.0')):.1f} "
        f"red_min_speed_frac={float(os.environ.get('SWARMCON_RED_MIN_SPEED_FRAC', '0.15')):.2f} "
        f"red_action_smoothing={float(os.environ.get('SWARMCON_RED_ACTION_SMOOTHING', '0.28')):.3f} "
        f"red_action_deadband={float(os.environ.get('SWARMCON_RED_ACTION_DEADBAND', '0.015')):.3f} "
        f"red_fire_threshold={float(os.environ.get('SWARMCON_RED_FIRE_THRESHOLD', '0.25')):.2f} "
        f"red_fire_stops_movement={bool(int(os.environ.get('SWARMCON_RED_FIRE_STOPS_MOVEMENT', '0')))} "
        f"max_steps={max_steps} "
        f"worker_mode={(os.environ.get('SWARMCON_WORKER_MODE', 'local') or 'local').strip().lower()}",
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
    try:
        lock_file.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
