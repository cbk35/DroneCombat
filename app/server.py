import atexit
import json
import os
import pickle
from datetime import datetime
import subprocess
import sys
import threading
import time
import traceback
from typing import Dict

import numpy as np
import torch
from flask import jsonify, request, send_file

import app  # use module to access up-to-date SocketIO instance
from env import DroneSwarmEnv
from env.swarm_env import (
    BORDER_MARGIN,
    COLLISION_DIST,
    COLLISION_KILL_RADIUS,
    FIELD_SIZE,
    TIMESTEP_SEC,
)
from models.drone_policy import DronePolicy

# Project root for worker data files
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROGRESS_PATH = os.path.join(_PROJECT_ROOT, "train_progress.json")
_WEIGHTS_PATH = os.path.join(_PROJECT_ROOT, "train_weights.pkl")
_BEST_WEIGHTS_PATH = os.path.join(_PROJECT_ROOT, "train_weights_best.pkl")
_STOP_PATH = os.path.join(_PROJECT_ROOT, "train_stop.flag")
_CANCELED_FLAG_PATH = os.path.join(_PROJECT_ROOT, "train_canceled.flag")
_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "train_config.json")
_RECORD_FLAG_PATH = os.path.join(_PROJECT_ROOT, "record_episode.flag")
_RECORD_TRACE_PATH = os.path.join(_PROJECT_ROOT, "recorded_episode.jsonl")

# Server-side training log so new page/refresh can show history
_training_log_history = []
_training_log_last_iter = -1
MAX_TRAINING_LOG_HISTORY = 100


def _read_file_on_host(path: str, host: str, remote_root: str) -> str | None:
    """Read file contents; when host is set, read via ssh from remote_root."""
    if not host:
        try:
            with open(path, "r") as f:
                return f.read()
        except OSError:
            return None
    try:
        rel = os.path.relpath(path, _PROJECT_ROOT)
        remote_path = os.path.join(remote_root, rel).replace("\\", "/")
    except ValueError:
        return None
    try:
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", host, f"cat {remote_path!r}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout if result.returncode == 0 else None
    except Exception:
        return None


def _weights_path_on_host(manager: "TrainingManager") -> str:
    """Return path to weights file (local or remote)."""
    if manager._train_host:
        return os.path.join(manager._train_remote_path, "train_weights.pkl").replace("\\", "/")
    return _WEIGHTS_PATH


def _best_weights_path_on_host(manager: "TrainingManager") -> str:
    """Return path to best-weights file (local or remote)."""
    if manager._train_host:
        return os.path.join(manager._train_remote_path, "train_weights_best.pkl").replace("\\", "/")
    return _BEST_WEIGHTS_PATH


def _load_progress(manager: "TrainingManager") -> dict | None:
    """Load train_progress.json from local or remote host."""
    raw = _read_file_on_host(_PROGRESS_PATH, manager._train_host, manager._train_remote_path)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _write_progress(manager: "TrainingManager", data: dict) -> None:
    """Write train_progress.json to local or remote host."""
    if manager._train_host:
        try:
            import tempfile
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
                json.dump(data, tf)
                tmp_path = tf.name
            try:
                rel = os.path.relpath(_PROGRESS_PATH, _PROJECT_ROOT)
                remote_path = os.path.join(manager._train_remote_path, rel).replace("\\", "/")
                subprocess.run(
                    ["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", tmp_path, f"{manager._train_host}:{remote_path}"],
                    capture_output=True,
                    timeout=5,
                )
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        except Exception as e:
            print(f"[TRAIN] Could not write progress on remote: {e}", flush=True)
    else:
        try:
            with open(_PROGRESS_PATH, "w") as f:
                json.dump(data, f)
        except OSError as e:
            print(f"[TRAIN] Could not write progress: {e}", flush=True)


def _device_display(device: str, manager: "TrainingManager") -> str:
    """Format device string for UI; append host when training runs remotely."""
    if not device or device == "—":
        return device
    if manager._train_host:
        return f"{device} on {manager._train_host}"
    return device


def _remove_weights_on_exit():
    """Remove weights when run.py exits so next start is fresh."""
    if os.path.exists(_WEIGHTS_PATH):
        try:
            os.remove(_WEIGHTS_PATH)
            print("[CLEANUP] Removed train_weights.pkl for fresh start", flush=True)
        except Exception:
            pass


atexit.register(_remove_weights_on_exit)

TRAIN_MODE_EVOLUTIONARY = "evolutionary"
TRAIN_MODE_EVOLUTIONARY_SHARED = "evolutionary_shared"
TRAIN_MODE_RLLIB = "rllib"


class TrainingManager:
    """Manage training (evolutionary or RLlib) and test simulations."""

    def __init__(self, num_agents: int = 8):
        try:
            if os.path.exists(_CONFIG_PATH):
                with open(_CONFIG_PATH, "r") as f:
                    cfg = json.load(f)
                self.num_agents = max(1, min(64, int(cfg.get("num_agents", num_agents))))
            else:
                self.num_agents = num_agents
        except Exception:
            self.num_agents = num_agents
        self._train_proc: subprocess.Popen | None = None
        self._poll_thread: threading.Thread | None = None
        self._train_running = threading.Event()
        self._lock = threading.Lock()
        self._last_train_stats: Dict[str, int | float] = {
            "episodes_total": 0,
            "timesteps_total": 0,
        }
        self._cached_policies: Dict[str, "DronePolicy"] | None = None
        self._cached_rllib_algo = None
        self._test_algo_warmed = False
        self._test_paused = False
        self._test_abort_requested = False
        self._test_kill_requests: list[str] = []
        self._test_kill_lock = threading.Lock()
        self._test_pending_positions: dict | None = None
        self._test_positions_lock = threading.Lock()
        self._test_speed: float = 1.0  # 0.25 to 32, real-time simulation speed
        self._test_speed_lock = threading.Lock()
        self._warm_done_event = threading.Event()
        self._warm_done_event.set()
        self._frozen_snapshot_weights: Dict | None = None
        self._frozen_train_mode: str | None = None  # mode of current snapshot
        self._train_started_at: float | None = None  # time.time() when training started
        self._train_canceled: bool = False  # True if user clicked Cancel (vs Pause)
        self._train_host: str = ""  # When set, worker runs on this host via SSH
        self._train_remote_path: str = ""  # Project root on remote host

    def get_train_mode(self) -> str:
        """Current training mode: from config, progress, or inferred from weights. Default evolutionary."""
        try:
            if os.path.exists(_CONFIG_PATH):
                with open(_CONFIG_PATH, "r") as f:
                    cfg = json.load(f)
                if cfg.get("train_mode") in (TRAIN_MODE_EVOLUTIONARY, TRAIN_MODE_EVOLUTIONARY_SHARED, TRAIN_MODE_RLLIB):
                    return cfg["train_mode"]
        except Exception:
            pass
        try:
            if os.path.exists(_PROGRESS_PATH):
                with open(_PROGRESS_PATH, "r") as f:
                    p = json.load(f)
                if p.get("train_mode") in (TRAIN_MODE_EVOLUTIONARY, TRAIN_MODE_EVOLUTIONARY_SHARED, TRAIN_MODE_RLLIB):
                    return p["train_mode"]
        except Exception:
            pass
        if os.path.exists(_WEIGHTS_PATH):
            try:
                with open(_WEIGHTS_PATH, "rb") as f:
                    w = pickle.load(f)
                if isinstance(w, dict):
                    if w.get("_mode") == TRAIN_MODE_RLLIB:
                        return TRAIN_MODE_RLLIB
                    if w.get("_mode") == TRAIN_MODE_EVOLUTIONARY_SHARED:
                        return TRAIN_MODE_EVOLUTIONARY_SHARED
            except Exception:
                pass
        return TRAIN_MODE_EVOLUTIONARY

    def _load_config(self) -> dict:
        """Load full train config from disk (merged with defaults)."""
        defaults = {"train_mode": TRAIN_MODE_EVOLUTIONARY, "num_agents": 8, "max_steps": 300}
        try:
            if os.path.exists(_CONFIG_PATH):
                with open(_CONFIG_PATH, "r") as f:
                    loaded = json.load(f)
                defaults.update(loaded)
        except Exception:
            pass
        return defaults

    def _save_config(self, cfg: dict) -> None:
        """Save train config to disk."""
        with open(_CONFIG_PATH, "w") as f:
            json.dump(cfg, f)

    def get_train_config(self) -> dict:
        """Return full train config (train_mode, num_agents, max_steps)."""
        cfg = self._load_config()
        return {
            "train_mode": cfg.get("train_mode") or TRAIN_MODE_EVOLUTIONARY,
            "num_agents": int(cfg.get("num_agents", 8)),
            "max_steps": int(cfg.get("max_steps", 300)),
        }

    def set_train_mode(self, mode: str) -> None:
        """Set training mode for next training start (saved to config)."""
        if mode not in (TRAIN_MODE_EVOLUTIONARY, TRAIN_MODE_EVOLUTIONARY_SHARED, TRAIN_MODE_RLLIB):
            mode = TRAIN_MODE_EVOLUTIONARY
        cfg = self._load_config()
        cfg["train_mode"] = mode
        self._save_config(cfg)

    def set_train_config(self, num_agents: int | None = None, max_steps: int | None = None) -> None:
        """Set num_agents and/or max_steps for next training start."""
        cfg = self._load_config()
        if num_agents is not None:
            cfg["num_agents"] = max(1, min(64, int(num_agents)))
            self.num_agents = cfg["num_agents"]
        if max_steps is not None:
            cfg["max_steps"] = max(50, min(10000, int(max_steps)))
        self._save_config(cfg)

    def _build_rllib_algo(self, weights: Dict):
        """Build RLlib PPO algo for inference from weights."""
        from ray.rllib.algorithms.ppo import PPOConfig
        from ray.rllib.models import ModelCatalog
        from ray.rllib.policy.policy import PolicySpec
        from models.swarm_model import SwarmFlexModel

        ModelCatalog.register_custom_model("SwarmFlexModel", SwarmFlexModel)
        config = PPOConfig()
        config.environment(
            env=DroneSwarmEnv,
            env_config={"num_agents": self.num_agents, "max_steps": 2000, "max_neighbors": 50},
            disable_env_checking=True,
        )
        config.rollouts(num_rollout_workers=0)
        config.framework("torch")
        config.api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
        config.training(model={"custom_model": "SwarmFlexModel", "_disable_preprocessor_api": True})
        config.multi_agent(
            policies={"shared_policy": PolicySpec()},
            policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy",
        )
        algo = config.build()
        rllib_w = weights.get("weights", weights) if isinstance(weights, dict) else weights
        algo.set_weights(rllib_w)
        return algo

    def _build_policies_from_weights(self, weights: Dict, num_agents: int) -> Dict[str, DronePolicy]:
        """Build policies for simulation: pick ONE policy and use it for all drones."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        single_policy = DronePolicy().to(device)
        if isinstance(weights, dict) and weights.get("_mode") == TRAIN_MODE_EVOLUTIONARY_SHARED and "policy" in weights:
            single_policy.load_state_dict(weights["policy"])
        else:
            weight_ids = [k for k in weights.keys() if isinstance(k, str) and k.startswith("drone_")]
            if not weight_ids:
                weight_ids = [f"drone_{i}" for i in range(num_agents)]
            src_id = weight_ids[0]
            if src_id in weights:
                single_policy.load_state_dict(weights[src_id])
        return {f"drone_{i}": single_policy for i in range(num_agents)}

    def _borrow_test_inference(self, weights: Dict, num_agents: int, mode: str):
        """Get inference object (policies dict or standalone RLlib policy) for test run."""
        if mode == TRAIN_MODE_RLLIB:
            from models.rllib_inference import StandaloneRLlibPolicy
            print("[TEST] Using standalone RLlib inference (bypasses RLlib compute_single_action)")
            policy = StandaloneRLlibPolicy(weights, device="cuda" if torch.cuda.is_available() else "cpu")
            return ("rllib_standalone", {f"drone_{i}": policy for i in range(num_agents)})
        else:
            with self._lock:
                if self._cached_policies is not None:
                    policies = self._cached_policies
                    self._cached_policies = None
                    # All drones share one policy; reload from weights
                    if isinstance(weights, dict) and weights.get("_mode") == TRAIN_MODE_EVOLUTIONARY_SHARED and "policy" in weights:
                        next(iter(policies.values())).load_state_dict(weights["policy"])
                    else:
                        weight_ids = [k for k in weights.keys() if isinstance(k, str) and k.startswith("drone_")]
                        if weight_ids and weight_ids[0] in weights:
                            next(iter(policies.values())).load_state_dict(weights[weight_ids[0]])
                    return ("evolutionary", policies)
            return ("evolutionary", self._build_policies_from_weights(weights, num_agents))

    def _return_test_inference(self, mode: str, obj) -> None:
        with self._lock:
            if mode == TRAIN_MODE_RLLIB or mode == "rllib_standalone":
                pass  # Standalone policy not cached
            else:
                self._cached_policies = obj

    def warm_test_algo_if_needed(self) -> None:
        """Pre-load policies or RLlib algo in background for fast test start."""
        with self._lock:
            if self._test_algo_warmed or not self.has_trained_weights():
                return
            self._test_algo_warmed = True

        def _worker():
            try:
                weights = self.snapshot_weights()
                mode = self.get_train_mode()
                print(f"[TEST] Warming test {mode} in background...")
                if mode == TRAIN_MODE_RLLIB and weights:
                    algo = self._build_rllib_algo(weights)
                    with self._lock:
                        self._cached_rllib_algo = algo
                elif mode in (TRAIN_MODE_EVOLUTIONARY, TRAIN_MODE_EVOLUTIONARY_SHARED) and weights:
                    policies = self._build_policies_from_weights(weights, self.num_agents)
                    with self._lock:
                        self._cached_policies = policies
                print("[TEST] Test inference warmed and cached.")
            except Exception as e:
                print(f"[TEST] warm_test_algo_if_needed error: {e!r}")
            finally:
                self._warm_done_event.set()

        self._warm_done_event.clear()
        threading.Thread(target=_worker, daemon=True).start()

    def _ensure_test_algo_ready(self) -> bool:
        """Ensure inference (policies or RLlib algo) is built and cached. Returns True if ready."""
        with self._lock:
            if self._cached_policies is not None or self._cached_rllib_algo is not None:
                return True
        if not self.has_trained_weights():
            return False
        if self._warm_done_event.wait(timeout=120.0):
            with self._lock:
                if self._cached_policies is not None or self._cached_rllib_algo is not None:
                    return True
        print("[TEST] Building test inference (first-time setup)...")
        weights = self.snapshot_weights()
        if not weights:
            return False
        mode = self.get_train_mode()
        if mode == TRAIN_MODE_RLLIB:
            with self._lock:
                self._cached_rllib_algo = self._build_rllib_algo(weights)
        else:
            with self._lock:
                self._cached_policies = self._build_policies_from_weights(weights, self.num_agents)
        print("[TEST] Test inference built and cached.")
        return True

    def start_training(self, mode: str | None = None):
        """Start training in a separate process. mode: 'evolutionary', 'evolutionary_shared', or 'rllib'."""
        if self._train_running.is_set():
            print("[TRAIN] start_training: already running")
            return

        # Ensure any previous worker is dead and previous poll thread has exited
        # so only one run ever appends to _training_log_history (fixes duplicate "Starting" and interleaved iters).
        if self._train_proc is not None and self._train_proc.poll() is None:
            print("[TRAIN] Killing previous worker before fresh start", flush=True)
            self._train_proc.kill()
            try:
                self._train_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            self._train_proc = None
        self._train_running.clear()
        if self._poll_thread is not None and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=15)
        self._poll_thread = None
        global _training_log_history, _training_log_last_iter
        _training_log_history = []
        _training_log_last_iter = -1

        train_mode = (mode or self.get_train_mode())
        if train_mode not in (TRAIN_MODE_EVOLUTIONARY, TRAIN_MODE_EVOLUTIONARY_SHARED, TRAIN_MODE_RLLIB):
            train_mode = TRAIN_MODE_EVOLUTIONARY
        self.set_train_mode(train_mode)

        if os.path.exists(_STOP_PATH):
            os.remove(_STOP_PATH)
        if os.path.exists(_CANCELED_FLAG_PATH):
            os.remove(_CANCELED_FLAG_PATH)
        self._train_canceled = False

        train_host = os.environ.get("SWARMCON_TRAIN_HOST", "").strip()
        remote_path = os.environ.get("SWARMCON_TRAIN_REMOTE_PATH", _PROJECT_ROOT).strip() or _PROJECT_ROOT
        # Verify SSH works before using it; fall back to local if not
        if train_host:
            try:
                r = subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", train_host, "true"],
                    capture_output=True,
                    timeout=5,
                )
                if r.returncode != 0:
                    print(f"[TRAIN] SSH to {train_host} failed (rc={r.returncode}), running worker locally", flush=True)
                    train_host = ""
            except Exception as e:
                print(f"[TRAIN] SSH to {train_host} failed: {e}, running worker locally", flush=True)
                train_host = ""
        self._train_host = train_host
        self._train_remote_path = remote_path

        if train_host:
            remote_canceled = os.path.join(remote_path, "train_canceled.flag").replace("\\", "/")
            subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", train_host, f"rm -f {remote_canceled!r}"],
                capture_output=True,
                timeout=5,
            )

        initial_progress = {
            "status": "training",
            "train_mode": train_mode,
            "episodes_total": 0,
            "timesteps_total": 0,
            "episode_reward_mean": 0.0,
            "iteration": 0,
            "device": "—",
            "log_line": f"[WORKER] Starting {train_mode} training…",
        }
        if train_host:
            try:
                import tempfile
                with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
                    json.dump(initial_progress, tf)
                    tmp_path = tf.name
                try:
                    remote_progress = os.path.join(remote_path, "train_progress.json").replace("\\", "/")
                    subprocess.run(
                        ["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", tmp_path, f"{train_host}:{remote_progress}"],
                        capture_output=True,
                        timeout=10,
                    )
                finally:
                    os.unlink(tmp_path)
            except Exception as e:
                print(f"[TRAIN] Failed to write initial progress on {train_host}: {e}")
        else:
            with open(_PROGRESS_PATH, "w") as f:
                json.dump(initial_progress, f)

        cfg = self._load_config()
        max_steps = max(50, min(10000, int(cfg.get("max_steps", 300))))

        worker_script = os.path.join(_PROJECT_ROOT, "train_worker.py")
        env = os.environ.copy()
        env["SWARMCON_DATA_DIR"] = _PROJECT_ROOT
        env["SWARMCON_NUM_AGENTS"] = str(self.num_agents)
        env["SWARMCON_MAX_STEPS"] = str(max_steps)
        env["SWARMCON_TRAIN_MODE"] = train_mode

        self._train_started_at = time.time()
        if train_host:
            # Run worker on remote host via SSH so it uses the server's GPU, not any inherited local env
            env["SWARMCON_DATA_DIR"] = remote_path
            env_str = " ".join(f'{k}="{v}"' for k, v in env.items() if k.startswith("SWARMCON_"))
            cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", train_host, f"cd {remote_path} && {env_str} {sys.executable} train_worker.py"]
            print(f"[TRAIN] Spawning training on {train_host} via SSH (mode={train_mode})...", flush=True)
            self._train_proc = subprocess.Popen(
                cmd,
                cwd=_PROJECT_ROOT,
                stdout=None,
                stderr=None,
            )
        else:
            print(f"[TRAIN] Spawning training subprocess (mode={train_mode})...", flush=True)
            self._train_proc = subprocess.Popen(
                [sys.executable, worker_script],
                cwd=_PROJECT_ROOT,
                env=env,
                stdout=None,
                stderr=None,
            )

        self._train_running.set()

        _training_log_history = [
            {"elapsed_seconds": 0, "log_line": f"[WORKER] Starting {train_mode} training…"}
        ]
        _training_log_last_iter = 0

        if app.socketio is not None:
            app.socketio.emit(
                "train_status",
                {
                    "status": "training",
                    "train_mode": train_mode,
                    "episode_reward_mean": 0.0,
                    "timesteps_total": 0,
                    "episodes_total": 0,
                    "iteration": 0,
                    "training_elapsed_seconds": 0,
                    "device": "—",
                    "log_line": f"[WORKER] Starting {train_mode} training…",
                    "log_history": list(_training_log_history),
                },
            )

        # Start poll thread to read progress and emit to UI
        self._poll_thread = threading.Thread(target=self._poll_progress, daemon=True)
        self._poll_thread.start()

    def stop_training(self, canceled: bool = False):
        self._train_canceled = canceled
        print("[TRAIN] stop_training: writing stop flag" + (" (canceled)" if canceled else " (paused)"))
        self._train_running.clear()
        # Persist canceled state before stop flag so worker writes "canceled" to progress on exit
        if canceled:
            if self._train_host:
                try:
                    remote_flag = os.path.join(self._train_remote_path, "train_canceled.flag").replace("\\", "/")
                    subprocess.run(
                        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", self._train_host, f"touch {remote_flag!r}"],
                        capture_output=True,
                        timeout=5,
                    )
                    # Remove weights on remote immediately (current + best)
                    remote_weights = _weights_path_on_host(self)
                    remote_best = _best_weights_path_on_host(self)
                    subprocess.run(
                        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", self._train_host, f"rm -f {remote_weights!r} {remote_best!r}"],
                        capture_output=True,
                        timeout=5,
                    )
                except Exception:
                    pass
            else:
                try:
                    with open(_CANCELED_FLAG_PATH, "w") as _:
                        pass
                except OSError:
                    pass
                # Remove weights immediately when canceling (current + best)
                for path, name in [(_WEIGHTS_PATH, "train_weights.pkl"), (_BEST_WEIGHTS_PATH, "train_weights_best.pkl")]:
                    if os.path.exists(path):
                        try:
                            os.remove(path)
                            print(f"[TRAIN] Removed {name} (canceled)", flush=True)
                        except OSError as e:
                            print(f"[TRAIN] Could not remove {name}: {e}", flush=True)
        if self._train_host:
            try:
                remote_stop = os.path.join(self._train_remote_path, "train_stop.flag").replace("\\", "/")
                subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", self._train_host, f"echo 1 > {remote_stop!r}"],
                    capture_output=True,
                    timeout=5,
                )
            except Exception as e:
                print(f"[TRAIN] Failed to write stop flag on {self._train_host}: {e}")
        else:
            with open(_STOP_PATH, "w") as f:
                f.write("1")
        if self._train_proc and self._train_proc.poll() is None:
            try:
                self._train_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._train_proc.kill()
                self._train_proc.wait(timeout=5)
                print("[TRAIN] Worker did not exit in time, killed", flush=True)
        self._train_proc = None
        if canceled:
            # Weights already removed above when canceled; ensure cache is cleared
            self._frozen_snapshot_weights = None
            self.invalidate_test_algo_cache()

        # Emit status so UI updates immediately (poll thread may have already exited)
        if app.socketio is not None:
            try:
                p = _load_progress(self) or {}
                # When canceled, reset stats and show Idle (weights removed → fresh start)
                if canceled:
                    idle_progress = {
                        "status": "idle",
                        "train_mode": p.get("train_mode", self.get_train_mode()),
                        "episode_reward_mean": 0.0,
                        "timesteps_total": 0,
                        "episodes_total": 0,
                        "iteration": 0,
                        "log_line": "Idle",
                    }
                    _write_progress(self, idle_progress)
                    emit_payload = {
                        "status": "idle",
                        "train_mode": idle_progress["train_mode"],
                        "episode_reward_mean": 0.0,
                        "timesteps_total": 0,
                        "episodes_total": 0,
                        "iteration": 0,
                        "training_elapsed_seconds": 0,
                        "device": _device_display(p.get("device", "—"), self),
                        "log_line": "Idle",
                    }
                else:
                    emit_payload = {
                        "status": "paused",
                        "train_mode": p.get("train_mode", self.get_train_mode()),
                        "episode_reward_mean": float(p.get("episode_reward_mean", 0)),
                        "timesteps_total": self._last_train_stats.get("timesteps_total", 0),
                        "episodes_total": self._last_train_stats.get("episodes_total", 0),
                        "iteration": int(p.get("iteration", self._last_train_stats.get("iteration", 0))),
                        "training_elapsed_seconds": int(time.time() - self._train_started_at) if self._train_started_at else 0,
                        "device": _device_display(p.get("device", "—"), self),
                        "log_line": "[WORKER] Training paused",
                    }
                app.socketio.emit("train_status", emit_payload)
            except Exception as e:
                print(f"[TRAIN] stop_training emit error: {e}")


    def _poll_progress(self):
        while self._train_running.is_set() and self._train_proc and self._train_proc.poll() is None:
            try:
                progress = _load_progress(self)
                if progress:
                    self._last_train_stats = {
                        "episodes_total": int(progress.get("episodes_total", 0)),
                        "timesteps_total": int(progress.get("timesteps_total", 0)),
                        "iteration": int(progress.get("iteration", 0)),
                    }
                    elapsed = (
                        int(time.time() - self._train_started_at)
                        if self._train_started_at is not None
                        else 0
                    )
                    if app.socketio is not None:
                        global _training_log_history, _training_log_last_iter
                        it = self._last_train_stats.get("iteration", 0)
                        log_line = progress.get("log_line")
                        if log_line and it != _training_log_last_iter:
                            _training_log_history.append({"elapsed_seconds": elapsed, "log_line": log_line})
                            _training_log_last_iter = it
                            if len(_training_log_history) > MAX_TRAINING_LOG_HISTORY:
                                _training_log_history.pop(0)
                        emit_data = {
                            "status": progress.get("status", "training"),
                            "train_mode": progress.get("train_mode", self.get_train_mode()),
                            "episode_reward_mean": float(progress.get("episode_reward_mean", 0)),
                            "timesteps_total": self._last_train_stats["timesteps_total"],
                            "episodes_total": self._last_train_stats["episodes_total"],
                            "iteration": self._last_train_stats["iteration"],
                            "training_elapsed_seconds": elapsed,
                            "device": _device_display(progress.get("device", "—"), self),
                            "log_history": list(_training_log_history),
                        }
                        if log_line:
                            emit_data["log_line"] = log_line
                        app.socketio.emit("train_status", emit_data)
            except Exception as e:
                print(f"[TRAIN] poll error: {e}")
            time.sleep(0.5)

        # Process exited (paused or auto-paused); allow Start to resume
        self._train_running.clear()
        self._train_proc = None

        if app.socketio is not None:
            if self._train_canceled:
                idle_progress = {
                    "status": "idle",
                    "train_mode": self.get_train_mode(),
                    "episode_reward_mean": 0.0,
                    "timesteps_total": 0,
                    "episodes_total": 0,
                    "iteration": 0,
                    "log_line": "Idle",
                }
                _write_progress(self, idle_progress)
                emit_payload = {
                    "status": "idle",
                    "train_mode": idle_progress["train_mode"],
                    "episode_reward_mean": 0.0,
                    "timesteps_total": 0,
                    "episodes_total": 0,
                    "iteration": 0,
                    "training_elapsed_seconds": 0,
                    "device": "—",
                    "log_line": "Idle",
                    "log_history": list(_training_log_history),
                }
            else:
                mean_r = 0.0
                device = "—"
                train_mode = self.get_train_mode()
                iteration = self._last_train_stats.get("iteration", 0)
                elapsed = (
                    int(time.time() - self._train_started_at)
                    if self._train_started_at is not None
                    else 0
                )
                log_line = "[WORKER] Training paused"
                mean_r = 0.0
                device = "—"
                try:
                    p = _load_progress(self)
                    if p:
                        mean_r = float(p.get("episode_reward_mean", 0))
                        device = _device_display(p.get("device", "—"), self)
                        train_mode = p.get("train_mode", train_mode)
                        iteration = int(p.get("iteration", iteration))
                        if p.get("log_line"):
                            log_line = p["log_line"]  # e.g. auto-pause message with "Click Start to resume"
                except Exception:
                    pass
                emit_payload = {
                    "status": "paused",
                    "train_mode": train_mode,
                    "episode_reward_mean": mean_r,
                    "timesteps_total": self._last_train_stats.get("timesteps_total", 0),
                    "episodes_total": self._last_train_stats.get("episodes_total", 0),
                    "iteration": iteration,
                    "training_elapsed_seconds": elapsed,
                    "device": device,
                    "log_line": log_line,
                    "log_history": list(_training_log_history),
                }
            app.socketio.emit("train_status", emit_payload)

    def snapshot_weights(self) -> Dict:
        """Return weights from the training worker (last saved checkpoint)."""
        if self._train_host:
            try:
                import tempfile
                remote_path = _weights_path_on_host(self)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as tf:
                    tmp_path = tf.name
                try:
                    result = subprocess.run(
                        ["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", f"{self._train_host}:{remote_path}", tmp_path],
                        capture_output=True,
                        timeout=15,
                    )
                    if result.returncode != 0:
                        return {}
                    with open(tmp_path, "rb") as f:
                        return pickle.load(f)
                finally:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
            except Exception as e:
                print(f"[TEST] Failed to fetch weights from {self._train_host}: {e}", flush=True)
                return {}
        if not os.path.exists(_WEIGHTS_PATH):
            return {}
        try:
            with open(_WEIGHTS_PATH, "rb") as f:
                return pickle.load(f)
        except (pickle.UnpicklingError, EOFError, OSError) as e:
            print(f"[TEST] Corrupted weights file ({e}), removing", flush=True)
            try:
                os.remove(_WEIGHTS_PATH)
            except OSError:
                pass
            return {}

    def get_last_train_stats(self) -> Dict[str, int | float]:
        """Return latest known training stats from progress file."""
        try:
            p = _load_progress(self)
            if p:
                episodes_total = int(p.get("episodes_total", 0))
                timesteps_total = int(p.get("timesteps_total", 0))
                best_episodes_total = int(p.get("best_episodes_total", episodes_total))
                best_timesteps_total = int(p.get("best_timesteps_total", timesteps_total))
                return {
                    "episodes_total": episodes_total,
                    "timesteps_total": timesteps_total,
                    "best_iteration": int(p.get("best_iteration", 0)),
                    "best_episode_reward_mean": float(p.get("best_episode_reward_mean", 0)),
                    "best_episodes_total": best_episodes_total,
                    "best_timesteps_total": best_timesteps_total,
                }
        except Exception:
            pass
        return dict(self._last_train_stats)

    def has_trained_weights(self) -> bool:
        """True if we have weights from at least one training iteration."""
        if self._train_canceled:
            return False
        if self._train_host:
            try:
                remote_path = _weights_path_on_host(self)
                result = subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", self._train_host, f"test -f {remote_path!r}"],
                    capture_output=True,
                    timeout=5,
                )
                return result.returncode == 0
            except Exception:
                return False
        return os.path.exists(_WEIGHTS_PATH)

    def has_best_weights(self) -> bool:
        """True if best-weights checkpoint exists (from auto-pause / peak performance)."""
        if self._train_host:
            try:
                remote_path = _best_weights_path_on_host(self)
                result = subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", self._train_host, f"test -f {remote_path!r}"],
                    capture_output=True,
                    timeout=5,
                )
                return result.returncode == 0
            except Exception:
                return False
        return os.path.exists(_BEST_WEIGHTS_PATH)

    def snapshot_best_weights(self) -> Dict:
        """Return weights from best checkpoint (train_weights_best.pkl), or empty dict if missing."""
        if self._train_host:
            try:
                import tempfile
                remote_path = _best_weights_path_on_host(self)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as tf:
                    tmp_path = tf.name
                try:
                    result = subprocess.run(
                        ["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", f"{self._train_host}:{remote_path}", tmp_path],
                        capture_output=True,
                        timeout=15,
                    )
                    if result.returncode != 0:
                        return {}
                    with open(tmp_path, "rb") as f:
                        return pickle.load(f)
                finally:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
            except Exception as e:
                print(f"[TEST] Failed to fetch best weights from {self._train_host}: {e}", flush=True)
                return {}
        if not os.path.exists(_BEST_WEIGHTS_PATH):
            return {}
        try:
            with open(_BEST_WEIGHTS_PATH, "rb") as f:
                return pickle.load(f)
        except (pickle.UnpicklingError, EOFError, OSError) as e:
            print(f"[TEST] Corrupted best weights file ({e})", flush=True)
            return {}

    def invalidate_test_algo_cache(self) -> None:
        """Clear cached inference so next snapshot/run uses fresh weights."""
        with self._lock:
            self._cached_policies = None
            self._cached_rllib_algo = None
            self._test_algo_warmed = False
            self._frozen_snapshot_weights = None
            self._frozen_train_mode = None


manager = TrainingManager()
# Create the Flask app and initialise SocketIO on the app module.
flask_app = app.create_app()


@flask_app.route("/")
def index():
    # Served as static file from the Flask app's configured static folder.
    return flask_app.send_static_file("index.html")


@flask_app.route("/env/reward-structure")
def reward_structure_route():
    """Return the current reward structure (constants and formulas)."""
    env = DroneSwarmEnv({"num_agents": 1})  # minimal config for k_connectivity
    k = max(1, int(env.k_connectivity))
    return jsonify({
        "components": [
            {
                "name": "connectivity",
                "description": "Per-timestep + one-time bonus/penalty for k-connectivity transitions. When k-connectivity achieved among all live drones (single component, each has ≥k neighbors): +200 to all living, episode ends.",
                "formula": f"Per-step: varies by num_conn vs k. One-time: gain k: +50; lose k: -50. Achieved (all live, single component, each ≥{k} neighbors): +200 each, episode ends.",
                "range": "[-50, 200]",
            },
            {
                "name": "collision_penalty",
                "description": "Gradient penalty when too close to another drone",
                "formula": "linear from 0 at 20m to -5.0 at 2m",
                "constants": {"collision_dist_m": COLLISION_DIST, "collision_kill_radius_m": COLLISION_KILL_RADIUS},
            },
            {
                "name": "border_penalty",
                "description": "Penalty for staying near field edges",
                "formula": "-18.0 * (BORDER_MARGIN - min_dist_to_border) / BORDER_MARGIN when within 50m of edge",
                "constants": {"border_margin_m": BORDER_MARGIN},
            },
        ],
        "constants": {
            "field_size_m": FIELD_SIZE,
            "comm_range_m": env.comm_range,
            "k_connectivity": k,
        },
        "total": "connectivity + collision_penalty + border_penalty",
    })


@flask_app.route("/train/status", methods=["GET"])
def train_status_route():
    """GET current training stats (episodes_total, timesteps_total) from progress file."""
    stats = manager.get_last_train_stats()
    return jsonify({
        "episodes_total": int(stats.get("episodes_total", 0) or 0),
        "timesteps_total": int(stats.get("timesteps_total", 0) or 0),
    })


@flask_app.route("/train/config", methods=["GET", "POST"])
def train_config_route():
    """GET: current config. POST: set train_mode, num_agents, max_steps before starting training."""
    if request.method == "GET":
        cfg = manager.get_train_config()
        train_host = os.environ.get("SWARMCON_TRAIN_HOST", "").strip()
        return jsonify({
            "train_mode": cfg["train_mode"],
            "num_agents": cfg["num_agents"],
            "max_steps": cfg["max_steps"],
            "train_host": train_host or None,
            "available_modes": [TRAIN_MODE_EVOLUTIONARY, TRAIN_MODE_EVOLUTIONARY_SHARED, TRAIN_MODE_RLLIB],
        })
    data = request.json or {}
    mode = (data.get("train_mode") or "").strip().lower()
    if mode in (TRAIN_MODE_EVOLUTIONARY, TRAIN_MODE_EVOLUTIONARY_SHARED, TRAIN_MODE_RLLIB):
        manager.set_train_mode(mode)
    num_agents = data.get("num_agents")
    max_steps = data.get("max_steps")
    if num_agents is not None or max_steps is not None:
        manager.set_train_config(num_agents=num_agents, max_steps=max_steps)
    cfg = manager.get_train_config()
    return jsonify({"status": "ok", "train_mode": cfg["train_mode"], "num_agents": cfg["num_agents"], "max_steps": cfg["max_steps"]})


@flask_app.route("/train/start", methods=["POST"])
def start_train_route():
    data = request.json or {}
    mode = (data.get("train_mode") or "").strip().lower() or None
    num_agents = data.get("num_agents")
    max_steps = data.get("max_steps")
    if num_agents is not None or max_steps is not None:
        manager.set_train_config(num_agents=num_agents, max_steps=max_steps)
    manager.start_training(mode=mode if mode in (TRAIN_MODE_EVOLUTIONARY, TRAIN_MODE_EVOLUTIONARY_SHARED, TRAIN_MODE_RLLIB) else None)
    return jsonify({"status": "training_started"})


@flask_app.route("/train/stop", methods=["POST"])
def stop_train_route():
    data = request.get_json(silent=True) or {}
    canceled = bool(data.get("canceled", False))
    manager.stop_training(canceled=canceled)
    return jsonify({"status": "training_stopped"})


@flask_app.route("/train/export")
def export_model_route():
    """Download trained model weights as a pickle file."""
    if not manager.has_trained_weights():
        return jsonify({"status": "error", "message": "No trained model to export"}), 404
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"swarmcon_weights_{ts}.pkl"
    return send_file(
        _WEIGHTS_PATH,
        as_attachment=True,
        download_name=filename,
        mimetype="application/octet-stream",
        max_age=0,
    )


@flask_app.route("/train/import", methods=["POST"])
def import_model_route():
    """Import model weights from a pickle file. Enables continue training and simulation."""
    if "file" not in request.files and "weights" not in request.files:
        return jsonify({"status": "error", "message": "No file uploaded"}), 400
    file = request.files.get("file") or request.files.get("weights")
    if not file or file.filename == "":
        return jsonify({"status": "error", "message": "No file selected"}), 400
    try:
        data = file.read()
        weights = pickle.loads(data)
        if not isinstance(weights, dict):
            return jsonify({"status": "error", "message": "Invalid weights format (expected dict)"}), 400
        with open(_WEIGHTS_PATH, "wb") as f:
            pickle.dump(weights, f)
        manager.invalidate_test_algo_cache()

        # After import, push an updated train_status so the UI shows real stats
        # (episodes/timesteps/iteration) instead of the zero placeholder.
        if app.socketio is not None:
            try:
                p = _load_progress(manager) or {}
            except Exception:
                p = {}
            # Use existing progress if available; otherwise synthesize an idle snapshot.
            status = p.get("status", "paused")
            if status == "training":
                status = "paused"
            emit_payload = {
                "status": status,
                "train_mode": p.get("train_mode", manager.get_train_mode()),
                "episode_reward_mean": float(p.get("episode_reward_mean", 0.0)),
                "timesteps_total": int(p.get("timesteps_total", 0) or 0),
                "episodes_total": int(p.get("episodes_total", 0) or 0),
                "iteration": int(p.get("iteration", 0) or 0),
                "training_elapsed_seconds": 0,
                "device": _device_display(p.get("device", "—"), manager),
                "log_line": "[WORKER] Model imported. Ready to continue training.",
                "log_history": list(_training_log_history),
            }
            app.socketio.emit("train_status", emit_payload)

        # Start training so the worker loads the imported weights and continues
        if not (manager._train_running.is_set() and manager._train_proc is not None and manager._train_proc.poll() is None):
            manager.start_training()
            return jsonify({
                "status": "ok",
                "message": "Model imported. Training has been started and will continue from the loaded weights.",
            })
        return jsonify({
            "status": "ok",
            "message": "Model imported. Training already running.",
        })
    except pickle.UnpicklingError as e:
        return jsonify({"status": "error", "message": f"Invalid pickle file: {e!s}"}), 400
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@flask_app.route("/test/snapshot", methods=["POST"])
def test_snapshot_route():
    """
    Take a snapshot of current policy weights (for simulation).
    Ensures the policy is loaded and ready before returning. Does NOT create an environment.
    Use /test/create to create a simulation setup.
    """
    if not manager.has_trained_weights():
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "No trained policy available yet. Start training before taking a snapshot.",
                }
            ),
            400,
        )
    manager.warm_test_algo_if_needed()
    if not manager._ensure_test_algo_ready():
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Failed to load policy for simulation. Please try again.",
                }
            ),
            500,
        )
    manager._frozen_snapshot_weights = manager.snapshot_weights()
    origin_stats = manager.get_last_train_stats()
    return jsonify({
        "status": "ok",
        "ready": True,
        "episodes_total": int(origin_stats.get("episodes_total", 0) or 0),
        "timesteps_total": int(origin_stats.get("timesteps_total", 0) or 0),
    })


@flask_app.route("/test/create", methods=["POST"])
def test_create_route():
    """
    Create a simulation setup from user parameters.
    Returns initial env state for display and optional position editing before run.
    """
    data = request.json or {}
    num_agents = int(data.get("num_agents", manager.num_agents))
    if not manager.has_trained_weights():
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "No trained policy available yet. Start training and take a snapshot first.",
                }
            ),
            400,
        )

    base_lifetime_sec = float(data.get("base_lifetime_sec", 600.0))
    origin_stats = manager.get_last_train_stats()
    manager.warm_test_algo_if_needed()
    if not manager._ensure_test_algo_ready():
        return (
            jsonify({"status": "error", "message": "Failed to load policy."}),
            500,
        )
    env = DroneSwarmEnv({
        "num_agents": num_agents,
        "max_steps": 2000,
        "base_lifetime_sec": base_lifetime_sec,
        "max_neighbors": 50,
    })
    obs, _ = env.reset()
    state = env.get_state_for_viz()
    state["origin_episodes_total"] = int(origin_stats.get("episodes_total", 0) or 0)
    state["origin_timesteps_total"] = int(origin_stats.get("timesteps_total", 0) or 0)

    return jsonify({"status": "ok", "state": state})


@flask_app.route("/test/run", methods=["POST"])
def run_test_route():
    """
    Run a test simulation using a snapshot of current policy weights.
    Streaming is done via SocketIO events.
    Accepts optional initial_positions from client (e.g. after user edits).
    """
    data = request.json or {}
    num_steps = int(data.get("steps", 1000))
    num_agents = int(data.get("num_agents", manager.num_agents))
    base_lifetime_sec = float(data.get("base_lifetime_sec", 600.0))
    initial_positions = data.get("positions")  # optional: { "drone_0": [x,y], ... }
    use_best_weights = bool(data.get("use_best_weights", False))
    with manager._test_speed_lock:
        manager._test_speed = max(0.25, min(32.0, float(data.get("speed", 1.0))))
    print(f"[TEST] /test/run called with num_steps={num_steps}, num_agents={num_agents}, base_lifetime_sec={base_lifetime_sec}, has_positions={bool(initial_positions)}, use_best_weights={use_best_weights}")

    if use_best_weights:
        if not manager.has_best_weights():
            print("[TEST] /test/run aborted: use_best_weights requested but no best checkpoint (run training until a best is saved)")
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "No best-weights checkpoint. Run training until performance improves at least once (best is saved automatically).",
                    }
                ),
                400,
            )
    else:
        if not manager.has_trained_weights():
            print("[TEST] /test/run aborted: no trained weights yet (run training first)")
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "No trained policy available yet. Start training before running a test snapshot.",
                    }
                ),
                400,
            )

    # Always use fresh weights from disk so snapshot matches selection
    manager.invalidate_test_algo_cache()
    weights = manager.snapshot_best_weights() if use_best_weights else manager.snapshot_weights()
    if not weights:
        return (
            jsonify({"status": "error", "message": "No trained weights available. Run training first."}),
            400,
        )
    mode = manager.get_train_mode()
    origin_stats = manager.get_last_train_stats()
    print(
        f"[TEST] run: mode={mode} num_agents={num_agents} origin_ep={origin_stats.get('episodes_total',0)} "
        f"origin_ts={origin_stats.get('timesteps_total',0)} weights_keys={list(weights.keys()) if isinstance(weights, dict) else 'raw'}"
    )
    try:
        inf_mode, inf_obj = manager._borrow_test_inference(weights, num_agents, mode)
    except Exception as e:
        print(f"[TEST] Failed to build inference: {e!r}", flush=True)
        traceback.print_exc()
        return (
            jsonify({"status": "error", "message": f"Failed to load policy: {e!s}"}),
            500,
        )

    manager._test_paused = False
    manager._test_abort_requested = False
    with manager._test_kill_lock:
        manager._test_kill_requests.clear()

    if app.socketio is not None:
        app.socketio.start_background_task(
            _run_test_simulation,
            inf_mode,
            inf_obj,
            num_steps,
            num_agents,
            origin_stats,
            initial_positions,
            base_lifetime_sec,
        )
    else:
        thread = threading.Thread(
            target=_run_test_simulation,
            args=(inf_mode, inf_obj, num_steps, num_agents, origin_stats, initial_positions, base_lifetime_sec),
            daemon=True,
        )
        thread.start()

    # Inform clients about which training iteration this snapshot came from
    if app.socketio is not None:
        if use_best_weights:
            episodes_key = "best_episodes_total"
            timesteps_key = "best_timesteps_total"
        else:
            episodes_key = "episodes_total"
            timesteps_key = "timesteps_total"
        test_start_payload = {
            "episodes_total": int(origin_stats.get(episodes_key, 0) or 0),
            "timesteps_total": int(origin_stats.get(timesteps_key, 0) or 0),
        }
        if use_best_weights:
            test_start_payload["use_best_weights"] = True
            test_start_payload["best_iteration"] = origin_stats.get("best_iteration", 0)
            test_start_payload["best_episode_reward_mean"] = origin_stats.get("best_episode_reward_mean", 0)
        app.socketio.emit("test_start", test_start_payload)

    return jsonify({"status": "test_started"})


@flask_app.route("/test/observe-training-episode", methods=["POST"])
def observe_training_episode_route():
    """
    Request to record and replay the next training episode.
    Creates record_episode.flag so RecordingDroneSwarmEnv will capture one episode.
    Streaming is done via SocketIO events (test_start, test_state, test_done).
    """
    actually_running = (
        manager._train_running.is_set()
        and manager._train_proc is not None
        and manager._train_proc.poll() is None
    )
    if not actually_running:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Training must be running to observe a training episode.",
                }
            ),
            400,
        )
    try:
        if manager._train_host:
            remote_flag = os.path.join(manager._train_remote_path, "record_episode.flag").replace("\\", "/")
            result = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", manager._train_host, f"touch {remote_flag!r}"],
                capture_output=True,
                timeout=5,
            )
            if result.returncode != 0:
                return jsonify({"status": "error", "message": f"Failed to create record flag on {manager._train_host}"}), 500
        else:
            with open(_RECORD_FLAG_PATH, "w") as _:
                pass
    except OSError as e:
        return (
            jsonify({"status": "error", "message": f"Failed to create record flag: {e}"}),
            500,
        )
    manager._test_abort_requested = False
    if app.socketio is not None:
        app.socketio.start_background_task(_replay_recorded_episode)
    else:
        thread = threading.Thread(target=_replay_recorded_episode, daemon=True)
        thread.start()
    stats = manager.get_last_train_stats()
    episodes_total = int(stats.get("episodes_total", 0) or 0)
    return jsonify({"status": "recording_requested", "episodes_total": episodes_total})


def _remote_file_exists(host: str, remote_path: str) -> bool:
    """Check if file exists on remote host."""
    try:
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", host, f"test -f {remote_path!r}"],
            capture_output=True,
            timeout=5,
        )
        return result.returncode == 0
    except Exception:
        return False


def _replay_recorded_episode():
    """Poll for recorded_episode.jsonl and replay states via SocketIO."""
    max_wait = 90.0
    poll_interval = 0.5
    elapsed = 0.0
    host = manager._train_host
    remote_root = manager._train_remote_path
    trace_path = os.path.join(remote_root, "recorded_episode.jsonl").replace("\\", "/") if host else _RECORD_TRACE_PATH
    flag_path = os.path.join(remote_root, "record_episode.flag").replace("\\", "/") if host else _RECORD_FLAG_PATH

    def trace_exists():
        return _remote_file_exists(host, trace_path) if host else os.path.exists(_RECORD_TRACE_PATH)

    def flag_exists():
        return _remote_file_exists(host, flag_path) if host else os.path.exists(_RECORD_FLAG_PATH)

    # Wait for trace file to appear (recording started)
    while elapsed < max_wait:
        if manager._test_abort_requested:
            if app.socketio is not None:
                app.socketio.emit("test_done", {"done": True, "aborted": True})
            return
        if trace_exists():
            break
        time.sleep(poll_interval)
        elapsed += poll_interval
    if not trace_exists():
        print("[TEST] observe-training-episode: trace file never appeared")
        if app.socketio is not None:
            app.socketio.emit("test_done", {"done": True, "aborted": True})
        return
    # Wait for flag to be removed (episode finished, trace complete)
    elapsed = 0.0
    while elapsed < max_wait:
        if manager._test_abort_requested:
            if app.socketio is not None:
                app.socketio.emit("test_done", {"done": True, "aborted": True})
            return
        if not flag_exists():
            break
        time.sleep(poll_interval)
        elapsed += poll_interval
    if flag_exists():
        print("[TEST] observe-training-episode: episode did not finish in time")
        if app.socketio is not None:
            app.socketio.emit("test_done", {"done": True, "aborted": True})
        return
    try:
        with manager._test_speed_lock:
            speed = manager._test_speed
        # Real-time: 1 sim step = TIMESTEP_SEC (1s); wait TIMESTEP_SEC/speed per frame
        frame_delay = TIMESTEP_SEC / max(0.25, speed)
        origin_stats = manager.get_last_train_stats()
        if app.socketio is not None:
            app.socketio.emit(
                "test_start",
                {
                    "episodes_total": int(origin_stats.get("episodes_total", 0) or 0),
                    "timesteps_total": int(origin_stats.get("timesteps_total", 0) or 0),
                },
            )
        if host:
            result = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, f"cat {trace_path!r}"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            lines = result.stdout.splitlines() if result.returncode == 0 else []
        else:
            with open(_RECORD_TRACE_PATH, "r") as f:
                lines = f.readlines()
        for line in lines:
            if manager._test_abort_requested:
                if app.socketio is not None:
                    app.socketio.emit("test_done", {"done": True, "aborted": True})
                return
            line = line.strip()
            if not line:
                continue
            try:
                state = json.loads(line)
            except json.JSONDecodeError:
                continue
            if state.get("done"):
                break
            if app.socketio is not None:
                app.socketio.emit("test_state", state)
            # Sleep in small chunks so abort is detected promptly
            slept = 0.0
            while slept < frame_delay and not manager._test_abort_requested:
                chunk = min(0.05, frame_delay - slept)
                time.sleep(chunk)
                slept += chunk
        if app.socketio is not None:
            app.socketio.emit("test_done", {"done": True, "aborted": False})
    except Exception as e:
        print(f"[TEST] observe-training-episode replay error: {e!r}")
        traceback.print_exc()
        if app.socketio is not None:
            app.socketio.emit("test_done", {"done": True, "aborted": True})
    finally:
        try:
            if host:
                subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", host, f"rm -f {trace_path!r}"],
                    capture_output=True,
                    timeout=5,
                )
            elif os.path.exists(_RECORD_TRACE_PATH):
                os.remove(_RECORD_TRACE_PATH)
        except OSError:
            pass


def _run_test_simulation(
    inf_mode: str,
    inf_obj,
    num_steps: int,
    num_agents: int,
    origin_stats: Dict[str, int | float],
    initial_positions: Dict[str, list] | None = None,
    base_lifetime_sec: float = 600.0,
):
    """Run test env with evolutionary policies or RLlib shared policy."""
    print(
        f"[TEST] _run_test_simulation: mode={inf_mode}, num_steps={num_steps}, num_agents={num_agents}"
    )
    try:
        env = DroneSwarmEnv({
            "num_agents": num_agents,
            "max_steps": 2000,
            "base_lifetime_sec": base_lifetime_sec,
            "max_neighbors": 50,
        })
        options = {"positions": initial_positions} if initial_positions else None
        obs, _ = env.reset(options=options)
        print("[TEST] _run_test_simulation: env reset complete")

        n_agents = num_agents
        first_death_seen = False
        avg_conn_sum = 0.0
        avg_conn_count = 0
        reward_sum = 0.0
        reward_steps = 0
        components_sum = 0
        components_count = 0

        aborted = False
        for step in range(num_steps):
            if manager._test_abort_requested:
                print("[TEST] _run_test_simulation: abort requested, stopping")
                aborted = True
                break
            # Process kill requests every step (works when running or paused)
            with manager._test_kill_lock:
                to_kill = list(manager._test_kill_requests)
                manager._test_kill_requests.clear()
            for drone_id in to_kill:
                if drone_id in env.lifetimes:
                    env.lifetimes[drone_id] = 0.0
            # When paused: emit state, apply position updates, sleep until resumed
            while manager._test_paused and not manager._test_abort_requested:
                # Apply any position updates from client (drag-while-paused)
                with manager._test_positions_lock:
                    pending = manager._test_pending_positions
                    manager._test_pending_positions = None
                if pending:
                    for aid, pos in pending.items():
                        if aid in env.positions and len(pos) >= 2:
                            arr = np.array([float(pos[0]), float(pos[1])], dtype=np.float32)
                            env.positions[aid] = arr
                            env.velocities[aid] = np.zeros(2, dtype=np.float32)
                            # Update only the dragged drone's own knowledge; other drones
                            # must reacquire its position through connectivity.
                            if aid in env.position_tables:
                                env.position_tables[aid][aid] = arr.copy()
                # Process any kills that came in while paused
                with manager._test_kill_lock:
                    to_kill = list(manager._test_kill_requests)
                    manager._test_kill_requests.clear()
                for drone_id in to_kill:
                    if drone_id in env.lifetimes:
                        env.lifetimes[drone_id] = 0.0
                state = env.get_state_for_viz()
                num_active = state["num_active_drones"]
                if avg_conn_count > 0:
                    state["average_connectivity_ratio"] = avg_conn_sum / avg_conn_count
                state["origin_episodes_total"] = int(
                    origin_stats.get("episodes_total", 0) or 0
                )
                state["origin_timesteps_total"] = int(
                    origin_stats.get("timesteps_total", 0) or 0
                )
                if reward_steps > 0:
                    state["sim_reward_mean"] = round(reward_sum / reward_steps, 4)
                cum = state.get("cumulative_total") or {}
                if cum:
                    cum_sum = sum(cum.get(aid, 0.0) for aid in env.agents)
                    state["cumulative_total_sum"] = round(cum_sum, 2)
                    state["cumulative_total_mean"] = round(cum_sum / max(1, len(env.agents)), 2)
                    if reward_steps > 0:
                        state["mean_total_per_step"] = round(cum_sum / reward_steps, 4)
                if components_count > 0:
                    state["average_num_components"] = round(components_sum / components_count, 2)
                dist = state.get("distance_traveled") or {}
                if dist:
                    state["average_distance_traveled_per_drone"] = round(
                        sum(dist.get(aid, 0.0) for aid in env.agents) / max(1, len(env.agents)), 1
                    )
                if app.socketio is not None:
                    app.socketio.emit("test_state", state)
                if num_active == 0:
                    break
                time.sleep(0.05)
            if manager._test_paused and num_active == 0:
                break

            actions = {}
            for aid, a_obs in obs.items():
                if env.lifetimes.get(aid, 0.0) <= 0.0:
                    actions[aid] = np.array([0.0, 0.0], dtype=np.float32)
                    continue
                if inf_mode == TRAIN_MODE_RLLIB or inf_mode == "rllib_standalone":
                    policy = inf_obj.get(aid) or next(iter(inf_obj.values()))
                    actions[aid] = policy.act(a_obs)
                else:
                    policy = inf_obj.get(aid) or next(iter(inf_obj.values()))
                    actions[aid] = policy.act(a_obs, explore=False)

            if step < 5 or step % 100 == 0:
                for aid, act in actions.items():
                    print(f"[DEBUG] step={step} {aid} action={act}")

            obs, rewards, terminateds, _, _ = env.step(actions)
            state = env.get_state_for_viz()
            num_active = state["num_active_drones"]
            curr_conn = state["current_connectivity_ratio"]

            if rewards:
                alive_ids = [aid for aid in env.agents if env.lifetimes.get(aid, 0.0) > 0.0]
                if alive_ids:
                    step_mean = sum(rewards[a] for a in alive_ids) / len(alive_ids)
                else:
                    step_mean = sum(rewards.values()) / len(rewards)
                reward_sum += step_mean
                reward_steps += 1
                state["step_reward_mean"] = round(step_mean, 4)
                state["sim_reward_mean"] = round(reward_sum / reward_steps, 4)
            cum = state.get("cumulative_total") or {}
            if cum:
                cum_sum = sum(cum.get(aid, 0.0) for aid in env.agents)
                state["cumulative_total_sum"] = round(cum_sum, 2)
                state["cumulative_total_mean"] = round(cum_sum / max(1, len(env.agents)), 2)
                if reward_steps > 0:
                    state["mean_total_per_step"] = round(cum_sum / reward_steps, 4)
            components_sum += state.get("num_components", 0)
            components_count += 1
            if components_count > 0:
                state["average_num_components"] = round(components_sum / components_count, 2)
            dist = state.get("distance_traveled") or {}
            if dist:
                state["average_distance_traveled_per_drone"] = round(
                    sum(dist.get(aid, 0.0) for aid in env.agents) / max(1, len(env.agents)), 1
                )

            # Avg conn. ratio: average until first node death
            if not first_death_seen:
                if num_active < n_agents:
                    first_death_seen = True
                else:
                    avg_conn_sum += curr_conn
                    avg_conn_count += 1
            if avg_conn_count > 0:
                state["average_connectivity_ratio"] = avg_conn_sum / avg_conn_count

            state["origin_episodes_total"] = int(
                origin_stats.get("episodes_total", 0) or 0
            )
            state["origin_timesteps_total"] = int(
                origin_stats.get("timesteps_total", 0) or 0
            )
            if app.socketio is not None:
                app.socketio.emit("test_state", state)

            # End only when all nodes die (not on first death like training)
            if num_active == 0:
                break

            # Sleep in small chunks so we re-read speed frequently (responsive to slider)
            # Real-time: 1 sim step = TIMESTEP_SEC (1s); wait TIMESTEP_SEC/speed per frame
            total_sleep = TIMESTEP_SEC / max(0.25, manager._test_speed)
            elapsed = 0.0
            while elapsed < total_sleep:
                with manager._test_speed_lock:
                    speed = manager._test_speed
                total_sleep = TIMESTEP_SEC / max(0.25, speed)
                chunk = min(0.002, total_sleep - elapsed)
                if chunk > 0:
                    time.sleep(chunk)
                elapsed += chunk

        # Notify clients that test simulation has finished
        if app.socketio is not None:
            print(f"[TEST] _run_test_simulation: emitting test_done (aborted={aborted})")
            app.socketio.emit("test_done", {"done": True, "aborted": aborted})
    except Exception as e:
        print(f"[TEST ERROR] _run_test_simulation raised: {e!r}")
        traceback.print_exc()
    finally:
        manager._return_test_inference(inf_mode, inf_obj)


@app.socketio.on("connect")
def on_connect():
    """Send current training status when client connects (e.g. page load or refresh)."""
    try:
        # Only show "training" if process is actually running (avoid stale progress file after restart)
        actually_running = (
            manager._train_running.is_set()
            and manager._train_proc is not None
            and manager._train_proc.poll() is None
        )
        p = _load_progress(manager)
        if p:
            status = p.get("status", "idle")
            # If progress says training but process is dead, treat as paused/idle (stale) and fix file
            if status == "training" and not actually_running:
                status = "idle" if manager._train_canceled else "paused"
                p["status"] = status
                _write_progress(manager, p)
            # Treat legacy "canceled" as "idle" and fix file
            if status == "canceled":
                status = "idle"
                p["status"] = "idle"
                _write_progress(manager, p)
            if status == "training":
                elapsed = (
                    int(time.time() - manager._train_started_at)
                    if manager._train_started_at is not None
                    else 0
                )
                emit_data = {
                    "status": "training",
                    "train_mode": p.get("train_mode", manager.get_train_mode()),
                    "episode_reward_mean": float(p.get("episode_reward_mean", 0)),
                    "timesteps_total": int(p.get("timesteps_total", 0)),
                    "episodes_total": int(p.get("episodes_total", 0)),
                    "iteration": int(p.get("iteration", 0)),
                    "training_elapsed_seconds": elapsed,
                    "device": _device_display(p.get("device", "—"), manager),
                    "log_history": list(_training_log_history),
                }
                if p.get("log_line"):
                    emit_data["log_line"] = p["log_line"]
                app.socketio.emit("train_status", emit_data)
            elif status in ("paused", "idle"):
                if status == "idle":
                    emit_data = {
                        "status": "idle",
                        "train_mode": p.get("train_mode", manager.get_train_mode()),
                        "episode_reward_mean": 0.0,
                        "timesteps_total": 0,
                        "episodes_total": 0,
                        "iteration": 0,
                        "training_elapsed_seconds": 0,
                        "device": _device_display(p.get("device", "—"), manager),
                        "log_line": "Idle",
                        "log_history": list(_training_log_history),
                    }
                else:
                    emit_data = {
                        "status": "paused",
                        "train_mode": p.get("train_mode", manager.get_train_mode()),
                        "episode_reward_mean": float(p.get("episode_reward_mean", 0)),
                        "timesteps_total": int(p.get("timesteps_total", 0)),
                        "episodes_total": int(p.get("episodes_total", 0)),
                        "iteration": int(p.get("iteration", 0)),
                        "training_elapsed_seconds": 0,
                        "device": _device_display(p.get("device", "—"), manager),
                        "log_line": "[WORKER] Training paused",
                        "log_history": list(_training_log_history),
                    }
                app.socketio.emit("train_status", emit_data)
    except Exception:
        pass


@app.socketio.on("test_abort")
def on_test_abort():
    manager._test_abort_requested = True


@app.socketio.on("test_pause")
def on_test_pause():
    manager._test_paused = True


@app.socketio.on("test_resume")
def on_test_resume():
    manager._test_paused = False


@app.socketio.on("test_set_positions")
def on_test_set_positions(data):
    """Update env positions when simulation is paused (after user drags drones)."""
    positions = data.get("positions")
    if isinstance(positions, dict):
        with manager._test_positions_lock:
            manager._test_pending_positions = positions


@app.socketio.on("test_kill_drone")
def on_test_kill_drone(data):
    drone_id = data.get("drone_id") if isinstance(data, dict) else None
    if drone_id:
        with manager._test_kill_lock:
            manager._test_kill_requests.append(drone_id)


@app.socketio.on("test_set_speed")
def on_test_set_speed(data):
    speed = data.get("speed") if isinstance(data, dict) else None
    if speed is not None:
        with manager._test_speed_lock:
            manager._test_speed = max(0.25, min(32.0, float(speed)))


def main():
    # SocketIO instance is attached to the app module after create_app().
    if app.socketio is None:
        raise RuntimeError("SocketIO not initialized")

    # Run on localhost:4000
    app.socketio.run(flask_app, host="0.0.0.0", port=4000, allow_unsafe_werkzeug=True)


if __name__ == "__main__":
    main()

