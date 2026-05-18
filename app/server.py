"""Flask + SocketIO server for the dogfight drone simulation."""

import atexit
import json
import os
import pickle
from datetime import datetime
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
from typing import Dict

import numpy as np
import torch
from flask import jsonify, make_response, request, send_file

import app
from env.dogfight_env import DogfightEnv, BORDER_MARGIN, FIELD_SIZE, TIMESTEP_SEC

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROGRESS_PATH = os.path.join(_PROJECT_ROOT, "train_progress.json")
_WEIGHTS_PATH = os.path.join(_PROJECT_ROOT, "train_weights.pkl")
_BEST_WEIGHTS_PATH = os.path.join(_PROJECT_ROOT, "train_weights_best.pkl")
_STOP_PATH = os.path.join(_PROJECT_ROOT, "train_stop.flag")
_CANCELED_FLAG_PATH = os.path.join(_PROJECT_ROOT, "train_canceled.flag")
_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "train_config.json")
_PROGRESS_LOCK_PATH = os.path.join(_PROJECT_ROOT, "train_progress.lock")
_KPI_LOG_PATH = os.path.join(_PROJECT_ROOT, "train_episode_kpis.jsonl")
_CURRICULUM_PATH = os.path.join(_PROJECT_ROOT, "train_curriculum.json")

_training_log_history = []
_training_log_last_iter = -1
MAX_TRAINING_LOG_HISTORY = 100


def _validate_sim_composition(data: dict) -> str | None:
    comp = data.get("composition")
    if not isinstance(comp, dict):
        return None
    blue = comp.get("blue") if isinstance(comp.get("blue"), dict) else {}
    red = comp.get("red") if isinstance(comp.get("red"), dict) else {}
    blue_cargo = int(blue.get("cargo", 0) or 0)
    red_total = int(sum(int(red.get(k, 0) or 0) for k in ("cargo", "armed", "interceptor", "armed_interceptor")))
    if blue_cargo <= 0:
        return "Simulation requires at least one blue cargo drone."
    if red_total <= 0:
        return "Simulation requires at least one red drone."
    return None


def _remove_weights_on_exit():
    if os.path.exists(_WEIGHTS_PATH):
        try:
            os.remove(_WEIGHTS_PATH)
        except Exception:
            pass


atexit.register(_remove_weights_on_exit)


class TrainingManager:
    def __init__(self, team_size: int = 10):
        try:
            if os.path.exists(_CONFIG_PATH):
                with open(_CONFIG_PATH, "r") as f:
                    cfg = json.load(f)
                self.team_size = max(2, min(40, int(cfg.get("team_size", team_size))))
            else:
                self.team_size = team_size
        except Exception:
            self.team_size = team_size
        self._train_proc: subprocess.Popen | None = None
        self._poll_thread: threading.Thread | None = None
        self._train_running = threading.Event()
        self._last_train_stats: Dict = {"episodes_total": 0, "timesteps_total": 0}
        self._test_paused = False
        self._test_abort_requested = False
        self._test_kill_requests: list[str] = []
        self._test_kill_lock = threading.Lock()
        self._test_speed: float = 1.0
        self._test_speed_lock = threading.Lock()
        self._test_env = None
        self._test_env_lock = threading.Lock()
        self._test_run_id = 0
        self._train_started_at: float | None = None
        self._train_canceled: bool = False

        # Prevent stale workers from previous app runs interleaving logs.
        # Can be disabled when an external supervisor (tmux stack script)
        # intentionally owns worker lifecycle.
        skip_stale_kill = str(os.environ.get("SWARMCON_SKIP_STALE_WORKER_KILL", "0")).strip().lower()
        if skip_stale_kill not in ("1", "true", "yes", "on"):
            self._kill_stale_training_workers()

    def _kill_stale_training_workers(self):
        """
        Kill existing train_worker.py processes (best-effort).

        Used to avoid duplicate workers writing to the same progress/weights files.
        Can be bypassed via SWARMCON_SKIP_STALE_WORKER_KILL when an external
        process supervisor owns worker lifecycle.
        """
        try:
            ps = subprocess.check_output(["ps", "aux"], text=True)
        except Exception:
            return

        current_pid = self._train_proc.pid if self._train_proc is not None else None
        pids_to_kill: list[int] = []
        for line in ps.splitlines():
            if "train_worker.py" not in line:
                continue
            # `ps aux` format: USER PID %CPU %MEM ... so PID is token #2.
            m = re.match(r"^\S+\s+(\d+)\s+", line)
            if not m:
                continue
            try:
                pid = int(m.group(1))
            except ValueError:
                continue
            if current_pid is not None and pid == current_pid:
                continue
            pids_to_kill.append(pid)

        if not pids_to_kill:
            return

        # First try SIGTERM.
        for pid in sorted(set(pids_to_kill)):
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception:
                pass

        time.sleep(1.0)

        # Force-kill any remaining.
        for pid in sorted(set(pids_to_kill)):
            if current_pid is not None and pid == current_pid:
                continue
            try:
                os.kill(pid, 0)  # check existence
            except ProcessLookupError:
                continue
            except Exception:
                continue
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                pass

    def _load_config(self) -> dict:
        defaults = {"train_mode": "rllib", "team_size": 10, "max_steps": 500, "worker_mode": "local"}
        try:
            if os.path.exists(_CONFIG_PATH):
                with open(_CONFIG_PATH, "r") as f:
                    defaults.update(json.load(f))
        except Exception:
            pass
        wm = str(defaults.get("worker_mode", "local")).strip().lower()
        defaults["worker_mode"] = wm if wm in ("local", "remote") else "local"
        return defaults

    def _wipe_training_artifacts(self):
        for path in [
            _WEIGHTS_PATH,
            _BEST_WEIGHTS_PATH,
            _PROGRESS_LOCK_PATH,
            _KPI_LOG_PATH,
            _STOP_PATH,
            _CANCELED_FLAG_PATH,
            _CURRICULUM_PATH,
        ]:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass

    def _save_config(self, cfg: dict):
        with open(_CONFIG_PATH, "w") as f:
            json.dump(cfg, f)

    def get_train_config(self) -> dict:
        cfg = self._load_config()
        return {
            "train_mode": "rllib",
            "team_size": int(cfg.get("team_size", 10)),
            "max_steps": int(cfg.get("max_steps", 500)),
            "worker_mode": str(cfg.get("worker_mode", "local")),
        }

    def set_train_config(self, team_size=None, max_steps=None, worker_mode=None):
        cfg = self._load_config()
        if team_size is not None:
            cfg["team_size"] = max(2, min(40, int(team_size)))
            self.team_size = cfg["team_size"]
        if max_steps is not None:
            cfg["max_steps"] = max(50, min(10000, int(max_steps)))
        if worker_mode is not None:
            wm = str(worker_mode).strip().lower()
            if wm in ("local", "remote"):
                cfg["worker_mode"] = wm
        self._save_config(cfg)

    def start_training(self):
        if self._train_running.is_set():
            return
        # Ensure no duplicate workers are running before launching a new one.
        self._kill_stale_training_workers()
        if self._train_proc is not None and self._train_proc.poll() is None:
            self._train_proc.kill()
            try:
                self._train_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            self._train_proc = None
        self._train_running.clear()
        if self._poll_thread is not None and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=15)

        global _training_log_history, _training_log_last_iter
        _training_log_history = []
        _training_log_last_iter = -1

        if os.path.exists(_STOP_PATH):
            os.remove(_STOP_PATH)
        if os.path.exists(_CANCELED_FLAG_PATH):
            os.remove(_CANCELED_FLAG_PATH)
        self._train_canceled = False

        cfg = self._load_config()
        max_steps = max(50, min(10000, int(cfg.get("max_steps", 500))))
        worker_mode = str(cfg.get("worker_mode", "local")).strip().lower()
        if worker_mode not in ("local", "remote"):
            worker_mode = "local"

        with open(_PROGRESS_PATH, "w") as f:
            json.dump({
                "status": "training", "train_mode": "rllib",
                "episodes_total": 0, "timesteps_total": 0,
                "episode_reward_mean": 0.0, "iteration": 0,
                "device": "—",
                "log_line": "[WORKER] Starting dogfight PPO training…",
            }, f)

        worker_script = os.path.join(_PROJECT_ROOT, "train_worker.py")
        env = os.environ.copy()
        env["SWARMCON_DATA_DIR"] = _PROJECT_ROOT
        env["SWARMCON_TEAM_SIZE"] = str(self.team_size)
        env["SWARMCON_MAX_STEPS"] = str(max_steps)
        env["RAY_RESULTS"] = "/tmp/ray_results"
        env["SWARMCON_WORKER_MODE"] = worker_mode
        if worker_mode == "local":
            # Prevent accidental remote attach during local runs.
            env.pop("SWARMCON_RAY_ADDRESS", None)

        # Use python3.10 explicitly (deps installed there)
        python_bin = "python3.10"
        self._train_started_at = time.time()
        self._train_proc = subprocess.Popen(
            [python_bin, worker_script],
            cwd=_PROJECT_ROOT, env=env, stdout=None, stderr=None,
        )
        self._train_running.set()
        _training_log_history = [{"elapsed_seconds": 0, "log_line": "[WORKER] Starting dogfight PPO training…"}]
        _training_log_last_iter = 0

        if app.socketio is not None:
            app.socketio.emit("train_status", {
                "status": "training", "train_mode": "rllib",
                "episode_reward_mean": 0.0, "timesteps_total": 0,
                "episodes_total": 0, "iteration": 0,
                "training_elapsed_seconds": 0, "device": "—",
                "log_line": "[WORKER] Starting dogfight PPO training…",
                "log_history": list(_training_log_history),
            })

        self._poll_thread = threading.Thread(target=self._poll_progress, daemon=True)
        self._poll_thread.start()

    def stop_training(self, canceled: bool = False):
        self._train_canceled = canceled
        self._train_running.clear()
        if canceled:
            try:
                with open(_CANCELED_FLAG_PATH, "w") as _:
                    pass
            except OSError:
                pass
        with open(_STOP_PATH, "w") as f:
            f.write("1")
        if self._train_proc and self._train_proc.poll() is None:
            try:
                self._train_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                # Guard against races where _train_proc might get nulled.
                if self._train_proc is not None:
                    self._train_proc.kill()
                    self._train_proc.wait(timeout=5)
        self._train_proc = None
        # Best-effort cleanup: ensure there isn't an orphan train_worker.
        self._kill_stale_training_workers()
        if canceled:
            # Cancel should perform a full policy/training-state wipe, even if
            # worker shutdown raced with writes.
            self._wipe_training_artifacts()
            try:
                with open(_PROGRESS_PATH, "w") as f:
                    json.dump({
                        "status": "idle", "train_mode": "rllib",
                        "episodes_total": 0, "timesteps_total": 0,
                        "episode_reward_mean": 0.0, "iteration": 0,
                        "device": "—", "log_line": "Idle",
                    }, f)
            except OSError:
                pass

        if app.socketio is not None:
            try:
                p = self._load_progress() or {}
                if canceled:
                    payload = {
                        "status": "idle", "train_mode": "rllib",
                        "episode_reward_mean": 0.0, "timesteps_total": 0,
                        "episodes_total": 0, "iteration": 0,
                        "training_elapsed_seconds": 0, "device": "—",
                        "log_line": "Idle",
                    }
                else:
                    elapsed = int(time.time() - self._train_started_at) if self._train_started_at else 0
                    payload = {
                        "status": "paused", "train_mode": "rllib",
                        "episode_reward_mean": float(p.get("episode_reward_mean", 0)),
                        "timesteps_total": int(p.get("timesteps_total", 0)),
                        "episodes_total": int(p.get("episodes_total", 0)),
                        "iteration": int(p.get("iteration", 0)),
                        "training_elapsed_seconds": elapsed,
                        "device": p.get("device", "—"),
                        "log_line": "[WORKER] Training paused",
                    }
                app.socketio.emit("train_status", payload)
            except Exception:
                pass

    def _load_progress(self) -> dict | None:
        try:
            with open(_PROGRESS_PATH, "r") as f:
                return json.load(f)
        except Exception:
            return None

    def _poll_progress(self):
        while self._train_running.is_set() and self._train_proc and self._train_proc.poll() is None:
            try:
                p = self._load_progress()
                if p:
                    self._last_train_stats = {
                        "episodes_total": int(p.get("episodes_total", 0)),
                        "timesteps_total": int(p.get("timesteps_total", 0)),
                        "iteration": int(p.get("iteration", 0)),
                    }
                    elapsed = int(time.time() - self._train_started_at) if self._train_started_at else 0
                    if app.socketio is not None:
                        global _training_log_history, _training_log_last_iter
                        it = self._last_train_stats.get("iteration", 0)
                        log_line = p.get("log_line")
                        if log_line and it != _training_log_last_iter:
                            _training_log_history.append({"elapsed_seconds": elapsed, "log_line": log_line})
                            _training_log_last_iter = it
                            if len(_training_log_history) > MAX_TRAINING_LOG_HISTORY:
                                _training_log_history.pop(0)
                        app.socketio.emit("train_status", {
                            "status": p.get("status", "training"),
                            "train_mode": "rllib",
                            "episode_reward_mean": float(p.get("episode_reward_mean", 0)),
                            "timesteps_total": self._last_train_stats["timesteps_total"],
                            "episodes_total": self._last_train_stats["episodes_total"],
                            "iteration": self._last_train_stats["iteration"],
                            "worker_mode": p.get("worker_mode", "local"),
                            "num_env_runners": int(p.get("num_env_runners", 0)),
                            "kpi_window_count": int(p.get("kpi_window_count", 0)),
                            "cargo_intercept_rate": float(p.get("cargo_intercept_rate", 0)),
                            "cargo_escape_rate": float(p.get("cargo_escape_rate", 0)),
                            "mean_time_to_intercept_steps": float(p.get("mean_time_to_intercept_steps", 0)),
                            "kpi_wins_red": int(p.get("kpi_wins_red", 0)),
                            "kpi_wins_blue": int(p.get("kpi_wins_blue", 0)),
                            "kpi_draws": int(p.get("kpi_draws", 0)),
                            "cargo_in_range_fraction": float(p.get("cargo_in_range_fraction", 0)),
                            "avg_min_red_cargo_distance": float(p.get("avg_min_red_cargo_distance", 0)),
                            "training_elapsed_seconds": elapsed,
                            "device": p.get("device", "—"),
                            "log_line": log_line,
                            "log_history": list(_training_log_history),
                        })
            except Exception as e:
                print(f"[TRAIN] poll error: {e}")
            time.sleep(0.5)
        self._train_running.clear()
        self._train_proc = None

    def has_trained_weights(self) -> bool:
        if self._train_canceled:
            return False
        return os.path.exists(_WEIGHTS_PATH)

    def has_best_weights(self) -> bool:
        return os.path.exists(_BEST_WEIGHTS_PATH)

    def snapshot_weights(self) -> Dict:
        if not os.path.exists(_WEIGHTS_PATH):
            return {}
        try:
            with open(_WEIGHTS_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            return {}

    def snapshot_best_weights(self) -> Dict:
        if not os.path.exists(_BEST_WEIGHTS_PATH):
            return {}
        try:
            with open(_BEST_WEIGHTS_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            return {}

    def get_last_train_stats(self) -> Dict:
        try:
            p = self._load_progress()
            if p:
                return {
                    "episodes_total": int(p.get("episodes_total", 0)),
                    "timesteps_total": int(p.get("timesteps_total", 0)),
                    "best_iteration": int(p.get("best_iteration", 0)),
                    "best_episode_reward_mean": float(p.get("best_episode_reward_mean", 0)),
                    "best_episodes_total": int(p.get("best_episodes_total", 0)),
                    "best_timesteps_total": int(p.get("best_timesteps_total", 0)),
                }
        except Exception:
            pass
        return dict(self._last_train_stats)


manager = TrainingManager()
flask_app = app.create_app()


@flask_app.route("/")
def index():
    resp = make_response(flask_app.send_static_file("index.html"))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


@flask_app.route("/train/config", methods=["GET", "POST"])
def train_config_route():
    if request.method == "GET":
        cfg = manager.get_train_config()
        return jsonify(cfg)
    data = request.json or {}
    manager.set_train_config(
        team_size=data.get("team_size"),
        max_steps=data.get("max_steps"),
        worker_mode=data.get("worker_mode"),
    )
    return jsonify({"status": "ok", **manager.get_train_config()})


@flask_app.route("/train/start", methods=["POST"])
def start_train_route():
    data = request.json or {}
    manager.set_train_config(
        team_size=data.get("team_size"),
        max_steps=data.get("max_steps"),
        worker_mode=data.get("worker_mode"),
    )
    manager.start_training()
    return jsonify({"status": "training_started"})


@flask_app.route("/train/stop", methods=["POST"])
def stop_train_route():
    data = request.get_json(silent=True) or {}
    manager.stop_training(canceled=bool(data.get("canceled", False)))
    return jsonify({"status": "training_stopped"})


@flask_app.route("/train/export")
def export_model_route():
    if not manager.has_trained_weights():
        return jsonify({"status": "error", "message": "No trained model"}), 404
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return send_file(_WEIGHTS_PATH, as_attachment=True,
                     download_name=f"dogfight_weights_{ts}.pkl",
                     mimetype="application/octet-stream", max_age=0)


@flask_app.route("/train/import", methods=["POST"])
def import_model_route():
    file = request.files.get("file") or request.files.get("weights")
    if not file:
        return jsonify({"status": "error", "message": "No file"}), 400
    try:
        data = file.read()
        weights = pickle.loads(data)
        with open(_WEIGHTS_PATH, "wb") as f:
            pickle.dump(weights, f)
        if app.socketio is not None:
            app.socketio.emit("train_status", {
                "status": "paused", "train_mode": "rllib",
                "log_line": "[WORKER] Model imported.",
            })
        return jsonify({"status": "ok", "message": "Model imported"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@flask_app.route("/test/create", methods=["POST"])
def test_create_route():
    data = request.json or {}
    comp_err = _validate_sim_composition(data)
    if comp_err:
        return jsonify({"status": "error", "message": comp_err}), 400
    # Arena creation should work when either current or best snapshot exists.
    # This keeps "Best weights" simulation functional after app restarts where
    # only the best checkpoint may remain on disk.
    if not (manager.has_trained_weights() or manager.has_best_weights()):
        return jsonify({"status": "error", "message": "No trained or best weights yet."}), 400
    env_cfg = {
        "max_steps": 2000,
        "base_lifetime_sec": float(data.get("base_lifetime_sec", 1200)),
    }
    if "composition" in data:
        env_cfg["composition"] = data["composition"]
    else:
        env_cfg["team_size"] = int(data.get("team_size", manager.team_size))
    env = DogfightEnv(env_cfg)
    env.reset()
    state = env.get_state_for_viz()
    return jsonify({"status": "ok", "state": state})


@flask_app.route("/test/run", methods=["POST"])
def run_test_route():
    data = request.json or {}
    comp_err = _validate_sim_composition(data)
    if comp_err:
        return jsonify({"status": "error", "message": comp_err}), 400
    num_steps = int(data.get("steps", 1000))
    base_lifetime = float(data.get("base_lifetime_sec", 1200))
    initial_positions = data.get("initial_positions")
    initial_flag_position = data.get("initial_flag_position")
    initial_targets = data.get("initial_targets")
    use_best_req = data.get("use_best_weights", None)
    if use_best_req is None:
        # Default for API / scripts: prefer validation-best checkpoint when present.
        use_best = manager.has_best_weights()
    else:
        use_best = bool(use_best_req)
    with manager._test_speed_lock:
        manager._test_speed = max(0.25, min(32, float(data.get("speed", 1.0))))

    source = "best" if use_best else "latest"
    if use_best and not manager.has_best_weights():
        if manager.has_trained_weights():
            use_best = False
            source = "latest"
        else:
            source = "scripted_red"
    if not use_best and source == "latest" and not manager.has_trained_weights():
        if manager.has_best_weights():
            use_best = True
            source = "best"
        else:
            source = "scripted_red"

    if source == "best":
        weights = manager.snapshot_best_weights()
    elif source == "latest":
        weights = manager.snapshot_weights()
    else:
        weights = {}

    env_cfg = {
        "max_steps": 2000,
        "base_lifetime_sec": base_lifetime,
    }
    if "composition" in data:
        env_cfg["composition"] = data["composition"]
    else:
        env_cfg["team_size"] = int(data.get("team_size", manager.team_size))

    manager._test_paused = False
    manager._test_abort_requested = False
    with manager._test_kill_lock:
        manager._test_kill_requests.clear()

    origin_stats = manager.get_last_train_stats()
    snapshot_episodes = int(
        origin_stats.get("best_episodes_total", 0)
        if use_best
        else origin_stats.get("episodes_total", 0)
    )
    snapshot_timesteps = int(
        origin_stats.get("best_timesteps_total", 0)
        if use_best
        else origin_stats.get("timesteps_total", 0)
    )
    if app.socketio is not None:
        manager._test_run_id += 1
        run_id = int(manager._test_run_id)
        app.socketio.start_background_task(
            _run_test_simulation, weights, num_steps, env_cfg,
            origin_stats, initial_positions, initial_flag_position, initial_targets, run_id)
        app.socketio.emit("test_start", {
            "run_id": run_id,
            "episodes_total": snapshot_episodes,
            "timesteps_total": snapshot_timesteps,
            "snapshot_source": source,
        })
    return jsonify({"status": "test_started", "snapshot_source": source, "run_id": int(manager._test_run_id)})


@flask_app.route("/test/state", methods=["GET"])
def test_state_route():
    with manager._test_env_lock:
        env = manager._test_env
    if env is None:
        return jsonify({"status": "idle"})
    try:
        state = env.get_state_for_viz()
        return jsonify({"status": "running", "state": state})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


def _run_test_simulation(
    weights,
    num_steps,
    env_cfg,
    origin_stats,
    initial_positions=None,
    initial_flag_position=None,
    initial_targets=None,
    run_id: int | None = None,
):
    from models.dogfight_inference import StandaloneDogfightPolicy
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        policy = None
        if weights:
            try:
                policy = StandaloneDogfightPolicy(weights, device=device)
            except Exception:
                policy = None
        env = DogfightEnv(env_cfg)
        obs, _ = env.reset()
        if not any(str(aid).startswith("red") for aid in obs.keys()):
            if app.socketio:
                app.socketio.emit("test_done", {
                    "run_id": run_id,
                    "done": True,
                    "aborted": True,
                    "message": "No active red agents at simulation start.",
                })
            return
        with manager._test_env_lock:
            manager._test_env = env

        # Apply user-dragged initial positions (world coordinates).
        # This ensures the simulation starts from the same configuration we show in the UI.
        if isinstance(initial_positions, dict):
            for aid, p in initial_positions.items():
                if aid not in env.positions:
                    continue
                if not (isinstance(p, (list, tuple)) and len(p) >= 2):
                    continue
                try:
                    x = float(p[0])
                    y = float(p[1])
                    z = float(p[2]) if len(p) > 2 else float(env.positions[aid][2])
                except Exception:
                    continue
                x = max(0.0, min(float(env.field_size_x), x))
                y = max(0.0, min(float(env.field_size_y), y))
                z = max(0.0, min(float(env.field_size_z), z))
                env.positions[aid] = np.array([x, y, z], dtype=np.float32)
                env.velocities[aid] = np.zeros(3, dtype=np.float32)

        # Apply user-dragged objective positions (world coordinates).
        def _apply_targets_from_ui(flag_pos, targets_list):
            margin_xy = max(5.0, float(getattr(env, "CONVOY_TARGET_RADIUS", 10.0)))
            fx_max = float(getattr(env, "field_size_x", env.field_size))
            fy_max = float(getattr(env, "field_size_y", env.field_size))
            fz_max = float(getattr(env, "field_size_z", 400.0))
            margin_z = max(8.0, fz_max * 0.02)

            def _clip_xy(x: float, y: float) -> tuple[float, float]:
                return (
                    max(margin_xy, min(fx_max - margin_xy, x)),
                    max(margin_xy, min(fy_max - margin_xy, y)),
                )

            def _clip_z(z0: float) -> float:
                return max(margin_z, min(fz_max - margin_z, z0))

            if isinstance(targets_list, list) and len(targets_list) > 0 and hasattr(env, "target_positions"):
                n = min(int(getattr(env, "num_targets", 1)), len(targets_list), int(env.target_positions.shape[0]))
                for i in range(n):
                    tp = targets_list[i]
                    if not (isinstance(tp, (list, tuple)) and len(tp) >= 2):
                        continue
                    fx, fy = _clip_xy(float(tp[0]), float(tp[1]))
                    fz = _clip_z(float(tp[2]) if len(tp) > 2 else float(env.target_positions[i, 2]))
                    env.target_positions[i] = np.array([fx, fy, fz], dtype=np.float32)
                env.target_pos = env.target_positions[0].copy()
            elif (
                isinstance(flag_pos, (list, tuple))
                and len(flag_pos) >= 2
                and hasattr(env, "target_pos")
                and env.target_pos is not None
            ):
                try:
                    fx, fy = _clip_xy(float(flag_pos[0]), float(flag_pos[1]))
                    fz = _clip_z(float(flag_pos[2]) if len(flag_pos) > 2 else float(env.target_positions[0, 2]))
                    env.target_positions[0] = np.array([fx, fy, fz], dtype=np.float32)
                    env.target_pos = env.target_positions[0].copy()
                except Exception:
                    pass

        _apply_targets_from_ui(initial_flag_position, initial_targets)

        if hasattr(env, "_blue_cargo_ids") and hasattr(env, "_prev_target_dist"):
            for cid in env._blue_cargo_ids:
                if hasattr(env, "_is_alive") and env._is_alive(cid) and cid in env.positions:
                    nav = env._closest_on_assigned_cylinder(cid, env.positions[cid])
                    if nav is not None:
                        env._prev_target_dist[cid] = float(np.linalg.norm(env.positions[cid] - nav))
            for aid in env.blue_ids:
                if env.drone_types.get(aid) == "cargo":
                    continue
                if hasattr(env, "_is_alive") and env._is_alive(aid) and aid in env.positions:
                    g2 = env._nearest_escort_goal_point(env.positions[aid])
                    if g2 is not None:
                        env._prev_target_dist[aid] = float(np.linalg.norm(env.positions[aid] - g2))

        state0 = env.get_state_for_viz()
        if run_id is not None:
            state0["run_id"] = int(run_id)
        if app.socketio:
            app.socketio.emit("test_state", state0)

        aborted = False
        for step in range(num_steps):
            if manager._test_abort_requested:
                aborted = True
                break

            with manager._test_kill_lock:
                kills = list(manager._test_kill_requests)
                manager._test_kill_requests.clear()
            if kills:
                if hasattr(env, "apply_external_deaths"):
                    env.apply_external_deaths(kills, record_events=True)
                else:
                    for kid in kills:
                        if kid in env.lifetimes:
                            env.lifetimes[kid] = 0.0

            while manager._test_paused and not manager._test_abort_requested:
                with manager._test_kill_lock:
                    kills = list(manager._test_kill_requests)
                    manager._test_kill_requests.clear()
                if kills:
                    if hasattr(env, "apply_external_deaths"):
                        env.apply_external_deaths(kills, record_events=True)
                    else:
                        for kid in kills:
                            if kid in env.lifetimes:
                                env.lifetimes[kid] = 0.0
                state = env.get_state_for_viz()
                if app.socketio:
                    app.socketio.emit("test_state", state)
                if state["game_over"]:
                    break
                time.sleep(0.05)
            if manager._test_paused and env._game_over:
                break

            # Simulation contract: only red is policy-controlled; blue is scripted by env.
            # If weights are unavailable, fallback to a deterministic scripted red chaser.
            actions = {}
            for aid, a_obs in obs.items():
                if not str(aid).startswith("red"):
                    continue
                if not env._is_alive(aid):
                    actions[aid] = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                else:
                    if policy is not None:
                        actions[aid] = policy.act(a_obs, aid)
                    else:
                        live_cargo = [cid for cid in getattr(env, "_blue_cargo_ids", []) if env._is_alive(cid)]
                        if not live_cargo:
                            actions[aid] = np.array([0.6, 0.0, 0.0, 0.0], dtype=np.float32)
                        else:
                            myp = env.positions[aid]
                            target = min(live_cargo, key=lambda cid: float(np.linalg.norm(env.positions[cid] - myp)))
                            tp = env.positions[target]
                            tp_aim = tp
                            lead = float(getattr(env, "red_pursuit_lead_sec", 0.0))
                            if lead > 0.0:
                                cv = env.velocities.get(target, np.zeros(3, dtype=np.float32))
                                spd = float(np.linalg.norm(cv))
                                if spd > 0.2:
                                    dgc = float(np.linalg.norm(tp - myp))
                                    max_ld = 0.45 * max(dgc, 8.0)
                                    tau = min(lead, max_ld / max(spd, 1e-3))
                                    tp_aim = (tp + cv * float(tau)).astype(np.float32, copy=False)
                            dx = float(tp_aim[0] - myp[0])
                            dy = float(tp_aim[1] - myp[1])
                            desired = float(np.arctan2(dy, dx))
                            cur_h = float(env._last_heading.get(aid, 0.0))
                            delta_h = desired - cur_h
                            while delta_h > np.pi:
                                delta_h -= 2 * np.pi
                            while delta_h < -np.pi:
                                delta_h += 2 * np.pi
                            heading = float(np.clip(delta_h / (np.pi / 2), -1.0, 1.0))
                            dz = float(tp[2] - myp[2])
                            climb = float(np.clip(dz / max(float(env.field_size_z), 1.0) * 4.0, -1.0, 1.0))
                            dist = float(np.linalg.norm(tp - myp))
                            fire = 1.0 if (env.min_fire_distance < dist <= env.fire_range) else 0.0
                            actions[aid] = np.array([1.0, heading, climb, fire], dtype=np.float32)

            obs, rewards, terminateds, _, _ = env.step(actions)
            state = env.get_state_for_viz()
            if run_id is not None:
                state["run_id"] = int(run_id)
            if app.socketio:
                app.socketio.emit("test_state", state)

            if terminateds.get("__all__", False):
                break

            total_sleep = TIMESTEP_SEC / max(0.25, manager._test_speed)
            elapsed = 0.0
            while elapsed < total_sleep:
                with manager._test_speed_lock:
                    spd = manager._test_speed
                total_sleep = TIMESTEP_SEC / max(0.25, spd)
                chunk = min(0.002, total_sleep - elapsed)
                if chunk > 0:
                    time.sleep(chunk)
                elapsed += chunk

        if app.socketio:
            with manager._test_env_lock:
                manager._test_env = None
            app.socketio.emit("test_done", {"run_id": run_id, "done": True, "aborted": aborted})
    except Exception as e:
        print(f"[TEST ERROR] {e!r}")
        traceback.print_exc()
        if app.socketio:
            with manager._test_env_lock:
                manager._test_env = None
            app.socketio.emit("test_done", {"run_id": run_id, "done": True, "aborted": True, "message": str(e)})


@app.socketio.on("connect")
def on_connect():
    try:
        running = (manager._train_running.is_set() and manager._train_proc
                   and manager._train_proc.poll() is None)
        p = manager._load_progress()
        if p:
            status = p.get("status", "idle")
            if status == "training" and not running:
                status = "idle" if manager._train_canceled else "paused"
            elapsed = int(time.time() - manager._train_started_at) if manager._train_started_at and running else 0
            app.socketio.emit("train_status", {
                "status": status, "train_mode": "rllib",
                "episode_reward_mean": float(p.get("episode_reward_mean", 0)),
                "timesteps_total": int(p.get("timesteps_total", 0)),
                "episodes_total": int(p.get("episodes_total", 0)),
                "iteration": int(p.get("iteration", 0)),
                "worker_mode": p.get("worker_mode", "local"),
                "num_env_runners": int(p.get("num_env_runners", 0)),
                "kpi_window_count": int(p.get("kpi_window_count", 0)),
                "cargo_intercept_rate": float(p.get("cargo_intercept_rate", 0)),
                "cargo_escape_rate": float(p.get("cargo_escape_rate", 0)),
                "mean_time_to_intercept_steps": float(p.get("mean_time_to_intercept_steps", 0)),
                "kpi_wins_red": int(p.get("kpi_wins_red", 0)),
                "kpi_wins_blue": int(p.get("kpi_wins_blue", 0)),
                "kpi_draws": int(p.get("kpi_draws", 0)),
                "cargo_in_range_fraction": float(p.get("cargo_in_range_fraction", 0)),
                "avg_min_red_cargo_distance": float(p.get("avg_min_red_cargo_distance", 0)),
                "training_elapsed_seconds": elapsed,
                "device": p.get("device", "—"),
                "log_history": list(_training_log_history),
            })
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


@app.socketio.on("test_kill_drone")
def on_test_kill_drone(data):
    drone_id = data.get("drone_id") if isinstance(data, dict) else None
    if drone_id:
        with manager._test_kill_lock:
            manager._test_kill_requests.append(drone_id)


@app.socketio.on("test_set_speed")
def on_test_set_speed(data):
    spd = data.get("speed") if isinstance(data, dict) else None
    if spd is not None:
        with manager._test_speed_lock:
            manager._test_speed = max(0.25, min(32, float(spd)))


@app.socketio.on("test_set_target")
def on_test_set_target(data):
    """
    Update convoy target position while the simulation is paused.
    UI sends world coordinates for the target/flag.
    """
    if not isinstance(data, dict):
        return
    if not manager._test_paused:
        return
    pos = data.get("target_position") or data.get("target_pos")
    if not (isinstance(pos, (list, tuple)) and len(pos) >= 2):
        return

    try:
        fx = float(pos[0])
        fy = float(pos[1])
        tidx = int(data.get("target_index", data.get("target_idx", 0)))
    except Exception:
        return

    with manager._test_env_lock:
        env = manager._test_env
    if env is None or not hasattr(env, "target_positions"):
        return

    try:
        margin_xy = max(5.0, float(getattr(env, "CONVOY_TARGET_RADIUS", 10.0)))
        fx_max = float(getattr(env, "field_size_x", env.field_size))
        fy_max = float(getattr(env, "field_size_y", env.field_size))
        fz_max = float(getattr(env, "field_size_z", 400.0))
        margin_z = max(8.0, fz_max * 0.02)
        fx = max(margin_xy, min(fx_max - margin_xy, fx))
        fy = max(margin_xy, min(fy_max - margin_xy, fy))
        nt = int(getattr(env, "num_targets", 1))
        if tidx < 0 or tidx >= nt:
            tidx = 0
        fz = float(pos[2]) if len(pos) > 2 else float(env.target_positions[tidx, 2])
        fz = max(margin_z, min(fz_max - margin_z, fz))
        env.target_positions[tidx] = np.array([fx, fy, fz], dtype=np.float32)
        env.target_pos = env.target_positions[0].copy()

        if hasattr(env, "_blue_cargo_ids") and hasattr(env, "_prev_target_dist"):
            for cid in env._blue_cargo_ids:
                if hasattr(env, "_is_alive") and env._is_alive(cid) and cid in env.positions:
                    nav = env._closest_on_assigned_cylinder(cid, env.positions[cid])
                    if nav is not None:
                        env._prev_target_dist[cid] = float(np.linalg.norm(env.positions[cid] - nav))
            for aid in env.blue_ids:
                if env.drone_types.get(aid) == "cargo":
                    continue
                if hasattr(env, "_is_alive") and env._is_alive(aid) and aid in env.positions:
                    g2 = env._nearest_escort_goal_point(env.positions[aid])
                    if g2 is not None:
                        env._prev_target_dist[aid] = float(np.linalg.norm(env.positions[aid] - g2))

        if app.socketio:
            app.socketio.emit("test_state", env.get_state_for_viz())
    except Exception:
        # Keep server alive even if env update fails.
        return


def main():
    if app.socketio is None:
        raise RuntimeError("SocketIO not initialized")
    app.socketio.run(flask_app, host="0.0.0.0", port=4000, allow_unsafe_werkzeug=True)


if __name__ == "__main__":
    main()
