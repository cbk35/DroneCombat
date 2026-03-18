"""Flask + SocketIO server for the dogfight drone simulation."""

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

import app
from env.dogfight_env import DogfightEnv, BORDER_MARGIN, FIELD_SIZE, TIMESTEP_SEC

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROGRESS_PATH = os.path.join(_PROJECT_ROOT, "train_progress.json")
_WEIGHTS_PATH = os.path.join(_PROJECT_ROOT, "train_weights.pkl")
_BEST_WEIGHTS_PATH = os.path.join(_PROJECT_ROOT, "train_weights_best.pkl")
_STOP_PATH = os.path.join(_PROJECT_ROOT, "train_stop.flag")
_CANCELED_FLAG_PATH = os.path.join(_PROJECT_ROOT, "train_canceled.flag")
_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "train_config.json")

_training_log_history = []
_training_log_last_iter = -1
MAX_TRAINING_LOG_HISTORY = 100


def _remove_weights_on_exit():
    if os.path.exists(_WEIGHTS_PATH):
        try:
            os.remove(_WEIGHTS_PATH)
        except Exception:
            pass


atexit.register(_remove_weights_on_exit)


class TrainingManager:
    def __init__(self, team_size: int = 5):
        try:
            if os.path.exists(_CONFIG_PATH):
                with open(_CONFIG_PATH, "r") as f:
                    cfg = json.load(f)
                self.team_size = max(2, min(20, int(cfg.get("team_size", team_size))))
            else:
                self.team_size = team_size
        except Exception:
            self.team_size = team_size
        self._train_proc: subprocess.Popen | None = None
        self._poll_thread: threading.Thread | None = None
        self._train_running = threading.Event()
        self._lock = threading.Lock()
        self._last_train_stats: Dict = {"episodes_total": 0, "timesteps_total": 0}
        self._test_paused = False
        self._test_abort_requested = False
        self._test_kill_requests: list[str] = []
        self._test_kill_lock = threading.Lock()
        self._test_speed: float = 1.0
        self._test_speed_lock = threading.Lock()
        self._train_started_at: float | None = None
        self._train_canceled: bool = False

    def _load_config(self) -> dict:
        defaults = {"train_mode": "rllib", "team_size": 5, "max_steps": 500}
        try:
            if os.path.exists(_CONFIG_PATH):
                with open(_CONFIG_PATH, "r") as f:
                    defaults.update(json.load(f))
        except Exception:
            pass
        return defaults

    def _save_config(self, cfg: dict):
        with open(_CONFIG_PATH, "w") as f:
            json.dump(cfg, f)

    def get_train_config(self) -> dict:
        cfg = self._load_config()
        return {
            "train_mode": "rllib",
            "team_size": int(cfg.get("team_size", 5)),
            "max_steps": int(cfg.get("max_steps", 500)),
        }

    def set_train_config(self, team_size=None, max_steps=None):
        cfg = self._load_config()
        if team_size is not None:
            cfg["team_size"] = max(2, min(20, int(team_size)))
            self.team_size = cfg["team_size"]
        if max_steps is not None:
            cfg["max_steps"] = max(50, min(10000, int(max_steps)))
        self._save_config(cfg)

    def start_training(self):
        if self._train_running.is_set():
            return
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
            for path in [_WEIGHTS_PATH, _BEST_WEIGHTS_PATH]:
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass
        with open(_STOP_PATH, "w") as f:
            f.write("1")
        if self._train_proc and self._train_proc.poll() is None:
            try:
                self._train_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._train_proc.kill()
                self._train_proc.wait(timeout=5)
        self._train_proc = None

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
                }
        except Exception:
            pass
        return dict(self._last_train_stats)


manager = TrainingManager()
flask_app = app.create_app()


@flask_app.route("/")
def index():
    return flask_app.send_static_file("index.html")


@flask_app.route("/train/config", methods=["GET", "POST"])
def train_config_route():
    if request.method == "GET":
        cfg = manager.get_train_config()
        return jsonify(cfg)
    data = request.json or {}
    manager.set_train_config(
        team_size=data.get("team_size"),
        max_steps=data.get("max_steps"),
    )
    return jsonify({"status": "ok", **manager.get_train_config()})


@flask_app.route("/train/start", methods=["POST"])
def start_train_route():
    data = request.json or {}
    manager.set_train_config(
        team_size=data.get("team_size"),
        max_steps=data.get("max_steps"),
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
    if not manager.has_trained_weights():
        return jsonify({"status": "error", "message": "No trained weights yet."}), 400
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
    num_steps = int(data.get("steps", 1000))
    base_lifetime = float(data.get("base_lifetime_sec", 1200))
    use_best = bool(data.get("use_best_weights", False))
    with manager._test_speed_lock:
        manager._test_speed = max(0.25, min(32, float(data.get("speed", 1.0))))

    if use_best and not manager.has_best_weights():
        return jsonify({"status": "error", "message": "No best weights."}), 400
    if not use_best and not manager.has_trained_weights():
        return jsonify({"status": "error", "message": "No trained weights."}), 400

    weights = manager.snapshot_best_weights() if use_best else manager.snapshot_weights()
    if not weights:
        return jsonify({"status": "error", "message": "No weights."}), 400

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
    if app.socketio is not None:
        app.socketio.start_background_task(
            _run_test_simulation, weights, num_steps, env_cfg,
            origin_stats)
        app.socketio.emit("test_start", {
            "episodes_total": origin_stats.get("episodes_total", 0),
            "timesteps_total": origin_stats.get("timesteps_total", 0),
        })
    return jsonify({"status": "test_started"})


def _run_test_simulation(weights, num_steps, env_cfg, origin_stats):
    from models.dogfight_inference import StandaloneDogfightPolicy
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        policy = StandaloneDogfightPolicy(weights, device=device)
        env = DogfightEnv(env_cfg)
        obs, _ = env.reset()

        aborted = False
        for step in range(num_steps):
            if manager._test_abort_requested:
                aborted = True
                break

            with manager._test_kill_lock:
                kills = list(manager._test_kill_requests)
                manager._test_kill_requests.clear()
            for kid in kills:
                if kid in env.lifetimes:
                    env.lifetimes[kid] = 0.0

            while manager._test_paused and not manager._test_abort_requested:
                with manager._test_kill_lock:
                    kills = list(manager._test_kill_requests)
                    manager._test_kill_requests.clear()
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

            actions = {}
            for aid, a_obs in obs.items():
                if not env._is_alive(aid):
                    actions[aid] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                else:
                    actions[aid] = policy.act(a_obs)

            obs, rewards, terminateds, _, _ = env.step(actions)
            state = env.get_state_for_viz()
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
            app.socketio.emit("test_done", {"done": True, "aborted": aborted})
    except Exception as e:
        print(f"[TEST ERROR] {e!r}")
        traceback.print_exc()
        if app.socketio:
            app.socketio.emit("test_done", {"done": True, "aborted": True})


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


def main():
    if app.socketio is None:
        raise RuntimeError("SocketIO not initialized")
    app.socketio.run(flask_app, host="0.0.0.0", port=4000, allow_unsafe_werkzeug=True)


if __name__ == "__main__":
    main()
