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
from flask import jsonify, request, send_file

import app  # use module to access up-to-date SocketIO instance
from env import DroneSwarmEnv

from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.models import ModelCatalog
from ray.rllib.policy.policy import PolicySpec

from models.swarm_model import SwarmFlexModel

ModelCatalog.register_custom_model("SwarmFlexModel", SwarmFlexModel)

# Project root for worker data files
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROGRESS_PATH = os.path.join(_PROJECT_ROOT, "train_progress.json")
_WEIGHTS_PATH = os.path.join(_PROJECT_ROOT, "train_weights.pkl")
_STOP_PATH = os.path.join(_PROJECT_ROOT, "train_stop.flag")


class TrainingManager:
    """Manage RLlib training via subprocess and test simulations."""

    def __init__(self, num_agents: int = 8):
        self.num_agents = num_agents
        self._train_proc: subprocess.Popen | None = None
        self._poll_thread: threading.Thread | None = None
        self._train_running = threading.Event()
        self._lock = threading.Lock()
        self._last_train_stats: Dict[str, int | float] = {
            "episodes_total": 0,
            "timesteps_total": 0,
        }
        self._cached_weights: Dict | None = None  # for test snapshot
        self._cached_test_algo = None  # reused for snapshot/run to avoid slow config.build()
        self._test_algo_warmed = False
        self._test_paused = False
        self._test_abort_requested = False
        self._test_kill_requests: list[str] = []
        self._test_kill_lock = threading.Lock()
        self._warm_done_event = threading.Event()
        self._warm_done_event.set()  # initially "done" (no warm in progress)
        self._frozen_snapshot_weights: Dict | None = None  # locked when snapshot taken; used for runs/resets

    def _get_test_algo_config(self, max_steps: int = 2000):
        """Build PPO config for inference (snapshot/run). Same structure as training."""
        # Some RLlib versions use in-place mutating config methods that return None,
        # so avoid method-chaining and build step-by-step.
        config = PPOConfig()
        config.environment(
            env=DroneSwarmEnv,
            env_config={
                "num_agents": self.num_agents,
                "max_steps": max_steps,
                "max_neighbors": 50,
            },
            disable_env_checking=True,
        )
        # For test/inference, keep everything local and lightweight.
        # No remote rollout workers -> avoids Ray actor startup on each test run.
        config.rollouts(num_rollout_workers=0)
        config.framework("torch")
        config.api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        config.training(
            model={
                "custom_model": "SwarmFlexModel",
                "_disable_preprocessor_api": True,
            },
        )
        config.multi_agent(
            policies={"shared_policy": PolicySpec()},
            policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy",
        )
        return config

    def _borrow_test_algo(self, weights: Dict):
        """Take algo from cache for run; cache ref set to None until returned."""
        with self._lock:
            if self._cached_test_algo is not None:
                algo = self._cached_test_algo
                self._cached_test_algo = None
                algo.set_weights(weights)
                return algo
            print("[TEST] Building inference algo for run (cache was in use)...")
            algo = self._get_test_algo_config(max_steps=2000).build()
            algo.set_weights(weights)
            return algo

    def _return_test_algo(self, algo) -> None:
        """Return algo to cache after run finishes."""
        with self._lock:
            self._cached_test_algo = algo

    def warm_test_algo_if_needed(self) -> None:
        """Build and cache the test algo once in the background so test runs start fast."""
        with self._lock:
            if self._test_algo_warmed or not self.has_trained_weights():
                return
            self._test_algo_warmed = True

        def _worker():
            try:
                print("[TEST] Warming test PPO algo in background...")
                weights = self.snapshot_weights()
                if weights:
                    algo = self._borrow_test_algo(weights)
                    self._return_test_algo(algo)
                    print("[TEST] Test PPO algo warmed and cached.")
            except Exception as e:
                print(f"[TEST] warm_test_algo_if_needed error: {e!r}")
            finally:
                self._warm_done_event.set()

        self._warm_done_event.clear()
        threading.Thread(target=_worker, daemon=True).start()

    def _ensure_test_algo_ready(self) -> bool:
        """Ensure test algo is built and cached. Blocks if needed (first-time setup). Returns True if ready."""
        with self._lock:
            if self._cached_test_algo is not None:
                return True
        if not self.has_trained_weights():
            return False
        # Warm might be in progress; wait up to 120s for it
        if self._warm_done_event.wait(timeout=120.0):
            with self._lock:
                if self._cached_test_algo is not None:
                    return True
        # Cache still empty: build synchronously (first-time or warm failed)
        print("[TEST] Building test PPO algo (first-time setup, may take a minute)...")
        weights = self.snapshot_weights()
        if not weights:
            return False
        algo = self._borrow_test_algo(weights)
        self._return_test_algo(algo)
        print("[TEST] Test PPO algo built and cached.")
        return True

    def start_training(self):
        """Start training in a separate process so Ray can use full CPU."""
        if self._train_running.is_set():
            print("[TRAIN] start_training: already running")
            return

        # Remove stop flag from previous run
        if os.path.exists(_STOP_PATH):
            os.remove(_STOP_PATH)

        # Reset progress file so poll thread doesn't emit stale stats from previous run
        with open(_PROGRESS_PATH, "w") as f:
            json.dump({
                "status": "training",
                "episodes_total": 0,
                "timesteps_total": 0,
                "episode_reward_mean": 0.0,
                "iteration": 0,
                "device": "—",
            }, f)

        worker_script = os.path.join(_PROJECT_ROOT, "train_worker.py")
        env = os.environ.copy()
        env["SWARMCON_DATA_DIR"] = _PROJECT_ROOT
        env["SWARMCON_NUM_AGENTS"] = str(self.num_agents)

        print("[TRAIN] Spawning training subprocess (Ray runs in isolation)...")
        self._train_proc = subprocess.Popen(
            [sys.executable, worker_script],
            cwd=_PROJECT_ROOT,
            env=env,
            # Let worker print to same terminal for visibility
            stdout=None,
            stderr=None,
        )

        self._train_running.set()

        # Emit immediately
        if app.socketio is not None:
            app.socketio.emit(
                "train_status",
                {"status": "training", "episode_reward_mean": 0.0, "timesteps_total": 0, "episodes_total": 0, "device": "—"},
            )

        # Start poll thread to read progress and emit to UI
        self._poll_thread = threading.Thread(target=self._poll_progress, daemon=True)
        self._poll_thread.start()

    def stop_training(self):
        print("[TRAIN] stop_training: writing stop flag")
        self._train_running.clear()
        with open(_STOP_PATH, "w") as f:
            f.write("1")
        if self._train_proc and self._train_proc.poll() is None:
            self._train_proc.wait(timeout=10)


    def _poll_progress(self):
        while self._train_running.is_set() and self._train_proc and self._train_proc.poll() is None:
            try:
                if os.path.exists(_PROGRESS_PATH):
                    with open(_PROGRESS_PATH, "r") as f:
                        progress = json.load(f)
                    self._last_train_stats = {
                        "episodes_total": int(progress.get("episodes_total", 0)),
                        "timesteps_total": int(progress.get("timesteps_total", 0)),
                    }
                    if app.socketio is not None:
                        app.socketio.emit(
                            "train_status",
                            {
                                "status": progress.get("status", "training"),
                                "episode_reward_mean": float(progress.get("episode_reward_mean", 0)),
                                "timesteps_total": self._last_train_stats["timesteps_total"],
                                "episodes_total": self._last_train_stats["episodes_total"],
                                "device": progress.get("device", "—"),
                            },
                        )
            except Exception as e:
                print(f"[TRAIN] poll error: {e}")
            time.sleep(0.5)

        # Final emit with paused status
        if app.socketio is not None:
            mean_r = 0.0
            device = "—"
            try:
                if os.path.exists(_PROGRESS_PATH):
                    with open(_PROGRESS_PATH, "r") as f:
                        p = json.load(f)
                    mean_r = float(p.get("episode_reward_mean", 0))
                    device = p.get("device", "—")
            except Exception:
                pass
            app.socketio.emit(
                "train_status",
                {
                    "status": "paused",
                    "episode_reward_mean": mean_r,
                    "timesteps_total": self._last_train_stats.get("timesteps_total", 0),
                    "episodes_total": self._last_train_stats.get("episodes_total", 0),
                    "device": device,
                },
            )

    def snapshot_weights(self) -> Dict:
        """Return weights from the training worker (last saved checkpoint)."""
        if os.path.exists(_WEIGHTS_PATH):
            with open(_WEIGHTS_PATH, "rb") as f:
                return pickle.load(f)
        return {}

    def get_last_train_stats(self) -> Dict[str, int | float]:
        """Return latest known training stats from progress file."""
        try:
            if os.path.exists(_PROGRESS_PATH):
                with open(_PROGRESS_PATH, "r") as f:
                    p = json.load(f)
                return {
                    "episodes_total": int(p.get("episodes_total", 0)),
                    "timesteps_total": int(p.get("timesteps_total", 0)),
                }
        except Exception:
            pass
        return dict(self._last_train_stats)

    def has_trained_weights(self) -> bool:
        """True if we have weights from at least one training iteration."""
        return os.path.exists(_WEIGHTS_PATH)

    def invalidate_test_algo_cache(self) -> None:
        """Clear cached test algo so next snapshot/run uses fresh weights."""
        with self._lock:
            self._cached_test_algo = None
            self._test_algo_warmed = False
            self._frozen_snapshot_weights = None


manager = TrainingManager()
# Create the Flask app and initialise SocketIO on the app module.
flask_app = app.create_app()


@flask_app.route("/")
def index():
    # Served as static file from the Flask app's configured static folder.
    return flask_app.send_static_file("index.html")


@flask_app.route("/train/start", methods=["POST"])
def start_train_route():
    manager.start_training()
    return jsonify({"status": "training_started"})


@flask_app.route("/train/stop", methods=["POST"])
def stop_train_route():
    manager.stop_training()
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
        return jsonify({
            "status": "ok",
            "message": "Model imported. You can continue training or run simulations.",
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
    num_steps = int(data.get("steps", 2000))
    num_agents = int(data.get("num_agents", manager.num_agents))
    base_lifetime_sec = float(data.get("base_lifetime_sec", 600.0))
    initial_positions = data.get("positions")  # optional: { "drone_0": [x,y], ... }
    print(f"[TEST] /test/run called with num_steps={num_steps}, num_agents={num_agents}, base_lifetime_sec={base_lifetime_sec}, has_positions={bool(initial_positions)}")

    # Require that training has produced weights at least once.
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

    if not manager._ensure_test_algo_ready():
        return (
            jsonify({"status": "error", "message": "Failed to load policy."}),
            500,
        )
    weights = manager._frozen_snapshot_weights or manager.snapshot_weights()
    if not manager._frozen_snapshot_weights:
        manager._frozen_snapshot_weights = weights
    origin_stats = manager.get_last_train_stats()
    algo = manager._borrow_test_algo(weights)

    manager._test_paused = False
    manager._test_abort_requested = False
    with manager._test_kill_lock:
        manager._test_kill_requests.clear()

    # Run the test simulation in a SocketIO background task so that emits from
    # the simulation loop are wired correctly with the async server.
    if app.socketio is not None:
        print("[TEST] /test/run: launching _run_test_simulation via SocketIO background task")
        app.socketio.start_background_task(
            _run_test_simulation,
            algo,
            num_steps,
            num_agents,
            origin_stats,
            initial_positions,
            base_lifetime_sec,
        )
    else:
        print("[TEST] /test/run: launching _run_test_simulation via threading.Thread")
        thread = threading.Thread(
            target=_run_test_simulation,
            args=(algo, num_steps, num_agents, origin_stats, initial_positions, base_lifetime_sec),
            daemon=True,
        )
        thread.start()

    # Inform clients about which training iteration this snapshot came from
    if app.socketio is not None:
        app.socketio.emit(
            "test_start",
            {
                "episodes_total": origin_stats.get("episodes_total", 0),
                "timesteps_total": origin_stats.get("timesteps_total", 0),
            },
        )

    return jsonify({"status": "test_started"})


def _run_test_simulation(
    algo,
    num_steps: int,
    num_agents: int,
    origin_stats: Dict[str, int | float],
    initial_positions: Dict[str, list] | None = None,
    base_lifetime_sec: float = 600.0,
):
    """Run test env with given algo and emit state each step over SocketIO."""
    print(
        f"[TEST] _run_test_simulation: starting, num_steps={num_steps}, num_agents={num_agents}, "
        f"origin_stats={origin_stats}, has_initial_positions={bool(initial_positions)}"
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
            # When paused: emit state and sleep until resumed
            while manager._test_paused and not manager._test_abort_requested:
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
                if app.socketio is not None:
                    app.socketio.emit("test_state", state)
                if num_active == 0:
                    break
                time.sleep(0.05)
            if manager._test_paused and num_active == 0:
                break

            actions = {}
            for aid, a_obs in obs.items():
                policy_id = "shared_policy"
                action, _, _ = algo.get_policy(policy_id).compute_single_action(
                    a_obs, explore=False
                )
                actions[aid] = action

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

            time.sleep(0.004)  # ~250 steps/sec for faster playback

        # Notify clients that test simulation has finished
        if app.socketio is not None:
            print(f"[TEST] _run_test_simulation: emitting test_done (aborted={aborted})")
            app.socketio.emit("test_done", {"done": True, "aborted": aborted})
    except Exception as e:
        print(f"[TEST ERROR] _run_test_simulation raised: {e!r}")
        traceback.print_exc()
    finally:
        manager._return_test_algo(algo)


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


def main():
    # SocketIO instance is attached to the app module after create_app().
    if app.socketio is None:
        raise RuntimeError("SocketIO not initialized")

    # Run on localhost:4000
    app.socketio.run(flask_app, host="0.0.0.0", port=4000)


if __name__ == "__main__":
    main()

