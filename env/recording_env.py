"""Wrapper to record one training episode for replay in the UI."""

import json
import os

import numpy as np

from env.swarm_env import DroneSwarmEnv


def _json_serializable(obj):
    """Convert numpy types to native Python for JSON serialization."""
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_serializable(v) for v in obj]
    return obj


def _add_reward_metrics(state: dict, step_reward_mean: float, sim_reward_mean: float, cumulative_total_mean: float) -> None:
    """Add reward metrics to state for UI status bar."""
    state["step_reward_mean"] = step_reward_mean
    state["sim_reward_mean"] = sim_reward_mean
    state["cumulative_total_mean"] = cumulative_total_mean


def _data_dir() -> str:
    return os.environ.get("SWARMCON_DATA_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


RECORD_FLAG = "record_episode.flag"
RECORD_CLAIM = "record_episode.claim"
RECORD_TRACE = "recorded_episode.jsonl"


class RecordingDroneSwarmEnv(DroneSwarmEnv):
    """
    Wraps DroneSwarmEnv to record one episode when record_episode.flag exists.
    Used by RLlib training so we can replay the exact episode in the UI.
    """

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        self._recording = False
        self._trace_path = os.path.join(_data_dir(), RECORD_TRACE)
        self._reward_sum = 0.0
        self._reward_steps = 0

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        data_dir = _data_dir()
        flag_path = os.path.join(data_dir, RECORD_FLAG)
        claim_path = os.path.join(data_dir, RECORD_CLAIM)
        if os.path.exists(flag_path) and not self._recording:
            try:
                with open(claim_path, "x") as _:
                    pass
                self._recording = True
                self._reward_sum = 0.0
                self._reward_steps = 0
                if os.path.exists(self._trace_path):
                    os.remove(self._trace_path)
            except FileExistsError:
                pass
        if self._recording:
            state = _json_serializable(self.get_state_for_viz())
            _add_reward_metrics(state, 0.0, 0.0, 0.0)
            with open(self._trace_path, "a") as f:
                f.write(json.dumps(state) + "\n")
        return obs, info

    def step(self, action_dict):
        obs, rewards, terminateds, truncateds, infos = super().step(action_dict)
        if self._recording:
            state = _json_serializable(self.get_state_for_viz())
            alive = [aid for aid in self.agents if self.lifetimes.get(aid, 0.0) > 0.0]
            step_mean = (
                sum(rewards.get(aid, 0.0) for aid in alive) / len(alive)
                if alive
                else sum(rewards.values()) / len(rewards) if rewards else 0.0
            )
            self._reward_sum += step_mean
            self._reward_steps += 1
            sim_mean = self._reward_sum / self._reward_steps
            cum = state.get("cumulative_total") or {}
            cum_mean = sum(cum.values()) / len(cum) if cum else 0.0
            _add_reward_metrics(state, round(step_mean, 4), round(sim_mean, 4), round(cum_mean, 1))
            with open(self._trace_path, "a") as f:
                f.write(json.dumps(state) + "\n")
            if terminateds.get("__all__", False):
                with open(self._trace_path, "a") as f:
                    f.write(json.dumps({"done": True}) + "\n")
                self._recording = False
                try:
                    os.remove(os.path.join(_data_dir(), RECORD_FLAG))
                    os.remove(os.path.join(_data_dir(), RECORD_CLAIM))
                except OSError:
                    pass
        return obs, rewards, terminateds, truncateds, infos
