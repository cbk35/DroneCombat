"""Wrapper that records one episode to JSONL for UI replay."""

import json
import os

from env.dogfight_env import DogfightEnv


class RecordingDogfightEnv(DogfightEnv):
    """Thin wrapper: identical to DogfightEnv but can record one episode."""

    def __init__(self, config=None):
        super().__init__(config)
        data_dir = os.environ.get("SWARMCON_DATA_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self._flag_path = os.path.join(data_dir, "record_episode.flag")
        self._trace_path = os.path.join(data_dir, "recorded_episode.jsonl")
        self._recording = False
        self._trace_file = None

    def reset(self, *, seed=None, options=None):
        if self._trace_file:
            try:
                self._trace_file.write(json.dumps({"done": True}) + "\n")
                self._trace_file.close()
            except Exception:
                pass
            self._trace_file = None
            self._recording = False

        obs, info = super().reset(seed=seed, options=options)

        if os.path.exists(self._flag_path):
            try:
                self._trace_file = open(self._trace_path, "w")
                self._recording = True
                state = self.get_state_for_viz()
                self._trace_file.write(json.dumps(state) + "\n")
                self._trace_file.flush()
            except Exception:
                self._recording = False

        return obs, info

    def step(self, action_dict):
        obs, rewards, terminateds, truncateds, infos = super().step(action_dict)

        if self._recording and self._trace_file:
            state = self.get_state_for_viz()
            self._trace_file.write(json.dumps(state) + "\n")
            self._trace_file.flush()

            if terminateds.get("__all__", False):
                self._trace_file.write(json.dumps({"done": True}) + "\n")
                self._trace_file.close()
                self._trace_file = None
                self._recording = False
                try:
                    os.remove(self._flag_path)
                except OSError:
                    pass

        return obs, rewards, terminateds, truncateds, infos
