"""Drone dogfight environment: two teams with typed drones in symmetric combat."""

import gymnasium as gym
import numpy as np
from ray.rllib.env.multi_agent_env import MultiAgentEnv

FIELD_SIZE = 500.0
COMM_RANGE = 100.0
CAMERA_RANGE = 100.0
MAX_SPEED = 20.0
TIMESTEP_SEC = 1.0
MAX_ACCEL = 2.0

BASE_LIFETIME_SEC = 1200.0
ENERGY_COEF_SQ = 0.005
ENERGY_COEF_LIN = -0.05

DRONE_SIZE = 1.0
COLLISION_RADIUS = DRONE_SIZE * 1.5

MAX_AMMO = 30
HIT_BASE_PROB = 0.9

MAX_TEAM_SIZE = 20
MAX_FRIENDLY_SLOTS = MAX_TEAM_SIZE - 1
MAX_ENEMY_SLOTS = MAX_TEAM_SIZE

BORDER_MARGIN = FIELD_SIZE * 0.10

DRONE_TYPES = ("cargo", "armed", "interceptor", "armed_interceptor")
DTYPE_TO_INT = {t: i for i, t in enumerate(DRONE_TYPES)}
NUM_DRONE_TYPES = len(DRONE_TYPES)

def _can_fire(dtype: str) -> bool:
    return dtype in ("armed", "armed_interceptor")

def _can_ram(dtype: str) -> bool:
    return dtype in ("interceptor", "armed_interceptor")

OWN_DIM = 16
FRIENDLY_DIM = 6
ENEMY_DIM = 7


def _dist(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p2 - p1))


def _normalize_angle(a: float) -> float:
    while a > np.pi:
        a -= 2 * np.pi
    while a < -np.pi:
        a += 2 * np.pi
    return float(a)


def _type_one_hot(dtype: str) -> list[float]:
    idx = DTYPE_TO_INT.get(dtype, 0)
    return [1.0 if i == idx else 0.0 for i in range(NUM_DRONE_TYPES)]


class DogfightEnv(MultiAgentEnv):
    """
    Two-team drone dogfight with typed drones.

    Drone types:
      cargo            – no weapons, no ramming, survives & dodges
      armed            – guns, no ramming
      interceptor      – ramming only, no guns
      armed_interceptor – guns + ramming

    Ramming outcomes (interceptor/armed_interceptor initiates):
      vs non-interceptor:  80% target dies, 10% attacker dies, 10% nothing
      vs interceptor-type: 40% target dies, 40% both die, 10% attacker dies, 10% nothing

    Master succession: when master dies, smallest alive ID on that team becomes master.
    Game ends when all drones on a team are dead.
    """

    REWARD_KILL = 10.0
    REWARD_KILL_MASTER = 50.0
    REWARD_TEAM_WIN = 20.0
    REWARD_DEATH = -10.0
    REWARD_MASTER_DEATH = -20.0
    REWARD_STEP_ALIVE = 0.05
    REWARD_CONNECTED = 0.02
    REWARD_BORDER_MAX = -5.0
    REWARD_WASTED_SHOT = -0.2

    def __init__(self, config: dict | None = None):
        super().__init__()
        config = config or {}
        self.max_steps = int(config.get("max_steps", 500))
        self.field_size = config.get("field_size", FIELD_SIZE)
        self.comm_range = config.get("comm_range", COMM_RANGE)
        self.camera_range = config.get("camera_range", CAMERA_RANGE)
        self.max_speed = config.get("max_speed", MAX_SPEED)
        self.base_lifetime_sec = float(config.get("base_lifetime_sec", BASE_LIFETIME_SEC))
        self.reward_scale = float(config.get("reward_scale", 1.0))

        # If randomize_composition=True, we keep the same agent IDs/counts
        # but randomize each drone's TYPE on every reset().
        self._randomize_composition = bool(config.get("randomize_composition", False))
        type_probs = config.get("randomize_type_probs", None)
        if type_probs is None:
            self._randomize_type_probs = np.ones((NUM_DRONE_TYPES,), dtype=np.float32) / NUM_DRONE_TYPES
        else:
            p = np.array(type_probs, dtype=np.float32)
            if p.shape != (NUM_DRONE_TYPES,):
                raise ValueError(f"randomize_type_probs must have length {NUM_DRONE_TYPES}")
            s = float(p.sum())
            self._randomize_type_probs = (p / s) if s > 0 else np.ones((NUM_DRONE_TYPES,), dtype=np.float32) / NUM_DRONE_TYPES

        comp = config.get("composition", {})
        blue_comp = comp.get("blue", {})
        red_comp = comp.get("red", {})

        default_ts = int(config.get("team_size", 5))
        has_team_size_key = "team_size" in config

        if comp and not self._randomize_composition and not has_team_size_key:
            # Simulation mode: derive team size from provided composition totals.
            blue_total = max(2, min(MAX_TEAM_SIZE, sum(int(blue_comp.get(t, 0)) for t in DRONE_TYPES)))
            red_total = max(2, min(MAX_TEAM_SIZE, sum(int(red_comp.get(t, 0)) for t in DRONE_TYPES)))
            self.team_size = max(blue_total, red_total)
        else:
            self.team_size = max(2, min(MAX_TEAM_SIZE, default_ts))

        # Fixed IDs for RLlib stability.
        self.blue_ids = [f"blue_{i}" for i in range(self.team_size)]
        self.red_ids = [f"red_{i}" for i in range(self.team_size)]

        self.drone_types: dict[str, str] = {}

        # Store fixed composition counts for simulation mode.
        self._fixed_blue_composition = None
        self._fixed_red_composition = None
        if comp and not self._randomize_composition:
            self._fixed_blue_composition = {
                "cargo": int(blue_comp.get("cargo", 0)),
                "armed": int(blue_comp.get("armed", 0)),
                "interceptor": int(blue_comp.get("interceptor", 0)),
                "armed_interceptor": int(blue_comp.get("armed_interceptor", 0)),
            }
            self._fixed_red_composition = {
                "cargo": int(red_comp.get("cargo", 0)),
                "armed": int(red_comp.get("armed", 0)),
                "interceptor": int(red_comp.get("interceptor", 0)),
                "armed_interceptor": int(red_comp.get("armed_interceptor", 0)),
            }

        self.blue_master = self.blue_ids[0]
        self.red_master = self.red_ids[0]

        self.possible_agents = self.blue_ids + self.red_ids
        self.agents = self.possible_agents.copy()

        self._obs_space = gym.spaces.Dict({
            "own": gym.spaces.Box(-1.0, 1.0, (OWN_DIM,), np.float32),
            "friendlies": gym.spaces.Box(-1.0, 1.0, (MAX_FRIENDLY_SLOTS, FRIENDLY_DIM), np.float32),
            "friendly_mask": gym.spaces.Box(0.0, 1.0, (MAX_FRIENDLY_SLOTS,), np.float32),
            "enemies": gym.spaces.Box(-1.0, 1.0, (MAX_ENEMY_SLOTS, ENEMY_DIM), np.float32),
            "enemy_mask": gym.spaces.Box(0.0, 1.0, (MAX_ENEMY_SLOTS,), np.float32),
        })
        self._act_space = gym.spaces.Box(
            low=np.array([0.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        )

        self.observation_space = self._obs_space
        self.action_space = self._act_space
        self.observation_spaces = {a: self._obs_space for a in self.possible_agents}
        self.action_spaces = {a: self._act_space for a in self.possible_agents}

        self.positions: dict[str, np.ndarray] = {}
        self.velocities: dict[str, np.ndarray] = {}
        self.lifetimes: dict[str, float] = {}
        self.ammo: dict[str, int] = {}
        self.fire_authorized: dict[str, bool] = {}
        self.known_enemies: dict[str, dict[str, np.ndarray]] = {}
        self._step_count = 0
        self._last_heading: dict[str, float] = {}
        self._game_over = False
        self._winner: str | None = None

        self._cumulative_kills: dict[str, int] = {}
        self._cumulative_deaths: dict[str, int] = {}
        self._cumulative_reward: dict[str, float] = {}
        self._distance_traveled: dict[str, float] = {}
        self._shots_fired: dict[str, int] = {}
        self._shots_hit: dict[str, int] = {}
        self._step_events: list[dict] = []

    def _team_of(self, aid: str) -> str:
        return "blue" if aid.startswith("blue") else "red"

    def _teammates(self, aid: str) -> list[str]:
        return self.blue_ids if self._team_of(aid) == "blue" else self.red_ids

    def _enemies_of(self, aid: str) -> list[str]:
        return self.red_ids if self._team_of(aid) == "blue" else self.blue_ids

    def _master_of(self, aid: str) -> str:
        return self.blue_master if self._team_of(aid) == "blue" else self.red_master

    def _is_master(self, aid: str) -> bool:
        return aid == self.blue_master or aid == self.red_master

    def _is_alive(self, aid: str) -> bool:
        return self.lifetimes.get(aid, 0.0) > 0.0

    def _promote_master(self, team: str):
        """Promote smallest-ID alive drone to master for the given team."""
        ids = self.blue_ids if team == "blue" else self.red_ids
        for aid in ids:
            if self._is_alive(aid):
                if team == "blue":
                    self.blue_master = aid
                else:
                    self.red_master = aid
                return
        if team == "blue":
            self.blue_master = ""
        else:
            self.red_master = ""

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self._step_count = 0
        self._game_over = False
        self._winner = None
        self._step_events = []
        rng = np.random.default_rng(seed)

        self.blue_master = self.blue_ids[0] if self.blue_ids else ""
        self.red_master = self.red_ids[0] if self.red_ids else ""

        def _normalize_counts(counts: dict[str, int]) -> dict[str, int]:
            out = {t: int(counts.get(t, 0)) for t in DRONE_TYPES}
            total = sum(out.values())
            if total < self.team_size:
                out["armed"] += (self.team_size - total)
            elif total > self.team_size:
                overflow = total - self.team_size
                # Reduce from types other than armed first.
                for t in ["cargo", "interceptor", "armed_interceptor", "armed"]:
                    dec = min(out[t], overflow)
                    out[t] -= dec
                    overflow -= dec
                    if overflow <= 0:
                        break
            return out

        # Assign per-drone TYPE for this episode while keeping IDs stable.
        self.drone_types = {}
        if self._randomize_composition:
            blue_counts = rng.multinomial(self.team_size, self._randomize_type_probs)
            red_counts = rng.multinomial(self.team_size, self._randomize_type_probs)
            blue_counts = {t: int(c) for t, c in zip(DRONE_TYPES, blue_counts.tolist())}
            red_counts = {t: int(c) for t, c in zip(DRONE_TYPES, red_counts.tolist())}
        else:
            blue_counts = self._fixed_blue_composition or {"cargo": 0, "armed": self.team_size, "interceptor": 0, "armed_interceptor": 0}
            red_counts = self._fixed_red_composition or {"cargo": 0, "armed": self.team_size, "interceptor": 0, "armed_interceptor": 0}
            blue_counts = _normalize_counts(blue_counts)
            red_counts = _normalize_counts(red_counts)

        def _assign(team_ids: list[str], counts: dict[str, int]):
            idx = 0
            for t in DRONE_TYPES:
                for _ in range(counts.get(t, 0)):
                    if idx >= len(team_ids):
                        break
                    self.drone_types[team_ids[idx]] = t
                    idx += 1
            # Fill any leftovers (shouldn't happen after normalization, but keep safe).
            while idx < len(team_ids):
                self.drone_types[team_ids[idx]] = "armed"
                idx += 1

        _assign(self.blue_ids, blue_counts)
        _assign(self.red_ids, red_counts)

        for aid in self.possible_agents:
            team = self._team_of(aid)
            dtype = self.drone_types[aid]
            if team == "blue":
                x = rng.uniform(20, 180)
            else:
                x = rng.uniform(320, 480)
            y = rng.uniform(50, 450)
            self.positions[aid] = np.array([x, y], dtype=np.float32)
            self.velocities[aid] = np.zeros(2, dtype=np.float32)
            self.lifetimes[aid] = self.base_lifetime_sec
            self.ammo[aid] = MAX_AMMO if _can_fire(dtype) else 0
            self.fire_authorized[aid] = True
            self.known_enemies[aid] = {}
            self._last_heading[aid] = 0.0 if team == "blue" else np.pi

        self._cumulative_kills = {a: 0 for a in self.possible_agents}
        self._cumulative_deaths = {a: 0 for a in self.possible_agents}
        self._cumulative_reward = {a: 0.0 for a in self.possible_agents}
        self._distance_traveled = {a: 0.0 for a in self.possible_agents}
        self._shots_fired = {a: 0 for a in self.possible_agents}
        self._shots_hit = {a: 0 for a in self.possible_agents}

        return self._get_obs(), {}

    def step(self, action_dict: dict):
        self._step_count += 1
        self._step_events = []
        rewards = {a: 0.0 for a in self.possible_agents}

        # --- Determine who is firing (they must stop to aim) ---
        firing_this_step: set[str] = set()
        for aid, action in action_dict.items():
            if not self._is_alive(aid):
                continue
            if not _can_fire(self.drone_types[aid]):
                continue
            fire_decision = float(action[2]) if len(action) > 2 else 0.0
            if fire_decision > 0.5 and self.ammo.get(aid, 0) > 0:
                firing_this_step.add(aid)

        # --- Movement (firing drones stop to aim) ---
        MAX_TURN_RAD = np.pi / 2
        STOPPED_THRESHOLD = 0.01
        for aid, action in action_dict.items():
            if not self._is_alive(aid):
                continue
            if aid in firing_this_step:
                self.velocities[aid] = np.zeros(2, dtype=np.float32)
                continue
            speed_norm = float(np.clip(action[0], 0.0, 1.0))
            heading_norm = float(np.clip(action[1], -1.0, 1.0))
            if not (np.isfinite(speed_norm) and np.isfinite(heading_norm)):
                speed_norm, heading_norm = 0.0, 0.0
            desired_speed = speed_norm * self.max_speed

            v = self.velocities.get(aid, np.zeros(2, dtype=np.float32))
            vnorm = float(np.linalg.norm(v))
            if vnorm > STOPPED_THRESHOLD:
                cur_heading = float(np.arctan2(v[1], v[0]))
                self._last_heading[aid] = cur_heading
            else:
                cur_heading = self._last_heading.get(aid, 0.0)

            delta = heading_norm * MAX_TURN_RAD
            new_heading = _normalize_angle(cur_heading + delta)
            max_dv = MAX_ACCEL * TIMESTEP_SEC
            new_speed = np.clip(vnorm + np.clip(desired_speed - vnorm, -max_dv, max_dv), 0.0, self.max_speed)
            self.velocities[aid] = np.array([
                new_speed * np.cos(new_heading),
                new_speed * np.sin(new_heading),
            ], dtype=np.float32)
            self._last_heading[aid] = new_heading

        for aid in self.possible_agents:
            if not self._is_alive(aid):
                self.velocities[aid] = np.zeros(2, dtype=np.float32)
                continue
            old_pos = self.positions[aid].copy()
            new_pos = old_pos + self.velocities[aid] * TIMESTEP_SEC
            new_pos = np.clip(new_pos, 0.0, self.field_size)
            self.positions[aid] = new_pos
            self._distance_traveled[aid] += _dist(old_pos, new_pos)

            speed = float(np.linalg.norm(self.velocities[aid]))
            drain = ENERGY_COEF_SQ * speed * speed + ENERGY_COEF_LIN * speed + 1.0
            self.lifetimes[aid] -= max(0.1, drain)

        # --- Camera detection (360 deg, CAMERA_RANGE) ---
        for aid in self.possible_agents:
            if not self._is_alive(aid):
                continue
            pos = self.positions[aid]
            for eid in self._enemies_of(aid):
                if not self._is_alive(eid):
                    continue
                if _dist(pos, self.positions[eid]) <= self.camera_range:
                    self.known_enemies[aid][eid] = self.positions[eid].copy()

        # --- Friendly connectivity and intel sharing ---
        connected_components = self._compute_team_components()
        for aid in self.possible_agents:
            if not self._is_alive(aid):
                continue
            master = self._master_of(aid)
            if not master or not self._is_alive(master):
                self.fire_authorized[aid] = False
                continue
            comp = connected_components.get(aid)
            master_comp = connected_components.get(master)
            if comp is not None and comp == master_comp:
                self.fire_authorized[aid] = True

        comp_members: dict[int, list[str]] = {}
        for aid, comp_id in connected_components.items():
            if not self._is_alive(aid):
                continue
            comp_members.setdefault(comp_id, []).append(aid)
        for members in comp_members.values():
            merged: dict[str, np.ndarray] = {}
            for m in members:
                for eid, epos in self.known_enemies.get(m, {}).items():
                    merged[eid] = epos.copy()
            for m in members:
                self.known_enemies[m].update(merged)

        # --- Firing (only armed / armed_interceptor) ---
        kill_set: set[str] = set()
        for aid in self.possible_agents:
            if not self._is_alive(aid):
                continue
            if not _can_fire(self.drone_types[aid]):
                continue
            action = action_dict.get(aid)
            if action is None:
                continue
            fire_decision = float(action[2]) if len(action) > 2 else 0.0
            if fire_decision <= 0.5:
                continue
            if self.ammo[aid] <= 0:
                continue
            if not self.fire_authorized[aid]:
                rewards[aid] += -0.5 * self.reward_scale
                continue

            pos = self.positions[aid]
            visible = []
            for eid in self._enemies_of(aid):
                if not self._is_alive(eid) or eid in kill_set:
                    continue
                d = _dist(pos, self.positions[eid])
                if d <= self.camera_range:
                    visible.append((eid, d))

            if not visible:
                self.ammo[aid] -= 1
                self._shots_fired[aid] += 1
                rewards[aid] += self.REWARD_WASTED_SHOT * self.reward_scale
                self.fire_authorized[aid] = False
                continue

            visible.sort(key=lambda x: x[1])
            target_id, target_dist = visible[0]
            self.ammo[aid] -= 1
            self._shots_fired[aid] += 1
            self.fire_authorized[aid] = False

            target_speed = float(np.linalg.norm(self.velocities.get(target_id, np.zeros(2))))
            hit_prob = HIT_BASE_PROB * max(0.0, 1.0 - target_speed / self.max_speed)

            self._step_events.append({
                "type": "fire", "from": aid, "to": target_id,
                "hit_prob": round(hit_prob, 2),
            })

            if np.random.random() < hit_prob:
                kill_set.add(target_id)
                self._shots_hit[aid] += 1
                self._step_events.append({"type": "kill", "killer": aid, "victim": target_id, "method": "gun"})

        # --- Ramming (only interceptor / armed_interceptor can initiate) ---
        processed_pairs: set[tuple[str, str]] = set()
        for aid in self.possible_agents:
            if not self._is_alive(aid) or aid in kill_set:
                continue
            if not _can_ram(self.drone_types[aid]):
                continue
            for eid in self._enemies_of(aid):
                if not self._is_alive(eid) or eid in kill_set:
                    continue
                pair = (min(aid, eid), max(aid, eid))
                if pair in processed_pairs:
                    continue
                processed_pairs.add(pair)
                if _dist(self.positions[aid], self.positions[eid]) > COLLISION_RADIUS:
                    continue

                attacker = aid
                target = eid
                target_is_interceptor = _can_ram(self.drone_types[target])

                roll = np.random.random()
                if target_is_interceptor:
                    if roll < 0.40:
                        kill_set.add(target)
                        self._step_events.append({"type": "kill", "killer": attacker, "victim": target, "method": "ram"})
                    elif roll < 0.80:
                        kill_set.add(target)
                        kill_set.add(attacker)
                        self._step_events.append({"type": "kill", "killer": attacker, "victim": target, "method": "ram"})
                        self._step_events.append({"type": "kill", "killer": target, "victim": attacker, "method": "ram"})
                    elif roll < 0.90:
                        kill_set.add(attacker)
                        self._step_events.append({"type": "kill", "killer": target, "victim": attacker, "method": "ram"})
                    # else: 10% nothing
                else:
                    if roll < 0.80:
                        kill_set.add(target)
                        self._step_events.append({"type": "kill", "killer": attacker, "victim": target, "method": "ram"})
                    elif roll < 0.90:
                        kill_set.add(attacker)
                        self._step_events.append({"type": "kill", "killer": target, "victim": attacker, "method": "ram"})
                    # else: 10% nothing

        # --- Friendly collisions (same-team drones that overlap -> both die) ---
        for team_ids in [self.blue_ids, self.red_ids]:
            alive_team = [a for a in team_ids if self._is_alive(a) and a not in kill_set]
            for i in range(len(alive_team)):
                for j in range(i + 1, len(alive_team)):
                    a, b = alive_team[i], alive_team[j]
                    if _dist(self.positions[a], self.positions[b]) <= COLLISION_RADIUS:
                        kill_set.add(a)
                        kill_set.add(b)
                        self._step_events.append({"type": "kill", "killer": b, "victim": a, "method": "friendly_collision"})
                        self._step_events.append({"type": "kill", "killer": a, "victim": b, "method": "friendly_collision"})

        # --- Apply kills and compute rewards ---
        for vid in kill_set:
            self.lifetimes[vid] = 0.0
            self.velocities[vid] = np.zeros(2, dtype=np.float32)
            self._cumulative_deaths[vid] += 1
            rewards[vid] += self.REWARD_DEATH * self.reward_scale

        for ev in self._step_events:
            if ev["type"] == "kill":
                killer = ev["killer"]
                victim = ev["victim"]
                if self._team_of(killer) != self._team_of(victim):
                    self._cumulative_kills[killer] = self._cumulative_kills.get(killer, 0) + 1
                    rewards[killer] += self.REWARD_KILL * self.reward_scale
                    if self._is_master(victim):
                        rewards[killer] += self.REWARD_KILL_MASTER * self.reward_scale

        # --- Master succession ---
        if self.blue_master and not self._is_alive(self.blue_master):
            old_master = self.blue_master
            self._promote_master("blue")
            if self.blue_master and self.blue_master != old_master:
                self._step_events.append({"type": "master_change", "team": "blue", "new_master": self.blue_master})
                for a in self.blue_ids:
                    if self._is_alive(a):
                        rewards[a] += self.REWARD_MASTER_DEATH * self.reward_scale

        if self.red_master and not self._is_alive(self.red_master):
            old_master = self.red_master
            self._promote_master("red")
            if self.red_master and self.red_master != old_master:
                self._step_events.append({"type": "master_change", "team": "red", "new_master": self.red_master})
                for a in self.red_ids:
                    if self._is_alive(a):
                        rewards[a] += self.REWARD_MASTER_DEATH * self.reward_scale

        # --- Per-step rewards for alive drones ---
        for aid in self.possible_agents:
            if not self._is_alive(aid):
                continue
            rewards[aid] += self.REWARD_STEP_ALIVE * self.reward_scale

            master = self._master_of(aid)
            if master and self._is_alive(master):
                comp = connected_components.get(aid)
                master_comp = connected_components.get(master)
                if comp is not None and comp == master_comp:
                    rewards[aid] += self.REWARD_CONNECTED * self.reward_scale

            pos = self.positions[aid]
            min_border = min(pos[0], self.field_size - pos[0], pos[1], self.field_size - pos[1])
            if min_border < BORDER_MARGIN:
                rewards[aid] += self.REWARD_BORDER_MAX * (BORDER_MARGIN - min_border) / BORDER_MARGIN * self.reward_scale

        for aid in self.possible_agents:
            self._cumulative_reward[aid] = self._cumulative_reward.get(aid, 0.0) + rewards.get(aid, 0.0)

        # --- Termination (all drones dead on one team) ---
        blue_alive = sum(1 for a in self.blue_ids if self._is_alive(a))
        red_alive = sum(1 for a in self.red_ids if self._is_alive(a))
        done = self._step_count >= self.max_steps or blue_alive == 0 or red_alive == 0

        if blue_alive == 0 or red_alive == 0:
            self._game_over = True
            if blue_alive == 0 and red_alive == 0:
                self._winner = "draw"
            elif blue_alive == 0:
                self._winner = "red"
                for a in self.red_ids:
                    if self._is_alive(a):
                        rewards[a] += self.REWARD_TEAM_WIN * self.reward_scale
            else:
                self._winner = "blue"
                for a in self.blue_ids:
                    if self._is_alive(a):
                        rewards[a] += self.REWARD_TEAM_WIN * self.reward_scale

        terminateds = {"__all__": done}
        truncateds = {"__all__": False}
        infos = {
            a: {
                "cumulative_reward": self._cumulative_reward.get(a, 0.0),
                "kills": self._cumulative_kills.get(a, 0),
            }
            for a in self.possible_agents
        }

        return self._get_obs(), rewards, terminateds, truncateds, infos

    def _compute_team_components(self) -> dict[str, int]:
        comp_map: dict[str, int] = {}
        comp_id = 0
        for team_ids in [self.blue_ids, self.red_ids]:
            alive = [a for a in team_ids if self._is_alive(a)]
            visited: set[str] = set()
            for start in alive:
                if start in visited:
                    continue
                queue = [start]
                while queue:
                    node = queue.pop()
                    if node in visited:
                        continue
                    visited.add(node)
                    comp_map[node] = comp_id
                    for other in alive:
                        if other not in visited and _dist(self.positions[node], self.positions[other]) <= self.comm_range:
                            queue.append(other)
                comp_id += 1
        return comp_map

    def _get_obs(self) -> dict:
        out: dict[str, dict] = {}
        components = self._compute_team_components()

        for aid in self.possible_agents:
            pos = self.positions[aid]
            vel = self.velocities.get(aid, np.zeros(2, dtype=np.float32))
            team_ids = self._teammates(aid)
            enemy_ids = self._enemies_of(aid)
            master = self._master_of(aid)
            dtype = self.drone_types[aid]
            dtype_oh = _type_one_hot(dtype)

            energy = max(0.0, self.lifetimes.get(aid, 0.0)) / self.base_lifetime_sec
            px = float(pos[0]) / self.field_size
            py = float(pos[1]) / self.field_size
            vx = float(vel[0]) / self.max_speed
            vy = float(vel[1]) / self.max_speed
            min_border = min(pos[0], self.field_size - pos[0], pos[1], self.field_size - pos[1])
            norm_border = min(1.0, float(min_border) / BORDER_MARGIN)
            ammo_frac = self.ammo.get(aid, 0) / MAX_AMMO
            is_master_f = 1.0 if self._is_master(aid) else 0.0
            master_alive = bool(master) and self._is_alive(master)
            comp_self = components.get(aid)
            comp_master = components.get(master) if master else None
            connected_to_master = 1.0 if (master_alive and comp_self is not None and comp_self == comp_master) else 0.0
            authorized_f = 1.0 if self.fire_authorized.get(aid, False) else 0.0
            team_alive = sum(1 for a in team_ids if self._is_alive(a))
            enemy_alive = sum(1 for a in enemy_ids if self._is_alive(a))
            team_alive_ratio = team_alive / max(1, len(team_ids))
            enemy_alive_ratio = enemy_alive / max(1, len(enemy_ids))

            own = np.array([
                px, py, vx, vy, min(1.0, energy), norm_border,
                ammo_frac, is_master_f, connected_to_master, authorized_f,
                team_alive_ratio, enemy_alive_ratio,
            ] + dtype_oh, dtype=np.float32)

            # Friendlies
            friendlies_arr = np.zeros((MAX_FRIENDLY_SLOTS, FRIENDLY_DIM), dtype=np.float32)
            fmask = np.zeros(MAX_FRIENDLY_SLOTS, dtype=np.float32)
            slot = 0
            for fid in sorted(team_ids):
                if fid == aid or slot >= MAX_FRIENDLY_SLOTS:
                    continue
                if not self._is_alive(fid):
                    continue
                fpos = self.positions[fid]
                rel_x = np.clip((fpos[0] - pos[0]) / self.comm_range, -1, 1)
                rel_y = np.clip((fpos[1] - pos[1]) / self.comm_range, -1, 1)
                connected = 1.0 if _dist(pos, fpos) <= self.comm_range else 0.0
                f_is_master = 1.0 if self._is_master(fid) else 0.0
                f_can_fire = 1.0 if _can_fire(self.drone_types[fid]) else 0.0
                f_can_ram = 1.0 if _can_ram(self.drone_types[fid]) else 0.0
                friendlies_arr[slot] = [rel_x, rel_y, connected, f_is_master, f_can_fire, f_can_ram]
                fmask[slot] = 1.0
                slot += 1

            # Enemies (camera detection + shared intel)
            enemies_arr = np.zeros((MAX_ENEMY_SLOTS, ENEMY_DIM), dtype=np.float32)
            emask = np.zeros(MAX_ENEMY_SLOTS, dtype=np.float32)
            slot = 0
            known = self.known_enemies.get(aid, {})
            for eid in sorted(enemy_ids):
                if slot >= MAX_ENEMY_SLOTS:
                    break
                if not self._is_alive(eid):
                    continue
                camera_visible = _dist(pos, self.positions[eid]) <= self.camera_range
                if camera_visible:
                    epos = self.positions[eid]
                    vis = 1.0
                elif eid in known:
                    epos = known[eid]
                    vis = 0.0
                else:
                    continue
                rel_x = np.clip((epos[0] - pos[0]) / self.camera_range, -1, 1)
                rel_y = np.clip((epos[1] - pos[1]) / self.camera_range, -1, 1)
                e_can_fire = 1.0 if _can_fire(self.drone_types[eid]) else 0.0
                e_can_ram = 1.0 if _can_ram(self.drone_types[eid]) else 0.0
                e_is_master = 1.0 if self._is_master(eid) else 0.0
                enemies_arr[slot] = [rel_x, rel_y, vis, e_can_fire, e_can_ram, e_is_master, 0.0]
                emask[slot] = 1.0
                slot += 1

            own = np.nan_to_num(own, nan=0.0, posinf=1.0, neginf=-1.0)
            out[aid] = {
                "own": np.clip(own, -1.0, 1.0).astype(np.float32),
                "friendlies": np.clip(friendlies_arr, -1.0, 1.0).astype(np.float32),
                "friendly_mask": fmask.astype(np.float32),
                "enemies": np.clip(enemies_arr, -1.0, 1.0).astype(np.float32),
                "enemy_mask": emask.astype(np.float32),
            }
        return out

    def get_state_for_viz(self) -> dict:
        positions = {a: self.positions[a].tolist() for a in self.possible_agents}
        velocities = {a: self.velocities.get(a, np.zeros(2)).tolist() for a in self.possible_agents}
        energy = {a: max(0.0, self.lifetimes.get(a, 0.0) / self.base_lifetime_sec) for a in self.possible_agents}
        ammo = {a: self.ammo.get(a, 0) for a in self.possible_agents}
        teams = {a: self._team_of(a) for a in self.possible_agents}
        is_master = {a: self._is_master(a) for a in self.possible_agents}
        authorized = {a: self.fire_authorized.get(a, False) for a in self.possible_agents}
        alive = {a: self._is_alive(a) for a in self.possible_agents}
        dtypes = {a: self.drone_types[a] for a in self.possible_agents}

        connections = []
        for team_ids in [self.blue_ids, self.red_ids]:
            for i, a in enumerate(team_ids):
                for j in range(i + 1, len(team_ids)):
                    b = team_ids[j]
                    if not self._is_alive(a) or not self._is_alive(b):
                        continue
                    if _dist(self.positions[a], self.positions[b]) <= self.comm_range:
                        connections.append({"a": a, "b": b, "team": self._team_of(a)})

        blue_alive = sum(1 for a in self.blue_ids if self._is_alive(a))
        red_alive = sum(1 for a in self.red_ids if self._is_alive(a))
        blue_kills = sum(self._cumulative_kills.get(a, 0) for a in self.blue_ids)
        red_kills = sum(self._cumulative_kills.get(a, 0) for a in self.red_ids)

        return {
            "positions": positions,
            "velocities": velocities,
            "energy": energy,
            "ammo": ammo,
            "teams": teams,
            "is_master": is_master,
            "authorized": authorized,
            "alive": alive,
            "drone_types": dtypes,
            "connections": connections,
            "step": self._step_count,
            "team_size": max(len(self.blue_ids), len(self.red_ids)),
            "blue_count": len(self.blue_ids),
            "red_count": len(self.red_ids),
            "blue_alive": blue_alive,
            "red_alive": red_alive,
            "blue_kills": blue_kills,
            "red_kills": red_kills,
            "game_over": self._game_over,
            "winner": self._winner,
            "events": list(self._step_events),
            "cumulative_kills": dict(self._cumulative_kills),
            "cumulative_reward": dict(self._cumulative_reward),
            "distance_traveled": dict(self._distance_traveled),
            "shots_fired": dict(self._shots_fired),
            "shots_hit": dict(self._shots_hit),
            "perception": {
                a: {
                    "known_enemies": {eid: epos.tolist() for eid, epos in self.known_enemies.get(a, {}).items()},
                    "camera_visible": [
                        eid for eid in self._enemies_of(a)
                        if self._is_alive(eid) and _dist(self.positions[a], self.positions[eid]) <= self.camera_range
                    ],
                }
                for a in self.possible_agents if self._is_alive(a)
            },
        }
