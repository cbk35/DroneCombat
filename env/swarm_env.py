"""Drone swarm connectivity environment with auto-connection within comm range."""

import gymnasium as gym
import numpy as np
from ray.rllib.env.multi_agent_env import MultiAgentEnv


# Constants (meters, seconds)
FIELD_SIZE = 500.0
COMM_RANGE = 100.0
MAX_SPEED = 20.0
TIMESTEP_SEC = 1.0  # 1 step/sec; 0.25 caused 4x more steps → slow (policy inference overhead)
BASE_LIFETIME_SEC = 600.0  # if drone never moves (10 minutes)
# Collision / reward-related thresholds (meters)
COLLISION_KILL_RADIUS = 2.0  # if drones pass within 2m of each other, both die
COLLISION_DIST = 30.0  # gradient penalty from 20m down to 2m
BORDER_MARGIN = 200.0  # penalty zone from edges; larger = push drones toward center
# Flexible observation: max neighbor slots (overflow aggregated into last slot)
MAX_NEIGHBORS_DEFAULT = 50


def _dist(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p2 - p1))


class DroneSwarmEnv(MultiAgentEnv):
    """
    Multi-agent drone swarm environment.
    - 500x500m field, 100m comm range, 1 second timesteps
    - Drones choose speed (0-20 m/s) and heading
    - Energy: base cost per step; extra cost when speed > 10 m/s
    - Auto-connect when within 100m of another drone
    - Individual rewards per agent
    """

    def __init__(self, config: dict | None = None):
        super().__init__()
        config = config or {}
        # Make drone count configurable, default 8
        # Use a different attribute name (`n_agents`) to avoid clashing
        # with any base-class properties that RLlib might define.
        self.n_agents = int(config.get("num_agents", 8))
        # Connectivity goal parameter k (e.g. target number of neighbors), default 1
        self.k_connectivity = config.get("k_connectivity", 1)
        self.field_size = config.get("field_size", FIELD_SIZE)
        self.comm_range = config.get("comm_range", COMM_RANGE)
        self.max_speed = config.get("max_speed", MAX_SPEED)
        # Episode length: use range for variable-length training (avoids horizon bias)
        ms = config.get("max_steps", 120)
        self._max_steps_min = config.get("max_steps_min")
        self._max_steps_max = config.get("max_steps_max")
        if self._max_steps_min is not None and self._max_steps_max is not None:
            self._max_steps_min = max(50, int(self._max_steps_min))
            self._max_steps_max = max(self._max_steps_min, int(self._max_steps_max))
        else:
            self._max_steps_min = self._max_steps_max = None
        self.max_steps = int(ms)
        self.base_lifetime_sec = float(config.get("base_lifetime_sec", BASE_LIFETIME_SEC))
        self.max_neighbors = int(config.get("max_neighbors", MAX_NEIGHBORS_DEFAULT))
        self.reward_scale = float(config.get("reward_scale", 1.0))
        self.reward_border_only = bool(config.get("reward_border_only", False))
        self.use_relative_heading = bool(config.get("use_relative_heading", False))

        self.possible_agents = [f"drone_{i}" for i in range(self.n_agents)]
        self.agents = self.possible_agents.copy()

        # Flexible observation: Dict with own, neighbors (padded), mask (permutation-invariant)
        # own: [x, y, vx, vy, norm_energy, 0]
        # neighbors: (max_neighbors+1, 3) - [rel_x, rel_y, connected] per slot
        # mask: (max_neighbors+1,) - 1 for real, 0 for pad
        num_slots = self.max_neighbors + 1
        self._obs_space = gym.spaces.Dict({
            "own": gym.spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32),
            "neighbors": gym.spaces.Box(low=-1.0, high=1.0, shape=(num_slots, 3), dtype=np.float32),
            "mask": gym.spaces.Box(low=0.0, high=1.0, shape=(num_slots,), dtype=np.float32),
        })
        self._act_space = gym.spaces.Box(
            low=np.array([0.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Single-agent style spaces (for gym/passive checker) +
        # multi-agent dict-style spaces (for RLlib's MultiAgentEnv handling).
        self.observation_space = self._obs_space
        self.action_space = self._act_space
        self.observation_spaces = {aid: self._obs_space for aid in self.possible_agents}
        self.action_spaces = {aid: self._act_space for aid in self.possible_agents}

        self.positions: dict[str, np.ndarray] = {}
        self.velocities: dict[str, np.ndarray] = {}
        # Remaining lifetime (seconds) per drone
        self.lifetimes: dict[str, float] = {}
        # Per-drone position knowledge table:
        # position_tables[agent_id][other_id] = last known position (np.ndarray shape=(2,))
        self.position_tables: dict[str, dict[str, np.ndarray]] = {}
        self._step_count = 0
        # Cumulative rewards/penalties over timesteps (per agent)
        self._cumulative_connectivity: dict[str, float] = {}
        self._cumulative_collision: dict[str, float] = {}
        self._cumulative_border: dict[str, float] = {}
        self._cumulative_total: dict[str, float] = {}
        self._prev_num_conn: dict[str, int] = {}  # for one-time k-connectivity transition bonuses

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self._step_count = 0
        rng = np.random.default_rng(seed)
        # Variable episode length: sample horizon each reset so policy can't learn "near end" behavior
        if self._max_steps_min is not None and self._max_steps_max is not None:
            self.max_steps = int(rng.integers(self._max_steps_min, self._max_steps_max + 1))
        custom_positions = (options or {}).get("positions")

        for aid in self.agents:
            if custom_positions and aid in custom_positions:
                pos = custom_positions[aid]
                self.positions[aid] = np.array(
                    [float(pos[0]), float(pos[1])], dtype=np.float32
                )
            else:
                self.positions[aid] = rng.uniform(50, 450, 2).astype(np.float32)
            self.velocities[aid] = np.zeros(2, dtype=np.float32)
            # Start with full lifetime
            self.lifetimes[aid] = self.base_lifetime_sec
            # Initialize position knowledge: knows itself, others unknown (NaN)
            table: dict[str, np.ndarray] = {}
            for oid in self.agents:
                if oid == aid:
                    table[oid] = self.positions[aid].copy()
                else:
                    table[oid] = np.array([np.nan, np.nan], dtype=np.float32)
            self.position_tables[aid] = table

        self._cumulative_connectivity = {aid: 0.0 for aid in self.agents}
        self._cumulative_collision = {aid: 0.0 for aid in self.agents}
        self._cumulative_border = {aid: 0.0 for aid in self.agents}
        self._cumulative_total = {aid: 0.0 for aid in self.agents}
        self._prev_num_conn = {aid: -1 for aid in self.agents}  # -1 = no previous step

        obs = self._get_obs()
        return obs, {}

    def step(self, action_dict: dict):
        self._step_count += 1

        # Update velocities based on actions
        # heading_norm: absolute when use_relative_heading=False; relative (turn rate) when True
        MAX_TURN_PER_STEP = np.pi / 2  # 90° max turn per step (for relative mode)
        for aid, action in action_dict.items():
            speed_norm = float(action[0])
            heading_norm = float(action[1])
            # Handle NaN/Inf from policy (avoids crazy jumps)
            if not (np.isfinite(speed_norm) and np.isfinite(heading_norm)):
                speed_norm, heading_norm = 0.0, 0.0
            # Clamp to action space bounds (policy may output outside)
            speed_norm = np.clip(speed_norm, 0.0, 1.0)
            heading_norm = np.clip(heading_norm, -1.0, 1.0)
            speed = speed_norm * self.max_speed
            if self.use_relative_heading:
                # Relative: policy outputs "turn left/right" - adds to current heading
                v = self.velocities.get(aid, np.zeros(2, dtype=np.float32))
                vnorm = float(np.linalg.norm(v))
                if vnorm > 0.01:
                    current_heading = np.arctan2(v[1], v[0])
                else:
                    current_heading = 0.0
                new_heading = current_heading + heading_norm * MAX_TURN_PER_STEP
            else:
                # Absolute: policy outputs world direction (original behavior)
                new_heading = heading_norm * np.pi
            vx = speed * np.cos(new_heading)
            vy = speed * np.sin(new_heading)
            self.velocities[aid] = np.array([vx, vy], dtype=np.float32)

        # Move drones and update lifetimes:
        # - Base cost: TIMESTEP_SEC per step (no distance cost)
        # - Extra cost when speed > 10 m/s: 0.1 sec per m/s over 10
        # - Boundaries are walls: clamp position to [0, field_size], no bouncing
        any_dead = False
        for aid in self.agents:
            if self.lifetimes.get(aid, 0.0) <= 0.0:
                self.velocities[aid] = np.zeros(2, dtype=np.float32)
                continue

            old_pos = self.positions[aid]
            new_pos = old_pos + self.velocities[aid] * TIMESTEP_SEC
            new_pos = np.clip(
                new_pos,
                np.array([0.0, 0.0], dtype=np.float32),
                np.array([self.field_size, self.field_size], dtype=np.float32),
            )
            self.positions[aid] = new_pos

            speed = float(np.linalg.norm(self.velocities[aid]))
            lifetime_delta = TIMESTEP_SEC
            if speed > 10.0:
                lifetime_delta += 0.1 * (speed - 10.0)
            self.lifetimes[aid] -= lifetime_delta
            if self.lifetimes[aid] <= 0.0:
                any_dead = True

        # Hard collisions: if two drones get closer than COLLISION_KILL_RADIUS,
        # both are considered dead immediately (applies in both training and test).
        # Apply big penalty to both drones for dying due to collision.
        collision_death_agents: set[str] = set()
        n = len(self.agents)
        for i in range(n):
            for j in range(i + 1, n):
                aid = self.agents[i]
                oid = self.agents[j]
                if (
                    self.lifetimes.get(aid, 0.0) > 0.0
                    and self.lifetimes.get(oid, 0.0) > 0.0
                    and _dist(self.positions[aid], self.positions[oid]) <= COLLISION_KILL_RADIUS
                ):
                    self.lifetimes[aid] = 0.0
                    self.lifetimes[oid] = 0.0
                    if not self.reward_border_only:
                        penalty = self.COLLISION_DEATH_PENALTY * self.reward_scale
                        self._cumulative_total[aid] = self._cumulative_total.get(aid, 0.0) + penalty
                        self._cumulative_total[oid] = self._cumulative_total.get(oid, 0.0) + penalty
                        self._cumulative_collision[aid] = self._cumulative_collision.get(aid, 0.0) + penalty
                        self._cumulative_collision[oid] = self._cumulative_collision.get(oid, 0.0) + penalty
                    collision_death_agents.add(aid)
                    collision_death_agents.add(oid)
                    any_dead = True

        # Update connectivity and propagate position tables:
        # - Direct neighbors learn each other's current positions.
        # - Each drone acquires its connected neighbors' full neighbor list and merges:
        #   - Expands its list with new drones it learns about
        #   - Gets current info about once-disconnected drones (from neighbor who may be connected)
        # - Neighbors' neighbors are always added/updated as disconnected (we're not in range of them)
        # - Dead drones cannot communicate: exclude pairs where either is dead.
        connected_pairs: list[tuple[str, str]] = []
        for i, aid in enumerate(self.agents):
            for j, oid in enumerate(self.agents):
                if i >= j:
                    continue
                if self.lifetimes.get(aid, 0.0) <= 0.0 or self.lifetimes.get(oid, 0.0) <= 0.0:
                    continue  # dead drones do not participate in comms
                if _dist(self.positions[aid], self.positions[oid]) <= self.comm_range:
                    connected_pairs.append((aid, oid))

        # Check if k-connectivity achieved among all live drones (single component + each has >= k neighbors)
        k_connectivity_achieved = self._check_k_connectivity_achieved(connected_pairs)

        # For each connected pair: update direct positions, then exchange full neighbor lists
        for a, b in connected_pairs:
            # Direct neighbor: update each other's entry with ground-truth position
            self.position_tables[a][b] = self.positions[b].copy()
            self.position_tables[b][a] = self.positions[a].copy()

            # Exchange full neighbor lists: expand or get current info; neighbors' neighbors = disconnected
            for k in self.agents:
                if k == a or k == b:
                    continue
                pos_a_k = self.position_tables[a][k]
                pos_b_k = self.position_tables[b][k]
                if not np.isnan(pos_b_k).any():
                    self.position_tables[a][k] = pos_b_k.copy()  # A learns/updates from B
                if not np.isnan(pos_a_k).any():
                    self.position_tables[b][k] = pos_a_k.copy()  # B learns/updates from A

        obs = self._get_obs()
        rewards, components = self._compute_rewards()

        # Scale rewards for training stability (e.g. RLlib benefits from smaller scale)
        if self.reward_scale != 1.0:
            rewards = {aid: r * self.reward_scale for aid, r in rewards.items()}

        # Add collision death penalty to step rewards (RLlib uses these for learning)
        if not self.reward_border_only:
            for aid in collision_death_agents:
                rewards[aid] = rewards.get(aid, 0.0) + self.COLLISION_DEATH_PENALTY * self.reward_scale

        # If k-connectivity achieved: add large reward to all living, end episode
        if k_connectivity_achieved and not self.reward_border_only:
            for aid in self.agents:
                if self.lifetimes.get(aid, 0.0) > 0.0:
                    rewards[aid] = rewards.get(aid, 0.0) + self.K_CONNECTIVITY_ACHIEVED_BONUS * self.reward_scale

        # Update cumulative rewards/penalties over timesteps (only for alive drones)
        for aid in self.agents:
            if self.lifetimes.get(aid, 0.0) <= 0.0:
                continue
            conn, coll, bord = components.get(aid, (0.0, 0.0, 0.0))
            self._cumulative_connectivity[aid] = self._cumulative_connectivity.get(aid, 0.0) + conn
            self._cumulative_collision[aid] = self._cumulative_collision.get(aid, 0.0) + coll
            self._cumulative_border[aid] = self._cumulative_border.get(aid, 0.0) + bord
            self._cumulative_total[aid] = self._cumulative_total.get(aid, 0.0) + rewards.get(aid, 0.0)

        num_active = sum(1 for aid in self.agents if self.lifetimes.get(aid, 0.0) > 0.0)
        end_on_k = k_connectivity_achieved and not self.reward_border_only
        terminateds = {"__all__": num_active == 0 or self._step_count >= self.max_steps or end_on_k}
        truncateds = {"__all__": False}
        infos = {
            aid: {
                "cumulative_connectivity": self._cumulative_connectivity.get(aid, 0.0),
                "cumulative_collision": self._cumulative_collision.get(aid, 0.0),
                "cumulative_border": self._cumulative_border.get(aid, 0.0),
                "cumulative_total": self._cumulative_total.get(aid, 0.0),
            }
            for aid in self.agents
        }

        return obs, rewards, terminateds, truncateds, infos

    def _get_obs(self) -> dict:
        """
        Per-drone flexible observation (permutation-invariant: no node IDs, order-independent).
        We only know connected vs disconnected - not alive vs dead. Dead drones appear as
        disconnected (last known position, connected=0). Include ALL other drones in fixed
        order so slot count never changes when distant drones die (no info leak).
        - own: [x, y, vx, vy, norm_energy, norm_dist_to_border] (normalized; last = min_dist/BORDER_MARGIN, 0=at edge, 1=safe)
        - neighbors: ALL other drones in fixed order by id. Each slot [rel_x, rel_y, connected].
          - rel_x, rel_y: relative position (real if connected, last known if disconnected)
          - connected: 1 if in range, 0 if disconnected (dead drones appear disconnected)
        - mask: 1 for real slots, 0 for pad
        """
        num_slots = self.max_neighbors + 1
        out: dict[str, dict] = {}

        for aid in self.agents:
            pos = self.positions[aid]
            vel = self.velocities[aid]
            table = self.position_tables.get(aid, {})

            # Own state: position, velocity, energy, norm_dist_to_border
            remaining_energy = max(self.lifetimes.get(aid, 0.0), 0.0)
            norm_energy = min(1.0, remaining_energy / self.base_lifetime_sec)
            px = float(np.clip(pos[0], 0.0, self.field_size)) / self.field_size
            py = float(np.clip(pos[1], 0.0, self.field_size)) / self.field_size
            vx = float(np.clip(vel[0], -self.max_speed, self.max_speed)) / self.max_speed
            vy = float(np.clip(vel[1], -self.max_speed, self.max_speed)) / self.max_speed
            min_dist = min(pos[0], self.field_size - pos[0], pos[1], self.field_size - pos[1])
            norm_dist_to_border = min(1.0, float(min_dist) / BORDER_MARGIN)  # 0=at edge, 1=safe
            own = np.array([px, py, vx, vy, norm_energy, norm_dist_to_border], dtype=np.float32)

            # Include ALL other drones in fixed order (by id). Dead = disconnected (same rep).
            neighbors_list: list[tuple[float, float, float]] = []
            for oid in sorted(self.agents):
                if oid == aid:
                    continue
                # Connected only if alive AND in range
                if self.lifetimes.get(oid, 0.0) > 0.0 and _dist(pos, self.positions[oid]) <= self.comm_range:
                    connected = 1.0
                    kx, ky = self.positions[oid][0], self.positions[oid][1]
                else:
                    connected = 0.0
                    known_pos = table.get(oid, np.array([np.nan, np.nan], dtype=np.float32))
                    kx, ky = float(known_pos[0]), float(known_pos[1])
                if np.isnan(kx) or np.isnan(ky):
                    rel_x, rel_y = 0.0, 0.0
                else:
                    rel_x = (float(np.clip(kx, 0.0, self.field_size)) - pos[0]) / self.comm_range
                    rel_y = (float(np.clip(ky, 0.0, self.field_size)) - pos[1]) / self.comm_range
                rel_x = np.clip(rel_x, -1.0, 1.0)
                rel_y = np.clip(rel_y, -1.0, 1.0)
                neighbors_list.append((rel_x, rel_y, connected))

            # Fill slots: [rel_x, rel_y, connected] - fixed order, never remove
            neighbors_arr = np.zeros((num_slots, 3), dtype=np.float32)
            mask_arr = np.zeros(num_slots, dtype=np.float32)
            for i, (rx, ry, conn) in enumerate(neighbors_list):
                if i >= num_slots:
                    break
                neighbors_arr[i] = [rx, ry, conn]
                mask_arr[i] = 1.0

            # Replace NaN/Inf before clip (np.clip preserves NaN)
            own = np.nan_to_num(own, nan=0.0, posinf=1.0, neginf=-1.0)
            neighbors_arr = np.nan_to_num(neighbors_arr, nan=0.0, posinf=1.0, neginf=-1.0)
            mask_arr = np.nan_to_num(mask_arr, nan=0.0, posinf=1.0, neginf=0.0)
            out[aid] = {
                "own": np.clip(own, -1.0, 1.0).astype(np.float32),
                "neighbors": np.clip(neighbors_arr, -1.0, 1.0).astype(np.float32),
                "mask": np.clip(mask_arr, 0.0, 1.0).astype(np.float32),
            }
        return out

    # One-time bonuses for k-connectivity transitions (large)
    K_GAIN_BONUS = 50.0
    K_LOSS_PENALTY = -50.0
    COLLISION_DEATH_PENALTY = -100.0  # big penalty when drone dies due to collision
    K_CONNECTIVITY_ACHIEVED_BONUS = 200.0  # large reward to all living when k-connectivity achieved

    def _compute_rewards(self) -> tuple[dict[str, float], dict[str, tuple[float, float, float]]]:
        """
        Reward shaping:
        - <k: moving = small bonus (seek connections); not moving = penalty.
        - k, k+1: discourage moving (reward when still, penalty when moving).
        - k+2: small reward when moving (encourage spreading/reconnecting).
        - One-time large bonus when gaining k connectivity; large penalty when losing it.
        - Collision and border penalties unchanged.
        """
        rewards: dict[str, float] = {}
        components: dict[str, tuple[float, float, float]] = {}
        k = max(1, int(self.k_connectivity))

        for aid in self.agents:
            if self.lifetimes.get(aid, 0.0) <= 0.0:
                rewards[aid] = 0.0
                components[aid] = (0.0, 0.0, 0.0)
                continue

            pos = self.positions[aid]

            num_conn = 0
            min_dist_to_border = min(
                pos[0], self.field_size - pos[0], pos[1], self.field_size - pos[1]
            )

            collision_penalty = 0.0
            for oid in self.agents:
                if oid == aid:
                    continue
                d = _dist(pos, self.positions[oid])
                if d <= self.comm_range:
                    num_conn += 1
                if d < COLLISION_DIST and not self.reward_border_only:
                    frac = (COLLISION_DIST - d) / (COLLISION_DIST - COLLISION_KILL_RADIUS)
                    collision_penalty -= 3.0 * frac

            # Per-timestep connectivity rewards (disabled when reward_border_only)
            if self.reward_border_only:
                connectivity_reward = 0.0
            else:
                prev = self._prev_num_conn.get(aid, -1)
                speed = float(np.linalg.norm(self.velocities.get(aid, np.zeros(2))))
                is_moving = speed > 0.1
                if num_conn < k:
                    if is_moving:
                        connectivity_reward = 0.05  # small bonus for moving to seek connections
                    else:
                        connectivity_reward = -0.15 * (k - num_conn)
                elif num_conn == k:
                    connectivity_reward = 0.1 if not is_moving else 0.05
                elif num_conn == k + 1:
                    connectivity_reward = 0.1 if not is_moving else 0.00
                else:  # num_conn >= k + 2
                    connectivity_reward = 0.05 if is_moving else 0.0

                # One-time bonus when gaining k connectivity
                if prev >= 0 and prev < k and num_conn >= k:
                    connectivity_reward += self.K_GAIN_BONUS
                # One-time penalty when losing k connectivity
                if prev >= 0 and prev >= k and num_conn < k:
                    connectivity_reward += self.K_LOSS_PENALTY

            self._prev_num_conn[aid] = num_conn

            border_penalty = 0.0
            if min_dist_to_border < BORDER_MARGIN:
                border_penalty -= 18.0 * (BORDER_MARGIN - min_dist_to_border) / BORDER_MARGIN
            else:
                # Reward per step when safely away from borders
                # Was 0.08 - too weak vs -18 at edge (225:1 ratio). Policy got little positive signal.
                border_penalty += 0.5

            total = connectivity_reward + collision_penalty + border_penalty
            rewards[aid] = total
            components[aid] = (connectivity_reward, collision_penalty, border_penalty)

        return rewards, components

    def _check_k_connectivity_achieved(self, connected_pairs: list[tuple[str, str]]) -> bool:
        """
        True if k-connectivity is achieved among all live drones:
        - All live drones form a single connected component
        - Every live drone has at least k neighbors
        """
        alive = {aid for aid in self.agents if self.lifetimes.get(aid, 0.0) > 0.0}
        if len(alive) == 0:
            return False
        k = max(1, int(self.k_connectivity))

        # Build adjacency and degree for alive drones only
        adjacency: dict[str, set[str]] = {aid: set() for aid in alive}
        for a, b in connected_pairs:
            if a in alive and b in alive:
                adjacency[a].add(b)
                adjacency[b].add(a)

        # Each drone must have >= k neighbors
        for aid in alive:
            if len(adjacency[aid]) < k:
                return False

        # All must form one component (DFS)
        visited: set[str] = set()

        def dfs(start: str) -> None:
            stack = [start]
            while stack:
                node = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                for nei in adjacency[node]:
                    if nei not in visited:
                        stack.append(nei)

        first = next(iter(alive))
        dfs(first)
        return len(visited) == len(alive)

    def get_state_for_viz(self) -> dict:
        """Return positions, connections, and graph-level stats for visualization."""
        positions = {aid: pos.tolist() for aid, pos in self.positions.items()}

        # Build edge list: only between active drones (dead = disconnected, no links)
        connections = []
        for i, aid in enumerate(self.agents):
            for j, oid in enumerate(self.agents):
                if i >= j:
                    continue
                if self.lifetimes.get(aid, 0.0) <= 0 or self.lifetimes.get(oid, 0.0) <= 0:
                    continue  # dead drones have no connectivity
                if _dist(self.positions[aid], self.positions[oid]) <= self.comm_range:
                    connections.append({"a": aid, "b": oid})

        # Graph stats: number of components, largest component size, connectivity ratios
        n = len(self.agents)
        adjacency: dict[str, set[str]] = {aid: set() for aid in self.agents}
        for edge in connections:
            a, b = edge["a"], edge["b"]
            adjacency[a].add(b)
            adjacency[b].add(a)

        visited: set[str] = set()
        component_sizes: list[int] = []

        def dfs(start: str) -> int:
            stack = [start]
            size = 0
            while stack:
                node = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                size += 1
                for nei in adjacency[node]:
                    if nei not in visited:
                        stack.append(nei)
            return size

        for aid in self.agents:
            if aid not in visited:
                component_sizes.append(dfs(aid))

        num_components = len(component_sizes)
        largest_component_size = max(component_sizes) if component_sizes else 0
        # Active drones: those with remaining lifetime > 0
        num_active = sum(1 for aid in self.agents if self.lifetimes.get(aid, 0.0) > 0.0)
        # Realtime: fraction of alive drones in largest component
        current_connectivity_ratio = (
            largest_component_size / num_active if num_active > 0 else 0.0
        )
        # Average connectivity ratio: average over drones of (component_size_for_drone / n)
        if n > 0 and component_sizes:
            total = sum(size * size for size in component_sizes)
            avg_connectivity_ratio = total / (n * n)
        else:
            avg_connectivity_ratio = 0.0

        # Energy fraction [0, 1] per drone for viz (lifetime / BASE_LIFETIME_SEC)
        energy = {
            aid: max(0.0, self.lifetimes.get(aid, 0.0) / self.base_lifetime_sec)
            for aid in self.agents
        }
        # Per-drone reward (per-step) and cumulative breakdown for tooltips
        rewards, _ = self._compute_rewards()
        neighbors = {aid: len(adjacency.get(aid, set())) for aid in self.agents}

        # Per-drone position_tables: what each drone knows about others (for perception map)
        # Include: (1) non-NaN from internal table, (2) connected neighbors from positions (drone knows when in range)
        position_tables = {}
        for aid in self.agents:
            table = self.position_tables.get(aid, {})
            position_tables[aid] = {}
            for oid, pos in table.items():
                if oid == aid:
                    continue
                try:
                    arr = np.asarray(pos, dtype=np.float64)
                    if arr.size >= 2 and not np.isnan(arr).any():
                        position_tables[aid][oid] = arr.tolist()
                except (TypeError, ValueError):
                    pass
            # Ensure connected neighbors are included (drone knows their position when in range)
            for oid in adjacency.get(aid, set()):
                if oid != aid and oid not in position_tables[aid]:
                    pos = self.positions.get(oid)
                    if pos is not None:
                        position_tables[aid][oid] = pos.tolist()

        return {
            "positions": positions,
            "position_tables": position_tables,
            "energy": energy,
            "rewards": rewards,
            "cumulative_connectivity": dict(self._cumulative_connectivity),
            "cumulative_collision": dict(self._cumulative_collision),
            "cumulative_border": dict(self._cumulative_border),
            "cumulative_total": dict(self._cumulative_total),
            "neighbors": neighbors,
            "connections": connections,
            "step": self._step_count,
            "num_drones": n,
            "num_active_drones": num_active,
            "num_components": num_components,
            "largest_component_size": largest_component_size,
            "current_connectivity_ratio": current_connectivity_ratio,
            "average_connectivity_ratio": avg_connectivity_ratio,
        }
