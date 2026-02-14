"""Drone swarm connectivity environment with auto-connection within comm range."""

import gymnasium as gym
import numpy as np
from ray.rllib.env.multi_agent_env import MultiAgentEnv


# Constants (meters, seconds)
FIELD_SIZE = 500.0
COMM_RANGE = 100.0
MAX_SPEED = 10.0
TIMESTEP_SEC = 1.0
BASE_LIFETIME_SEC = 600.0  # if drone never moves (10 minutes)
# Collision / reward-related thresholds (meters)
COLLISION_KILL_RADIUS = 2.0  # if drones pass within 2m of each other, both die
COLLISION_DIST = 10.0
BORDER_MARGIN = 20.0
# Flexible observation: max neighbor slots (overflow aggregated into last slot)
MAX_NEIGHBORS_DEFAULT = 50


def _dist(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p2 - p1))


class DroneSwarmEnv(MultiAgentEnv):
    """
    Multi-agent drone swarm environment.
    - 500x500m field, 100m comm range, 1 second timesteps
    - Drones choose speed (0-10 m/s) and heading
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
        # Episode ends after 120 steps or when first drone dies
        self.max_steps = config.get("max_steps", 120)
        self.base_lifetime_sec = float(config.get("base_lifetime_sec", BASE_LIFETIME_SEC))
        self.max_neighbors = int(config.get("max_neighbors", MAX_NEIGHBORS_DEFAULT))

        self.possible_agents = [f"drone_{i}" for i in range(self.n_agents)]
        self.agents = self.possible_agents.copy()

        # Flexible observation: Dict with own, neighbors (padded), mask
        # own: [x, y, vx, vy, norm_energy, 0] - no agent-id (varies with swarm size)
        # neighbors: (max_neighbors+1, 4) - slots 0..K-1 are nearest K; slot K is overflow aggregate
        # mask: (max_neighbors+1,) - 1 for real, 0 for pad
        num_slots = self.max_neighbors + 1
        self._obs_space = gym.spaces.Dict({
            "own": gym.spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32),
            "neighbors": gym.spaces.Box(low=-1.0, high=1.0, shape=(num_slots, 4), dtype=np.float32),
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

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self._step_count = 0
        rng = np.random.default_rng(seed)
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

        obs = self._get_obs()
        return obs, {}

    def step(self, action_dict: dict):
        self._step_count += 1

        # Update velocities based on actions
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
            heading = heading_norm * np.pi
            vx = speed * np.cos(heading)
            vy = speed * np.sin(heading)
            self.velocities[aid] = np.array([vx, vy], dtype=np.float32)

        # Move drones and update lifetimes with simple energy model:
        # - 600s base lifetime if stationary (10 min)
        # - additional 0.01s lifetime consumed per meter traveled
        # - boundaries are walls: clamp position to [0, field_size], no bouncing
        any_dead = False
        for aid in self.agents:
            # Once a drone is dead (lifetime <= 0), it should no longer move.
            if self.lifetimes.get(aid, 0.0) <= 0.0:
                self.velocities[aid] = np.zeros(2, dtype=np.float32)
                continue

            old_pos = self.positions[aid]
            new_pos = old_pos + self.velocities[aid] * TIMESTEP_SEC
            # Clamp to field bounds (walls, no bounce)
            new_pos = np.clip(
                new_pos,
                np.array([0.0, 0.0], dtype=np.float32),
                np.array([self.field_size, self.field_size], dtype=np.float32),
            )
            self.positions[aid] = new_pos

            dist_travelled = _dist(old_pos, new_pos)
            lifetime_delta = TIMESTEP_SEC + 0.02 * dist_travelled
            self.lifetimes[aid] -= lifetime_delta
            if self.lifetimes[aid] <= 0.0:
                any_dead = True

        # Hard collisions: if two drones get closer than COLLISION_KILL_RADIUS,
        # both are considered dead immediately (applies in both training and test).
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
                    any_dead = True

        # Update connectivity and propagate position tables:
        # - Direct neighbors learn each other's current positions.
        # - They also exchange their position tables for non-connected nodes.
        connected_pairs: list[tuple[str, str]] = []
        for i, aid in enumerate(self.agents):
            for j, oid in enumerate(self.agents):
                if i >= j:
                    continue
                if _dist(self.positions[aid], self.positions[oid]) <= self.comm_range:
                    connected_pairs.append((aid, oid))

        # For each connected pair, update knowledge tables
        for a, b in connected_pairs:
            # Direct neighbor: update each other's entry with ground-truth position
            self.position_tables[a][b] = self.positions[b].copy()
            self.position_tables[b][a] = self.positions[a].copy()

            # Exchange indirect knowledge: learn about nodes not currently connected
            for k in self.agents:
                if k == a or k == b:
                    continue
                pos_a_k = self.position_tables[a][k]
                pos_b_k = self.position_tables[b][k]
                # If one agent has a known position (not NaN) and the other doesn't, copy it
                if np.isnan(pos_a_k).any() and not np.isnan(pos_b_k).any():
                    self.position_tables[a][k] = pos_b_k.copy()
                elif np.isnan(pos_b_k).any() and not np.isnan(pos_a_k).any():
                    self.position_tables[b][k] = pos_a_k.copy()

        obs = self._get_obs()
        rewards = self._compute_rewards()
        # Episode ends on first drone death or when max steps reached
        terminateds = {"__all__": any_dead or self._step_count >= self.max_steps}
        truncateds = {"__all__": False}
        infos = {aid: {} for aid in self.agents}

        return obs, rewards, terminateds, truncateds, infos

    def _get_obs(self) -> dict:
        """
        Per-drone flexible observation:
        - own: [x, y, vx, vy, norm_energy, 0] (normalized)
        - neighbors: (max_neighbors+1, 4) - nearest K slots + overflow aggregate slot
        - mask: 1 for real slots, 0 for pad
        """
        num_slots = self.max_neighbors + 1
        out: dict[str, dict] = {}

        for aid in self.agents:
            pos = self.positions[aid]
            vel = self.velocities[aid]
            table = self.position_tables.get(aid, {})

            # Own state: position, velocity, energy (no agent-id for variable swarm size)
            remaining_energy = max(self.lifetimes.get(aid, 0.0), 0.0)
            norm_energy = min(1.0, remaining_energy / self.base_lifetime_sec)
            px = float(np.clip(pos[0], 0.0, self.field_size)) / self.field_size
            py = float(np.clip(pos[1], 0.0, self.field_size)) / self.field_size
            vx = float(np.clip(vel[0], -self.max_speed, self.max_speed)) / self.max_speed
            vy = float(np.clip(vel[1], -self.max_speed, self.max_speed)) / self.max_speed
            own = np.array([px, py, vx, vy, norm_energy, 0.0], dtype=np.float32)

            # Build neighbor list: (distance, rel_x, rel_y, connected, known) for sorting
            neighbors_list: list[tuple[float, float, float, float, float]] = []
            for oid in self.agents:
                if oid == aid:
                    continue
                if self.lifetimes.get(oid, 0.0) <= 0.0:
                    continue  # skip dead drones
                d = _dist(pos, self.positions[oid])
                known_pos = table.get(oid, np.array([np.nan, np.nan], dtype=np.float32))
                kx, ky = float(known_pos[0]), float(known_pos[1])
                known_flag = 0.0 if np.isnan(kx) or np.isnan(ky) else 1.0
                connected_flag = 1.0 if d <= self.comm_range else 0.0
                if known_flag == 1.0:
                    rel_x = (float(np.clip(kx, 0.0, self.field_size)) - pos[0]) / self.comm_range
                    rel_y = (float(np.clip(ky, 0.0, self.field_size)) - pos[1]) / self.comm_range
                else:
                    rel_x, rel_y = 0.0, 0.0
                rel_x = np.clip(rel_x, -1.0, 1.0)
                rel_y = np.clip(rel_y, -1.0, 1.0)
                neighbors_list.append((d, rel_x, rel_y, connected_flag, known_flag))

            neighbors_list.sort(key=lambda x: x[0])  # sort by distance
            neighbors_list = [(rx, ry, conn, known) for _, rx, ry, conn, known in neighbors_list]

            # Fill slots: first K individual, overflow aggregated into slot K
            neighbors_arr = np.zeros((num_slots, 4), dtype=np.float32)
            mask_arr = np.zeros(num_slots, dtype=np.float32)

            if len(neighbors_list) <= self.max_neighbors:
                for i, (rx, ry, conn, known) in enumerate(neighbors_list):
                    neighbors_arr[i] = [rx, ry, conn, known]
                    mask_arr[i] = 1.0
            else:
                for i in range(self.max_neighbors):
                    rx, ry, conn, known = neighbors_list[i]
                    neighbors_arr[i] = [rx, ry, conn, known]
                    mask_arr[i] = 1.0
                # Overflow aggregate: mean rel position, 1.0 for "has more", count norm
                extra = neighbors_list[self.max_neighbors:]
                mean_rx = sum(x[0] for x in extra) / len(extra)
                mean_ry = sum(x[1] for x in extra) / len(extra)
                count_norm = min(1.0, len(extra) / self.max_neighbors)
                neighbors_arr[self.max_neighbors] = [
                    np.clip(mean_rx, -1.0, 1.0),
                    np.clip(mean_ry, -1.0, 1.0),
                    1.0,
                    count_norm,
                ]
                mask_arr[self.max_neighbors] = 1.0

            out[aid] = {
                "own": np.clip(own, -1.0, 1.0),
                "neighbors": np.clip(neighbors_arr, -1.0, 1.0),
                "mask": mask_arr,
            }
        return out

    def _compute_rewards(self) -> dict:
        """
        Reward shaping goals:
        - Encourage establishing and maintaining connectivity (per-agent).
        - Penalize potential collisions (too close to another drone).
        - Penalize hugging the borders of the field.
        """
        rewards: dict[str, float] = {}

        for aid in self.agents:
            pos = self.positions[aid]

            # Count neighbors within comm range (connectivity)
            num_conn = 0
            min_dist_to_any = float("inf")
            min_dist_to_border = min(
                pos[0],  # left
                self.field_size - pos[0],  # right
                pos[1],  # bottom
                self.field_size - pos[1],  # top
            )

            collision_penalty = 0.0
            for oid in self.agents:
                if oid == aid:
                    continue
                d = _dist(pos, self.positions[oid])
                min_dist_to_any = min(min_dist_to_any, d)
                if d <= self.comm_range:
                    num_conn += 1
                # Gradient collision penalty: linear from 0 at COLLISION_DIST to -5.0 at COLLISION_KILL_RADIUS
                if d < COLLISION_DIST:
                    frac = (COLLISION_DIST - d) / (COLLISION_DIST - COLLISION_KILL_RADIUS)
                    collision_penalty -= 5.0 * frac

            # Base connectivity reward:
            # - Penalty when below k neighbors (negative connectivity bonus)
            # - Reward for reaching at least k neighbors
            # - Extra reward for up to k+1 neighbors
            # - No reward if more than k+1 (discourages overcrowding)
            k = max(1, int(self.k_connectivity))
            if num_conn < k:
                connectivity_reward = -1.0 * (k - num_conn)
            elif num_conn > k + 1:
                connectivity_reward = 0.0
            else:
                connectivity_fraction = min(num_conn / k, 1.0)
                connectivity_reward = 2.5 * connectivity_fraction + 0.5 * max(
                    0, num_conn - k
                )

            # Border penalty: discourage staying near field edges
            border_penalty = 0.0
            if min_dist_to_border < BORDER_MARGIN:
                border_penalty -= 18.0 * (BORDER_MARGIN - min_dist_to_border) / BORDER_MARGIN

            # Small survival bonus so rewards are non-zero and policy gets signal
            survival_bonus = 0.02
            rewards[aid] = (
                connectivity_reward + collision_penalty + border_penalty + survival_bonus
            )

        return rewards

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
        # Per-drone reward and neighbor count for tooltips
        rewards = self._compute_rewards()
        neighbors = {aid: len(adjacency.get(aid, set())) for aid in self.agents}

        return {
            "positions": positions,
            "energy": energy,
            "rewards": rewards,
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
