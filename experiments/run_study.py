"""
Experiment sweeps for the SwarmCon paper.

This script **does not modify** the main codebase; it imports the existing
environment and standalone RLlib policy and runs offline simulations.

Scenarios (per num_agents in [2, 20]):
  A) Full disconnection → time to reconnect (all drones initially isolated)
  B) Single-node failure → time to reconnect
  C) Steady-state metrics at step 600
     - avg reward per step per drone
     - connectivity ratio (largest component / active drones)
     - component count
  D) Battery lifetime (steps until each drone's lifetime hits zero)

Each scenario is repeated N_REPEATS times and written to CSV files.

Run from repo root:
  python -m experiments.run_study
"""

from __future__ import annotations

import csv
import math
import os
import pickle
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from env.swarm_env import (
    COMM_RANGE,
    COLLISION_KILL_RADIUS,
    DroneSwarmEnv,
    FIELD_SIZE,
    TIMESTEP_SEC,
)
from models.rllib_inference import StandaloneRLlibPolicy


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "experiment_results"
OUTPUT_DIR.mkdir(exist_ok=True)

BEST_WEIGHTS_PATH = ROOT / "train_weights_best.pkl"
WEIGHTS_PATH = ROOT / "train_weights.pkl"

N_MIN = 2
N_MAX = 20
N_REPEATS = 30

SIM_MAX_STEPS = 1500
BASE_LIFETIME_SEC = 1200.0  # 20 minutes

K_CONNECTIVITY = 1


@dataclass
class GraphStats:
    num_components: int
    largest_component_size: int
    num_active: int

    @property
    def connectivity_ratio(self) -> float:
        if self.num_active <= 0:
            return 0.0
        return self.largest_component_size / float(self.num_active)


def load_policy() -> StandaloneRLlibPolicy:
    """Load best weights (or latest) and build StandaloneRLlibPolicy."""
    if BEST_WEIGHTS_PATH.exists():
        path = BEST_WEIGHTS_PATH
    elif WEIGHTS_PATH.exists():
        path = WEIGHTS_PATH
    else:
        raise FileNotFoundError(
            f"Neither {BEST_WEIGHTS_PATH} nor {WEIGHTS_PATH} exists. "
            "Train a policy first so experiments can run."
        )
    with path.open("rb") as f:
        weights = pickle.load(f)
    return StandaloneRLlibPolicy(weights, device="cpu")


def make_env(num_agents: int, max_steps: int) -> DroneSwarmEnv:
    """Construct environment with desired settings."""
    cfg = {
        "num_agents": num_agents,
        "max_steps": max_steps,
        "base_lifetime_sec": BASE_LIFETIME_SEC,
        "k_connectivity": K_CONNECTIVITY,
        "use_relative_heading": True,
    }
    return DroneSwarmEnv(cfg)


def compute_graph_stats(env: DroneSwarmEnv) -> GraphStats:
    """Compute connectivity stats from current env state."""
    # Active drones: lifetime > 0
    agents = list(env.agents)
    active = [aid for aid in agents if env.lifetimes.get(aid, 0.0) > 0.0]
    num_active = len(active)
    if num_active == 0:
        return GraphStats(num_components=0, largest_component_size=0, num_active=0)

    # Build adjacency based on COMM_RANGE
    adjacency: Dict[str, List[str]] = {aid: [] for aid in active}
    for i, a in enumerate(active):
        pa = env.positions[a]
        for j in range(i + 1, len(active)):
            b = active[j]
            pb = env.positions[b]
            if float(np.linalg.norm(pa - pb)) <= env.comm_range:
                adjacency[a].append(b)
                adjacency[b].append(a)

    visited = set()
    component_sizes: List[int] = []

    for start in active:
        if start in visited:
            continue
        stack = [start]
        size = 0
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            size += 1
            for nei in adjacency.get(node, []):
                if nei not in visited:
                    stack.append(nei)
        component_sizes.append(size)

    if not component_sizes:
        return GraphStats(num_components=0, largest_component_size=0, num_active=num_active)

    return GraphStats(
        num_components=len(component_sizes),
        largest_component_size=max(component_sizes),
        num_active=num_active,
    )


def policy_step(env: DroneSwarmEnv, policy: StandaloneRLlibPolicy):
    """Take one step in the env using the policy for all alive agents."""
    obs_dict, _ = env._get_obs(), {}  # type: ignore[attr-defined]
    actions = {}
    for aid in env.agents:
        if env.lifetimes.get(aid, 0.0) <= 0.0:
            # Dead drone: no-op action
            actions[aid] = np.array([0.0, 0.0], dtype=np.float32)
            continue
        obs = obs_dict[aid]
        # _get_obs already returns dict with np arrays in correct ranges/shapes.
        actions[aid] = policy.act(obs)
    obs, rewards, terminated, truncated, info = env.step(actions)
    return obs, rewards, terminated, truncated, info


def place_fully_disconnected(env: DroneSwarmEnv, rng: random.Random | None = None):
    """Place drones on a grid so every pair is beyond COMM_RANGE (all isolated).

    We construct a regular square grid with spacing > COMM_RANGE and assign
    the first N grid points to the N agents. For N<=20, a 5x5 grid fits easily
    inside the FIELD_SIZE x FIELD_SIZE field with spacing > COMM_RANGE, so all pairwise distances
    exceed COMM_RANGE.
    """
    n = len(env.agents)
    if n == 0:
        return

    # Small margin from borders
    margin = 20.0
    # Grid side length (number of points per row/col)
    side = int(math.ceil(math.sqrt(n)))
    if side == 1:
        # Single drone: put it in the center
        positions = {
            env.agents[0]: np.array([FIELD_SIZE * 0.5, FIELD_SIZE * 0.5], dtype=np.float32)
        }
    else:
        # Choose spacing so that:
        #   - side points fit between margins
        #   - spacing > COMM_RANGE to guarantee isolation
        available = FIELD_SIZE - 2 * margin
        spacing = available / float(side - 1)
        if spacing <= env.comm_range:
            # Fall back: enforce spacing slightly larger than COMM_RANGE,
            # still within field for our N<=20.
            spacing = env.comm_range * 1.05
        positions: Dict[str, np.ndarray] = {}
        idx = 0
        for iy in range(side):
            for ix in range(side):
                if idx >= n:
                    break
                x = margin + ix * spacing
                y = margin + iy * spacing
                x = float(min(max(x, 0.0), FIELD_SIZE))
                y = float(min(max(y, 0.0), FIELD_SIZE))
                aid = env.agents[idx]
                positions[aid] = np.array([x, y], dtype=np.float32)
                idx += 1
            if idx >= n:
                break

    env.positions = positions
    # Reset velocities and lifetimes to defaults
    for aid in env.agents:
        env.velocities[aid] = np.zeros(2, dtype=np.float32)
        env.lifetimes[aid] = BASE_LIFETIME_SEC

    # Sanity check: all active drones must be isolated (no neighbor within COMM_RANGE)
    stats = compute_graph_stats(env)
    assert stats.num_active == len(env.agents)
    assert stats.num_components == stats.num_active, "Expected full disconnection after placement"


def place_connected_line(env: DroneSwarmEnv):
    """
    Place drones in a 1D line where neighbors are within COMM_RANGE,
    forming a connected path graph. This is useful for scenario B.
    """
    spacing = COMM_RANGE * 0.8  # keep < COMM_RANGE
    total_length = spacing * (len(env.agents) - 1)
    # Center the line horizontally in the field
    start_x = max(0.0, (FIELD_SIZE - total_length) / 2.0)
    y = FIELD_SIZE * 0.5
    positions = {}
    for idx, aid in enumerate(env.agents):
        x = start_x + idx * spacing
        positions[aid] = np.array([x, y], dtype=np.float32)
    env.positions = positions
    for aid in env.agents:
        env.velocities[aid] = np.zeros(2, dtype=np.float32)
        env.lifetimes[aid] = BASE_LIFETIME_SEC


def kill_random_interior_node(env: DroneSwarmEnv, rng: random.Random) -> str | None:
    """Kill a random interior node (not at ends) on the line, to induce disconnection."""
    if len(env.agents) <= 2:
        return None
    # Interior indices 1..n-2
    idx = rng.randint(1, len(env.agents) - 2)
    aid = env.agents[idx]
    env.lifetimes[aid] = 0.0
    env.velocities[aid] = np.zeros(2, dtype=np.float32)
    return aid


def run_scenario_full_disconnect(policy: StandaloneRLlibPolicy):
    """
    Scenario A:
      - Start from fully disconnected formation.
      - Run until graph becomes connected or SIM_MAX_STEPS is reached.
      - Record time to reconnect (steps * seconds), plus a flag if never reconnected.
    """
    out_path = OUTPUT_DIR / "scenario_A_full_disconnect_reconnect_time.csv"
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "num_agents",
                "repeat",
                "reconnected",
                "steps_to_reconnect",
                "time_to_reconnect_sec",
            ]
        )

        for n in range(N_MIN, N_MAX + 1):
            rng = random.Random(42 + n * 101)
            for rep in range(N_REPEATS):
                env = make_env(num_agents=n, max_steps=SIM_MAX_STEPS)
                env.reset()
                place_fully_disconnected(env, rng)

                stats = compute_graph_stats(env)
                assert stats.num_components == stats.num_active, "Expected initial full disconnection"

                steps = 0
                reconnected = False
                while steps < SIM_MAX_STEPS:
                    policy_step(env, policy)
                    steps += 1
                    stats = compute_graph_stats(env)
                    if stats.num_components == 1 and stats.num_active > 0:
                        reconnected = True
                        break

                writer.writerow(
                    [
                        n,
                        rep,
                        int(reconnected),
                        steps,
                        steps * TIMESTEP_SEC,
                    ]
                )


def run_scenario_single_failure(policy: StandaloneRLlibPolicy):
    """
    Scenario B:
      - Start from connected line formation.
      - Immediately kill one interior node to break connectivity.
      - Run until remaining nodes become connected again or SIM_MAX_STEPS is reached.
    """
    out_path = OUTPUT_DIR / "scenario_B_single_failure_reconnect_time.csv"
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "num_agents",
                "repeat",
                "failed_agent",
                "reconnected",
                "steps_to_reconnect",
                "time_to_reconnect_sec",
            ]
        )

        for n in range(max(3, N_MIN), N_MAX + 1):
            rng = random.Random(4242 + n * 13)
            for rep in range(N_REPEATS):
                env = make_env(num_agents=n, max_steps=SIM_MAX_STEPS)
                env.reset()
                place_connected_line(env)

                # Graph should be connected initially
                stats0 = compute_graph_stats(env)
                assert stats0.num_components == 1 and stats0.num_active == n

                failed = kill_random_interior_node(env, rng)
                if failed is None:
                    continue

                steps = 0
                reconnected = False
                while steps < SIM_MAX_STEPS:
                    policy_step(env, policy)
                    steps += 1
                    stats = compute_graph_stats(env)
                    if stats.num_active == 0:
                        break
                    if stats.num_components == 1 and stats.largest_component_size == stats.num_active:
                        reconnected = True
                        break

                writer.writerow(
                    [
                        n,
                        rep,
                        failed,
                        int(reconnected),
                        steps,
                        steps * TIMESTEP_SEC,
                    ]
                )


def run_scenario_steady_state(policy: StandaloneRLlibPolicy):
    """
    Scenario C:
      - Run episodes with random initial state.
      - Collect metrics at step 600:
          * avg reward per step per drone
          * connectivity ratio (largest component / active drones)
          * component count
    """
    horizon = 600
    out_path = OUTPUT_DIR / "scenario_C_steady_state_600.csv"
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "num_agents",
                "repeat",
                "avg_reward_per_step_per_drone",
                "connectivity_ratio_at_600",
                "num_components_at_600",
            ]
        )

        for n in range(N_MIN, N_MAX + 1):
            for rep in range(N_REPEATS):
                env = make_env(num_agents=n, max_steps=SIM_MAX_STEPS)
                env.reset()

                total_reward = 0.0
                total_steps = 0

                for step in range(horizon):
                    _, rewards, terminated, truncated, _ = policy_step(env, policy)
                    total_steps += 1
                    total_reward += sum(rewards.values())
                    if all(terminated.values()) or all(truncated.values()):
                        break

                stats = compute_graph_stats(env)
                num_active = max(1, stats.num_active)
                avg_reward_per_step_per_drone = (
                    total_reward / float(total_steps * num_active) if total_steps > 0 else 0.0
                )

                writer.writerow(
                    [
                        n,
                        rep,
                        avg_reward_per_step_per_drone,
                        stats.connectivity_ratio,
                        stats.num_components,
                    ]
                )


def run_scenario_battery_lifetime(policy: StandaloneRLlibPolicy):
    """
    Scenario D:
      - Run until all drones are dead or SIM_MAX_STEPS is reached.
      - Record, per drone, the step index when its lifetime first hits 0.
    """
    out_path = OUTPUT_DIR / "scenario_D_battery_lifetime.csv"
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "num_agents",
                "repeat",
                "drone_id",
                "death_step",
                "death_time_sec",
            ]
        )

        for n in range(N_MIN, N_MAX + 1):
            for rep in range(N_REPEATS):
                env = make_env(num_agents=n, max_steps=SIM_MAX_STEPS)
                env.reset()
                death_steps: Dict[str, int] = {aid: -1 for aid in env.agents}

                for step in range(SIM_MAX_STEPS):
                    # Mark deaths at this step before stepping again
                    for aid in env.agents:
                        if death_steps[aid] < 0 and env.lifetimes.get(aid, 0.0) <= 0.0:
                            death_steps[aid] = step

                    if all(v >= 0 for v in death_steps.values()):
                        break

                    policy_step(env, policy)

                # Final pass in case some never died
                for aid in env.agents:
                    if death_steps[aid] < 0:
                        death_steps[aid] = SIM_MAX_STEPS

                for aid, dstep in death_steps.items():
                    writer.writerow(
                        [
                            n,
                            rep,
                            aid,
                            dstep,
                            dstep * TIMESTEP_SEC,
                        ]
                    )


def run_scenario_components_time_series_10(policy: StandaloneRLlibPolicy):
    """
    Extra scenario:
      - num_agents fixed at 10
      - Two initial conditions:
          * fully_disconnected: use place_fully_disconnected()
          * random: use env.reset() default placement
      - For each condition, repeat N_REPEATS episodes.
      - At each step up to horizon, record number of components.
    Outputs:
      experiment_results/scenario_components_10_num_components_over_time.csv
    """
    horizon = 600
    out_path = OUTPUT_DIR / "scenario_components_10_num_components_over_time.csv"
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "init_type",
                "num_agents",
                "repeat",
                "step",
                "num_components",
                "num_active",
            ]
        )

        n = 10
        for init_type in ("fully_disconnected", "random"):
            rng = random.Random(10_000 + (0 if init_type == "fully_disconnected" else 1))
            for rep in range(N_REPEATS):
                env = make_env(num_agents=n, max_steps=SIM_MAX_STEPS)
                env.reset()
                if init_type == "fully_disconnected":
                    place_fully_disconnected(env, rng)

                for step in range(horizon):
                    stats = compute_graph_stats(env)
                    writer.writerow(
                        [
                            init_type,
                            n,
                            rep,
                            step,
                            stats.num_components,
                            stats.num_active,
                        ]
                    )


# N values for multi-N components-over-time scenario (4 panels)
COMPONENTS_MULTI_N = [5, 10, 15, 20]


def run_scenario_components_time_series_multi(policy: StandaloneRLlibPolicy):
    """
    Components over time for N = 5, 10, 15, 20.
    Same as run_scenario_components_time_series_10 but for each n in COMPONENTS_MULTI_N.
    Outputs: experiment_results/scenario_components_multi_over_time.csv
    """
    horizon = 600
    out_path = OUTPUT_DIR / "scenario_components_multi_over_time.csv"
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "num_agents",
                "init_type",
                "repeat",
                "step",
                "num_components",
                "num_active",
            ]
        )

        for n in COMPONENTS_MULTI_N:
            for init_type in ("fully_disconnected", "random"):
                rng = random.Random(30_000 + n * 100 + (0 if init_type == "fully_disconnected" else 1))
                for rep in range(N_REPEATS):
                    env = make_env(num_agents=n, max_steps=SIM_MAX_STEPS)
                    env.reset()
                    if init_type == "fully_disconnected":
                        place_fully_disconnected(env, rng)

                    for step in range(horizon):
                        stats = compute_graph_stats(env)
                        writer.writerow(
                            [
                                n,
                                init_type,
                                rep,
                                step,
                                stats.num_components,
                                stats.num_active,
                            ]
                        )
                        _, _, terminated, truncated, _ = policy_step(env, policy)
                        if all(terminated.values()) or all(truncated.values()):
                            break


def run_scenario_components_time_series_multi_fill(
    policy: StandaloneRLlibPolicy,
    run_n_values: List[int] | None = None,
):
    """
    Fill missing (n, init_type) in scenario_components_multi_over_time.csv.
    Keeps existing rows for n not in run_n_values; runs and writes only for n in run_n_values.
    Default run_n_values=[15, 20] to fix missing N=15 random and N=20 both.
    """
    if run_n_values is None:
        run_n_values = [15, 20]
    horizon = 600
    out_path = OUTPUT_DIR / "scenario_components_multi_over_time.csv"
    header = [
        "num_agents",
        "init_type",
        "repeat",
        "step",
        "num_components",
        "num_active",
    ]
    # Keep existing rows for n not in run_n_values
    kept_rows: List[list] = []
    if out_path.exists():
        with out_path.open(newline="", encoding="utf-8", errors="replace") as f:
            content = f.read().replace("\x00", "")
        import io
        reader = csv.reader(io.StringIO(content))
        next(reader, None)  # skip header
        for row in reader:
            if len(row) >= 1:
                try:
                    na = int(row[0])
                    if na not in run_n_values:
                        kept_rows.append(row)
                except (ValueError, TypeError):
                    pass

    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in kept_rows:
            writer.writerow(row)
        for n in sorted(run_n_values):
            if n not in COMPONENTS_MULTI_N:
                continue
            for init_type in ("fully_disconnected", "random"):
                rng = random.Random(30_000 + n * 100 + (0 if init_type == "fully_disconnected" else 1))
                for rep in range(N_REPEATS):
                    env = make_env(num_agents=n, max_steps=SIM_MAX_STEPS)
                    env.reset()
                    if init_type == "fully_disconnected":
                        place_fully_disconnected(env, rng)
                    for step in range(horizon):
                        stats = compute_graph_stats(env)
                        writer.writerow(
                            [
                                n,
                                init_type,
                                rep,
                                step,
                                stats.num_components,
                                stats.num_active,
                            ]
                        )
                        _, _, terminated, truncated, _ = policy_step(env, policy)
                        if all(terminated.values()) or all(truncated.values()):
                            break

    print(f"Filled multi components CSV for N={run_n_values}; kept {len(kept_rows)} existing rows.", flush=True)


def run_scenario_battery_timeseries_10(policy: StandaloneRLlibPolicy):
    """
    Extra scenario:
      - num_agents fixed at 10
      - Two initial conditions:
          * fully_disconnected: use place_fully_disconnected()
          * random: use env.reset() default placement
      - For each condition, repeat N_REPEATS episodes.
      - For each step up to horizon (1200s), record:
          * num_active drones
          * avg battery level (lifetime / BASE_LIFETIME_SEC, averaged over all drones)
          * cumulative collision deaths (count of drones whose death is attributed to collision)

    Outputs:
      experiment_results/scenario_battery_10_over_time.csv
    """
    horizon = 1200
    out_path = OUTPUT_DIR / "scenario_battery_10_over_time.csv"
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "init_type",
                "num_agents",
                "repeat",
                "step",
                "num_active",
                "avg_battery_level",
                "cum_collision_deaths",
            ]
        )

        n = 10
        for init_type in ("fully_disconnected", "random"):
            rng = random.Random(20_000 + (0 if init_type == "fully_disconnected" else 1))
            for rep in range(N_REPEATS):
                env = make_env(num_agents=n, max_steps=SIM_MAX_STEPS)
                env.reset()
                if init_type == "fully_disconnected":
                    place_fully_disconnected(env, rng)

                cum_collision_deaths = 0

                for step in range(horizon):
                    # Snapshot before step for collision attribution
                    prev_lifetimes = {aid: env.lifetimes.get(aid, 0.0) for aid in env.agents}
                    prev_positions = {aid: env.positions[aid].copy() for aid in env.agents}

                    # Record metrics BEFORE the step transition
                    num_active = sum(1 for v in prev_lifetimes.values() if v > 0.0)
                    if num_active == 0:
                        break
                    # Average battery over all drones, including \"dead\" as 0
                    avg_battery = sum(max(0.0, v / BASE_LIFETIME_SEC) for v in prev_lifetimes.values()) / len(
                        prev_lifetimes
                    )
                    writer.writerow(
                        [
                            init_type,
                            n,
                            rep,
                            step,
                            num_active,
                            avg_battery,
                            cum_collision_deaths,
                        ]
                    )

                    # Step the environment
                    _, _, terminated, truncated, _ = policy_step(env, policy)

                    # Attribute new deaths in this step to collision when they occurred within COLLISION_KILL_RADIUS
                    for aid in env.agents:
                        if prev_lifetimes.get(aid, 0.0) > 0.0 and env.lifetimes.get(aid, 0.0) <= 0.0:
                            # Check if at this step the drone was in a hard collision: distance <= COLLISION_KILL_RADIUS
                            for oid in env.agents:
                                if oid == aid:
                                    continue
                                if prev_lifetimes.get(oid, 0.0) <= 0.0:
                                    continue
                                # Use pre-step positions for collision detection approximation
                                d = float(np.linalg.norm(prev_positions[aid] - prev_positions[oid]))
                                if d <= COLLISION_KILL_RADIUS:
                                    cum_collision_deaths += 1
                                    break

                    if all(terminated.values()) or all(truncated.values()):
                        break
                    _, _, terminated, truncated, _ = policy_step(env, policy)
                    if all(terminated.values()) or all(truncated.values()):
                        break


def main():
    print("Loading policy weights...", flush=True)
    policy = load_policy()
    print("Running scenario A (full disconnection → reconnect)...", flush=True)
    run_scenario_full_disconnect(policy)
    print("Running scenario B (single-node failure → reconnect)...", flush=True)
    run_scenario_single_failure(policy)
    print("Running scenario C (steady-state at 600 steps)...", flush=True)
    run_scenario_steady_state(policy)
    print("Running scenario D (battery lifetimes)...", flush=True)
    run_scenario_battery_lifetime(policy)
    print("Running extra components-over-time scenario (n=10, two initial conditions)...", flush=True)
    run_scenario_components_time_series_10(policy)
    print("Running components-over-time for N=5,10,15,20...", flush=True)
    run_scenario_components_time_series_multi(policy)
    print(f"Done. Results written under {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    import sys
    if "--multi-only" in sys.argv:
        policy = load_policy()
        run_scenario_components_time_series_multi(policy)
        print(f"Done. Results written under {OUTPUT_DIR}", flush=True)
    elif "--multi-fill" in sys.argv:
        policy = load_policy()
        run_scenario_components_time_series_multi_fill(policy, run_n_values=[15, 20])
        print(f"Done. Results written under {OUTPUT_DIR}", flush=True)
    else:
        main()

