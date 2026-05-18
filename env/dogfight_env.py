"""3D drone dogfight: two teams with typed drones in asymmetric combat."""

import json
import math
import os
from typing import Any, NamedTuple

import gymnasium as gym
import numpy as np
from ray.rllib.env.multi_agent_env import MultiAgentEnv

# World (axis-aligned box). Horizontal extent; vertical extent (hard floor z=0, ceiling z=FIELD_SIZE_Z).
FIELD_SIZE_XY = 1000.0
FIELD_SIZE_Z = 400.0
FIELD_SIZE = FIELD_SIZE_XY  # legacy alias: horizontal scale for norms / UI
COMM_RANGE = 250.0
CAMERA_RANGE = 200.0
FIRE_RANGE = 150.0
# Guns cannot engage targets closer than this (m).
MIN_FIRE_DISTANCE = 5.0
MAX_SPEED = 30.0  # max horizontal speed in the xy plane
MAX_CLIMB_M_S = 5.0  # max vertical speed |vz|
TIMESTEP_SEC = 0.1
# Red only: max rate of change of horizontal speed and vertical speed (m/s² → m/s per step × TIMESTEP_SEC).
RED_MAX_ACCEL = 5.0
# Elevation cone (half-angle from horizontal toward LOS), degrees.
GUN_ELEVATION_CONE_HALF_DEG = 20.0

BASE_LIFETIME_SEC = 1800.0
ENERGY_COEF_SQ = 0.005
ENERGY_COEF_LIN = -0.05
ENERGY_DRAIN_MULT = 0.65

DRONE_SIZE = 1.0
COLLISION_RADIUS = DRONE_SIZE * 1.5

MAX_AMMO = 50

MAX_TEAM_SIZE = 20
MAX_FRIENDLY_SLOTS = MAX_TEAM_SIZE - 1
MAX_ENEMY_SLOTS = MAX_TEAM_SIZE
# Fixed-capacity multi-target observation (world-normalized xyz + active mask per slot).
MAX_TARGET_SLOTS = 6
TARGET_OBS_DIM = MAX_TARGET_SLOTS * 4

BORDER_MARGIN_XY = FIELD_SIZE_XY * 0.10
BORDER_MARGIN_Z = FIELD_SIZE_Z * 0.10
# Back-compat for imports expecting a single border scale.
BORDER_MARGIN = BORDER_MARGIN_XY

DRONE_TYPES = ("cargo", "armed", "interceptor", "armed_interceptor")
DTYPE_TO_INT = {t: i for i, t in enumerate(DRONE_TYPES)}
NUM_DRONE_TYPES = len(DRONE_TYPES)

def _can_fire(dtype: str) -> bool:
    return dtype in ("armed", "armed_interceptor")

def _can_ram(dtype: str) -> bool:
    return dtype in ("interceptor", "armed_interceptor")

# Own feature dim:
#   [px, py, pz, vx, vy, vz, energy, border_xy, border_z, ammo_frac,
#    is_master, connected_to_master, team_alive_ratio, enemy_alive_ratio,
#    type_one_hot(4),
#    rel toward nav: blue cargo → assigned cylinder axis; red → nearest cargo (lead blend),
#    norm_fire_range_m,
#    target slots: per slot (x/fsx, y/fsy, z/fsz, active) × MAX_TARGET_SLOTS]
_OWN_STATUS_DIM = 8  # energy, border_xy, border_z, ammo, is_master, connected, team_ratio, enemy_ratio
_OWN_CORE_DIM = 3 + 3 + _OWN_STATUS_DIM + NUM_DRONE_TYPES + 3 + 1
OWN_DIM = _OWN_CORE_DIM + TARGET_OBS_DIM
# Objective map slots start after own_core (weapon range + chase hints must stay below this).
OWN_IDX_OBJECTIVE_TAIL_START = _OWN_CORE_DIM
FRIENDLY_DIM = 8
ENEMY_DIM = 8
OWN_IDX_TARGET_REL_X = 3 + 3 + _OWN_STATUS_DIM + NUM_DRONE_TYPES
OWN_IDX_TARGET_REL_Y = OWN_IDX_TARGET_REL_X + 1
OWN_IDX_TARGET_REL_Z = OWN_IDX_TARGET_REL_Y + 1


def _dist(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p2 - p1))


def _horizontal_dist_xy(p1: np.ndarray, p2: np.ndarray) -> float:
    dx = float(p1[0] - p2[0])
    dy = float(p1[1] - p2[1])
    return float(math.hypot(dx, dy))


def _gun_elevation_within_cone(shooter: np.ndarray, target: np.ndarray, half_rad: float) -> bool:
    """True if LOS lies within a narrow cone around the horizontal plane (|elevation| <= half_rad)."""
    dx = float(target[0] - shooter[0])
    dy = float(target[1] - shooter[1])
    dz = float(target[2] - shooter[2])
    dxy = math.hypot(dx, dy)
    if dxy < 1e-3:
        return abs(dz) <= 0.5
    alpha = math.atan2(abs(dz), dxy)
    return alpha <= half_rad + 1e-6


def _better_enemy_track(
    pa: np.ndarray | None, pb: np.ndarray | None, true_pos: np.ndarray
) -> np.ndarray:
    """Pick the position estimate closer to ground truth (fresher / more accurate)."""
    if pa is None:
        return pb.copy()
    if pb is None:
        return pa.copy()
    return pa.copy() if _dist(pa, true_pos) <= _dist(pb, true_pos) else pb.copy()


def _min_dist_over_step(
    a0: np.ndarray, a1: np.ndarray,
    b0: np.ndarray, b1: np.ndarray,
    samples: int = 8,
) -> float:
    """Approximate minimum separation of two agents over one environment step."""
    samples = max(1, int(samples))
    da = a1 - a0
    db = b1 - b0
    best = float("inf")
    for i in range(samples + 1):
        t = i / samples
        pa = a0 + da * t
        pb = b0 + db * t
        d = float(np.linalg.norm(pa - pb))
        if d < best:
            best = d
    return best


def _normalize_angle(a: float) -> float:
    while a > np.pi:
        a -= 2 * np.pi
    while a < -np.pi:
        a += 2 * np.pi
    return float(a)


def _type_one_hot(dtype: str) -> list[float]:
    idx = DTYPE_TO_INT.get(dtype, 0)
    return [1.0 if i == idx else 0.0 for i in range(NUM_DRONE_TYPES)]


class _EpisodeTermSnapshot(NamedTuple):
    """Lifecycle / objective flags for episode termination (shared by step + out-of-band deaths)."""

    convoy_success: bool
    blue_alive: int
    red_alive: int
    blue_cargo_alive: int
    has_convoy_objective: bool
    convoy_fail: bool
    red_eliminated: bool
    blue_eliminated: bool
    done: bool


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

    # Base combat shaping (applied to both teams).
    REWARD_KILL = 10.0
    REWARD_KILL_MASTER = 50.0
    REWARD_TEAM_WIN = 20.0
    REWARD_DEATH = -50.0
    REWARD_CONNECTED = 0.0

    # Asymmetric kill rewards: red is primarily incentivized to destroy blue,
    # while blue killing red is useful but not the main objective.
    BLUE_KILL_MULT = 0.4
    RED_KILL_MULT = 1.8
    # Extra kill reward multiplier when a red *armed* drone scores the elimination.
    RED_ARMED_KILL_MULT = 1.85
    # Penalty on blue tied to movement energy drain (same physics as lifetime); discourages dawdling.
    BLUE_ENERGY_DRAIN_PENALTY = -0.012

    # Convoy / blockade asymmetry:
    # - Blue = convoy. Cargo draws one of several objectives at reset; must reach that target.
    # - Red  = blockade. Full-field sensing + all target locations; guns still use fire_range only.
    # These magnitudes are chosen to be strong but not overwhelmingly larger
    # than kill / team-win rewards once scaled by reward_scale.
    CONVOY_TARGET_RADIUS = 40.0
    # One-time individual reward for the cargo drone that reaches its assigned target.
    REWARD_CARGO_ARRIVAL_SUCCESS = 640.0
    REWARD_CARGO_KILL_RED = 48.0           # extra for red when killing blue cargo
    REWARD_CONVOY_FAIL_RED_TEAM = 50.0     # red team bonus on convoy failure
    REWARD_CONVOY_FAIL_BLUE_TEAM = -50.0   # blue team penalty on convoy failure
    # Cargo objective shaping: strongly prioritize closing distance to assigned target.
    # Reward scales with meters closed per step (capped in step logic).
    REWARD_CARGO_PROGRESS_PER_M = 1.3
    # Small bonus when velocity is aligned with target direction.
    REWARD_CARGO_APPROACH_PER_STEP = 0.15
    # Penalty when cargo is not moving toward objective this step.
    REWARD_CARGO_NOT_TOWARD_PENALTY = -0.22
    # Additional penalty per meter moved away from target (capped in step logic).
    REWARD_CARGO_AWAY_PER_M = -0.9
    # Scripted blue behavior + minimal red shaping toward intercepting cargo.
    BLUE_SCRIPT_SPEED_MIN = 10.0
    BLUE_SCRIPT_SPEED_MAX = 22.0
    # Sparse / terminal reds objective (convoy intercepted vs escaped) unchanged below.
    REWARD_RED_CARGO_ESCAPE_PENALTY = -120.0
    REWARD_RED_INTERCEPT_SUCCESS = 120.0
    REWARD_RED_DEATH = -22.0
    # Dense: reduce 3D distance to nearest live cargo (cap per step); small slack when not
    # closing; bonus in gun-range annulus. Altitude/cut-off/time/velocity gates removed —
    # 3D closure already couples horizontal + vertical pursuit.
    REWARD_RED_INTERCEPT_PROGRESS_PER_M = 1.05
    REWARD_RED_NO_CLOSURE_STEP = -0.11
    RED_CLOSURE_PROGRESS_CAP_M = 6.0
    REWARD_RED_IN_RANGE_BONUS = 0.16
    # Terminal-pursuit assist: when XY-close but altitude-misaligned, prioritize
    # vertical alignment instead of wide lateral peel-away.
    RED_CLOSE_ALTITUDE_ALIGN_DXY_M = 120.0
    RED_CLOSE_ALTITUDE_ALIGN_ERR_M = 10.0
    RED_CLOSE_ALTITUDE_SPEED_CAP_FRAC = 0.28
    RED_CLOSE_ALTITUDE_MAX_HEADING_NORM = 0.22
    # Default intercept lead (seconds): blend target toward cargo velocity × time when computing
    # pursuit reference for action smoothing / urgency (helps when convoy moves toward objectives).
    RED_PURSUIT_LEAD_SEC = 0.55

    # Keys for cumulative_reward_breakdown (viz / tooltip only). Keep legacy keys
    # so existing UI consumers remain backward compatible.
    _REWARD_BREAKDOWN_KEYS = (
        "death",
        "enemy_kill",
        "cargo_kill_bonus",
        "cargo_progress",
        "blue_energy",
        "comm_bonus",
        "cargo_arrival_success",
        "on_blue_success_red",
        "convoy_fail_red",
        "convoy_fail_blue",
        "elimination_win",
        "search_patrol",
        "interceptor_ram_chase",
        "red_chase_blue",
    )

    def __init__(self, config: dict | None = None):
        super().__init__()
        config = config or {}
        self.max_steps = int(config.get("max_steps", 500))
        self.field_size_x = float(config.get("field_size_x", FIELD_SIZE_XY))
        self.field_size_y = float(config.get("field_size_y", FIELD_SIZE_XY))
        self.field_size_z = float(config.get("field_size_z", FIELD_SIZE_Z))
        # Horizontal norm scale (legacy `field_size` for reward / obs scaling).
        self.field_size = float(config.get("field_size", max(self.field_size_x, self.field_size_y)))
        # True 3D arena scale for distance normalization and full-volume sensing.
        self.field_size_diag = float(
            np.hypot(np.hypot(self.field_size_x, self.field_size_y), self.field_size_z)
        )
        self.gun_cone_half_rad = float(
            config.get("gun_cone_half_rad", math.radians(GUN_ELEVATION_CONE_HALF_DEG))
        )
        self.comm_range = config.get("comm_range", COMM_RANGE)
        self.camera_range = config.get("camera_range", CAMERA_RANGE)
        self.fire_range = config.get("fire_range", FIRE_RANGE)
        self.min_fire_distance = float(config.get("min_fire_distance", MIN_FIRE_DISTANCE))
        self.max_speed = float(config.get("max_speed", MAX_SPEED))
        # Optional asymmetric speed cap: useful for training red-only speed advantage
        # without affecting simulation defaults.
        self.red_max_speed = float(config.get("red_max_speed", self.max_speed))
        self.red_max_accel = float(config.get("red_max_accel", RED_MAX_ACCEL))
        # Training knobs to prevent red policy from collapsing to near-stationary behavior.
        self.red_min_speed_frac = float(np.clip(config.get("red_min_speed_frac", 0.0), 0.0, 1.0))
        self.red_fire_stops_movement = bool(config.get("red_fire_stops_movement", True))
        # Fire-action trigger thresholds. Lower red threshold helps reduce "in-range hesitation".
        self.fire_threshold = float(np.clip(config.get("fire_threshold", 0.5), 0.0, 1.0))
        self.red_fire_threshold = float(np.clip(config.get("red_fire_threshold", 0.25), 0.0, 1.0))
        # Red action filtering: smooth enough to avoid twitching, but agile under pursuit pressure.
        # `red_action_smoothing` is kept as backward-compatible alias for base value.
        base_smooth = float(np.clip(config.get("red_action_smoothing", 0.22), 0.0, 0.98))
        self.red_action_smoothing = base_smooth
        self.red_action_smoothing_urgent = float(
            np.clip(config.get("red_action_smoothing_urgent", 0.011), 0.0, 0.95)
        )
        # Tiny command deadband to ignore noise-scale policy dithering.
        self.red_action_deadband = float(np.clip(config.get("red_action_deadband", 0.015), 0.0, 0.25))
        # Keep climb more responsive than heading/throttle when altitude mismatch is large.
        self.red_action_deadband_climb = float(np.clip(config.get("red_action_deadband_climb", 0.01), 0.0, 0.25))
        self.red_close_altitude_align_dxy_m = float(
            config.get("red_close_altitude_align_dxy_m", self.RED_CLOSE_ALTITUDE_ALIGN_DXY_M)
        )
        self.red_close_altitude_align_err_m = float(
            config.get("red_close_altitude_align_err_m", self.RED_CLOSE_ALTITUDE_ALIGN_ERR_M)
        )
        self.red_close_altitude_speed_cap_frac = float(np.clip(
            config.get("red_close_altitude_speed_cap_frac", self.RED_CLOSE_ALTITUDE_SPEED_CAP_FRAC), 0.05, 1.0
        ))
        self.red_close_altitude_max_heading_norm = float(np.clip(
            config.get("red_close_altitude_max_heading_norm", self.RED_CLOSE_ALTITUDE_MAX_HEADING_NORM), 0.02, 1.0
        ))
        # Predictive pursuit: aim slightly ahead of cargo using its velocity (reduces lag vs straight-line convoy).
        # Set to 0 to disable (legacy pure geometric pursuit for smoothing urgencies only).
        self.red_pursuit_lead_sec = float(max(0.0, config.get("red_pursuit_lead_sec", self.RED_PURSUIT_LEAD_SEC)))
        # When radial closure is negative (cargo opening range / passing), widen lead distance cap.
        self.red_pursuit_lead_frac_neutral = float(
            np.clip(config.get("red_pursuit_lead_frac_neutral", 0.45), 0.12, 0.98)
        )
        self.red_pursuit_lead_frac_extra_bad_closure = float(
            np.clip(config.get("red_pursuit_lead_frac_extra_bad_closure", 0.55), 0.0, 1.75)
        )
        self.red_pursuit_lead_opening_ref_mps = float(
            max(2.5, float(config.get("red_pursuit_lead_opening_ref_mps", 9.0)))
        )
        # Do not freeze for aimed fire when pursuit geometry demands maneuver.
        self.red_fire_stop_min_closure_mps = float(config.get("red_fire_stop_min_closure_mps", -1.65))
        self.red_fire_stop_max_heading_err = float(
            np.clip(config.get("red_fire_stop_max_heading_err", 0.36), 0.06, 0.98)
        )
        self.red_chase_urgency_opening_boost_scale = float(
            np.clip(config.get("red_chase_urgency_opening_boost_scale", 0.72), 0.0, 2.5)
        )
        # Skip tight altitude-terminal caps when we need lateral chase (cargo passed / cross-track).
        self.red_alt_cap_skip_heading_err = float(
            np.clip(config.get("red_alt_cap_skip_heading_err", 0.34), 0.08, 0.98)
        )
        self.red_alt_cap_skip_closure_mps = float(config.get("red_alt_cap_skip_closure_mps", -0.35))
        # Pursuit geometry: stronger response when cargo cuts across LOS / bearing jumps.
        self.red_turn_assist_enabled = bool(config.get("red_turn_assist_enabled", True))
        self.red_turn_assist_heading_err_floor = float(
            np.clip(config.get("red_turn_assist_heading_err_floor", 0.04), 0.0, 0.95)
        )
        self.red_turn_assist_heading_err_span = float(
            max(1e-3, float(config.get("red_turn_assist_heading_err_span", 0.24)))
        )
        self.red_turn_assist_curve_power = float(
            np.clip(config.get("red_turn_assist_curve_power", 1.45), 1.0, 5.0)
        )
        self.red_turn_gain_heading_err_scale = float(
            np.clip(config.get("red_turn_gain_heading_err_scale", 0.78), 0.0, 3.0)
        )
        self.red_turn_gain_max_multiplier = float(
            np.clip(config.get("red_turn_gain_max_multiplier", 1.88), 1.0, 3.0)
        )
        self.red_heading_deadband_shrink_gain = float(
            np.clip(config.get("red_heading_deadband_shrink_gain", 3.4), 0.0, 12.0)
        )
        self.red_heading_deadband_min_scale = float(
            np.clip(config.get("red_heading_deadband_min_scale", 0.045), 0.01, 1.0)
        )
        self.red_bearing_shift_scale_rad = float(
            max(0.05, float(config.get("red_bearing_shift_scale_rad", 0.17)))
        )
        self.red_cross_track_urgency_scale = float(
            np.clip(config.get("red_cross_track_urgency_scale", 0.76), 0.0, 2.5)
        )
        self.red_cross_track_ref_mps = float(
            max(1.0, float(config.get("red_cross_track_ref_mps", 11.0)))
        )
        # Max yaw per control step (policy cmd ±1 saturates turn). Raised vs π/2 for sharp direction changes.
        self.red_max_turn_rad_step = float(
            np.clip(
                float(config.get("red_max_turn_rad_step", math.pi * 2.0 / 2.58)),
                math.radians(48.0),
                math.radians(158.0),
            )
        )
        self.red_chase_urgency_alpha_gain = float(
            np.clip(float(config.get("red_chase_urgency_alpha_gain", 1.22)), 1.0, 2.0)
        )
        self.max_climb_m_s = float(config.get("max_climb_m_s", MAX_CLIMB_M_S))
        self.base_lifetime_sec = float(config.get("base_lifetime_sec", BASE_LIFETIME_SEC))
        self.reward_scale = float(config.get("reward_scale", 1.0))
        self._curriculum_enabled = bool(config.get("curriculum_enabled", False))
        self._curriculum_file = str(config.get("curriculum_file") or "")
        # Steps of collision immunity after wall contact/clipping.
        self.wall_contact_grace_steps = int(config.get("wall_contact_grace_steps", 2))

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
        # Allow asymmetric team sizes for simulation/training.
        blue_team_size = int(config.get("blue_team_size", default_ts))
        red_team_size = int(config.get("red_team_size", default_ts))

        # If a fixed composition was provided (and no explicit team sizes),
        # derive the team sizes from those totals independently.
        has_explicit_team_sizes = ("team_size" in config) or ("blue_team_size" in config) or ("red_team_size" in config)
        if comp and not self._randomize_composition and not has_explicit_team_sizes:
            blue_total = sum(int(blue_comp.get(t, 0)) for t in DRONE_TYPES)
            red_total = sum(int(red_comp.get(t, 0)) for t in DRONE_TYPES)
            blue_team_size = blue_total
            red_team_size = red_total

        # Allow single-drone teams so simulation composition matches UI (e.g. 1 cargo only).
        self.blue_team_size = max(1, min(MAX_TEAM_SIZE, blue_team_size))
        self.red_team_size = max(1, min(MAX_TEAM_SIZE, red_team_size))
        # Keep a backwards-compatible alias for any older call sites.
        self.team_size = max(self.blue_team_size, self.red_team_size)

        # Fixed IDs for RLlib stability.
        self.blue_ids = [f"blue_{i}" for i in range(self.blue_team_size)]
        self.red_ids = [f"red_{i}" for i in range(self.red_team_size)]

        self.drone_types: dict[str, str] = {}

        # Multi-objective convoy: `num_targets` active slots in target_positions[:, :].
        self.num_targets = max(2, min(MAX_TARGET_SLOTS, int(config.get("num_targets", 3))))
        self._min_target_separation_m = float(config.get("min_target_separation_m", 130.0))
        self.target_positions = np.zeros((MAX_TARGET_SLOTS, 3), dtype=np.float32)
        # Back-compat: mirrors objective 0 for older UI / server hooks.
        self.target_pos: np.ndarray | None = None
        self._blue_cargo_ids: list[str] = []
        # Per-blue-agent previous distance to its pursuit goal (cargo = assigned target; escort = nearest cargo goal).
        self._prev_target_dist: dict[str, float] = {}
        self._cargo_goal_idx: dict[str, int] = {}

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
        # [throttle 0–1, heading delta -1..1, climb -1..1 → vz, fire 0–1]
        self._act_space = gym.spaces.Box(
            low=np.array([0.0, -1.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        )

        self.observation_space = self._obs_space
        self.action_space = self._act_space
        self.observation_spaces = {a: self._obs_space for a in self.possible_agents}
        self.action_spaces = {a: self._act_space for a in self.possible_agents}

        self.positions: dict[str, np.ndarray] = {}
        self.velocities: dict[str, np.ndarray] = {}
        self.lifetimes: dict[str, float] = {}
        self.ammo: dict[str, int] = {}
        self.known_enemies: dict[str, dict[str, np.ndarray]] = {}
        self.known_friendlies: dict[str, dict[str, np.ndarray]] = {}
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
        self._cumulative_reward_breakdown: dict[str, dict[str, float]] = {}
        self._wall_contact_grace: dict[str, int] = {}
        self._blue_script_speed: dict[str, float] = {}
        self._prev_red_cargo_dist: dict[str, float] = {}
        self._prev_red_focus_cargo: dict[str, str] = {}
        self._prev_red_actions: dict[str, np.ndarray] = {}
        self._prev_red_target_u: dict[str, np.ndarray] = {}
        self._kpi_log_path = str(config.get("kpi_log_path") or "")
        self._kpi_steps_total = 0
        self._kpi_steps_cargo_in_range = 0
        self._kpi_min_red_cargo_dist_sum = 0.0
        self._kpi_min_red_cargo_dist_count = 0
        # Optional training mode: vary active blue cargo count each episode.
        self._random_blue_cargo_each_episode = bool(config.get("random_blue_cargo_each_episode", False))
        rb_min = int(config.get("random_blue_cargo_min", 1))
        rb_max = int(config.get("random_blue_cargo_max", max(1, self.blue_team_size)))
        self._random_blue_cargo_min = max(1, rb_min)
        self._random_blue_cargo_max = max(self._random_blue_cargo_min, rb_max)

    def _empty_reward_breakdown(self) -> dict[str, float]:
        return {k: 0.0 for k in self._REWARD_BREAKDOWN_KEYS}

    def _bump_reward_breakdown(self, aid: str, key: str, amount: float) -> None:
        if aid not in self._cumulative_reward_breakdown:
            self._cumulative_reward_breakdown[aid] = self._empty_reward_breakdown()
        self._cumulative_reward_breakdown[aid][key] += float(amount)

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

    def _max_speed_for(self, aid: str) -> float:
        if self._team_of(aid) == "red":
            return float(max(1e-6, self.red_max_speed))
        return float(max(1e-6, self.max_speed))

    def _fire_threshold_for(self, aid: str) -> float:
        if self._team_of(aid) == "red":
            return float(self.red_fire_threshold)
        return float(self.fire_threshold)

    def _red_chase_signals_for_live_cargo(
        self, aid: str, live_cargo: list[str]
    ) -> dict[str, Any] | None:
        """
        Nearest-live-cargo pursuit geometry including velocity-lead blending.
        Shared by conditional fire-stop, adaptive lead, smoothing urgency, and alt caps.
        """
        if not live_cargo or not self._is_alive(aid):
            return None
        STOPPED_TH = 0.01
        myp_now = self.positions[aid]
        v_now = self.velocities.get(aid, np.zeros(3, dtype=np.float32))
        nearest_cid = min(live_cargo, key=lambda cid: _dist(myp_now, self.positions[cid]))
        nearest_pos = self.positions[nearest_cid]
        d_near = float(_dist(myp_now, nearest_pos))
        vec = (nearest_pos - myp_now).astype(np.float32, copy=False)
        c_vel = self.velocities.get(nearest_cid, np.zeros(3, dtype=np.float32))
        lead_sec = float(self.red_pursuit_lead_sec)
        if lead_sec > 0.0:
            c_speed = float(np.linalg.norm(c_vel))
            if c_speed > 0.2:
                dn_pre = float(np.linalg.norm(vec))
                if dn_pre > 1e-6:
                    v_rad_pre = float(np.dot(v_now, vec / dn_pre))
                    opening = max(0.0, float(-v_rad_pre))
                    # Widen intercept lead when cargo opens range (pass/cross geometries).
                    open_w = float(
                        np.clip(opening / max(float(self.red_pursuit_lead_opening_ref_mps), 1e-3), 0.0, 1.0)
                    )
                    base_span = float(self.red_pursuit_lead_frac_neutral) + float(
                        self.red_pursuit_lead_frac_extra_bad_closure
                    ) * open_w
                    max_lead_dist = base_span * max(d_near, 8.0)
                    tau_fg = min(lead_sec, max_lead_dist / max(c_speed, 1e-3))
                    vec_lead = (nearest_pos + c_vel * float(tau_fg)) - myp_now
                    if float(np.linalg.norm(vec_lead)) > 1e-3:
                        vec = vec_lead.astype(np.float32, copy=False)
        dn = float(np.linalg.norm(vec))
        dn = max(dn, 1e-6)
        u = (vec / dn).astype(np.float32, copy=False)
        v_rad_now = float(np.dot(v_now, u))
        if float(np.linalg.norm(v_now[:2])) > STOPPED_TH:
            cur_heading = float(np.arctan2(float(v_now[1]), float(v_now[0])))
        else:
            cur_heading = float(self._last_heading.get(aid, 0.0))
        target_heading_xy = float(math.atan2(float(vec[1]), float(vec[0])))
        heading_err = abs(_normalize_angle(target_heading_xy - cur_heading)) / math.pi
        dxy_near = float(_horizontal_dist_xy(myp_now, nearest_pos))
        alt_err_near = abs(float(nearest_pos[2] - myp_now[2]))
        u_xy = np.array([float(u[0]), float(u[1])], dtype=np.float64)
        c_xy = np.array([float(c_vel[0]), float(c_vel[1])], dtype=np.float64)
        un_xy = float(np.linalg.norm(u_xy))
        if un_xy > 1e-6:
            lateral_pass_mps = abs(float((c_xy[0] * u_xy[1] - c_xy[1] * u_xy[0]) / un_xy))
        else:
            lateral_pass_mps = float(np.linalg.norm(c_xy))
        return {
            "vec": vec,
            "u": u,
            "d_near": d_near,
            "v_rad_now": v_rad_now,
            "heading_err": heading_err,
            "target_heading_xy": target_heading_xy,
            "lateral_pass_mps": lateral_pass_mps,
            "nearest_pos": nearest_pos,
            "nearest_cid": nearest_cid,
            "c_vel": c_vel,
            "dxy_near": dxy_near,
            "alt_err_near": alt_err_near,
            "opening_mps": max(0.0, float(-v_rad_now)),
        }

    def _clip_to_box(self, p: np.ndarray) -> np.ndarray:
        return np.clip(
            p.astype(np.float32),
            [0.0, 0.0, 0.0],
            [self.field_size_x, self.field_size_y, self.field_size_z],
            dtype=np.float32,
        )

    def _closest_on_cylinder_axis(self, target_row: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """Closest point on the target's vertical axis to `pos` (cylinder objective)."""
        return np.array(
            [float(target_row[0]), float(target_row[1]), float(pos[2])],
            dtype=np.float32,
        )

    def _closest_on_assigned_cylinder(self, cid: str, pos: np.ndarray) -> np.ndarray | None:
        g = self._cargo_assigned_goal(cid)
        if g is None:
            return None
        return self._closest_on_cylinder_axis(g, pos)

    def _aim_direction_unit(self, aid: str) -> np.ndarray:
        """Unit direction for gun muzzle / bullet trace (3D velocity or horizontal heading)."""
        v = self.velocities.get(aid, np.zeros(3, dtype=np.float32))
        vn = float(np.linalg.norm(v))
        if vn > 0.01:
            return (v / vn).astype(np.float32)
        h = float(self._last_heading.get(aid, 0.0))
        return np.array([math.cos(h), math.sin(h), 0.0], dtype=np.float32)

    def _fire_trace_end_world(self, aid: str) -> np.ndarray:
        """World point at fire_range along aim direction (for UI when no target)."""
        pos = self.positions[aid]
        d = self._aim_direction_unit(aid)
        end = pos + d * float(self.fire_range)
        return self._clip_to_box(end)

    def _gun_hit_probability(self, dist_m: float) -> float:
        """Linear hit chance: 100% at min_fire_distance, 10% at fire_range; no shot if closer or farther."""
        lo = float(self.min_fire_distance)
        hi = float(self.fire_range)
        if hi <= lo:
            return 0.0
        if dist_m <= lo or dist_m > hi:
            return 0.0
        t = (dist_m - lo) / (hi - lo)
        return float(max(0.0, min(1.0, 1.0 - 0.9 * t)))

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

    def apply_external_deaths(self, drone_ids: list[str], record_events: bool = True) -> None:
        """
        Apply out-of-band kills (e.g. paused/manual kill from server) and update
        death-related invariants that are normally handled in step():
        - zero lifetime/velocity
        - prune dead enemy tracks
        - master succession
        """
        if not drone_ids:
            return
        killed_now: list[str] = []
        for aid in drone_ids:
            if aid not in self.lifetimes:
                continue
            if not self._is_alive(aid):
                continue
            self.lifetimes[aid] = 0.0
            self.velocities[aid] = np.zeros(3, dtype=np.float32)
            killed_now.append(aid)
        if not killed_now:
            return
        # Keep intel/known-track state consistent for immediate UI snapshots.
        self._prune_dead_enemy_tracks()
        # Ensure dead masters are replaced immediately (without waiting for next step()).
        if self.blue_master and not self._is_alive(self.blue_master):
            old_master = self.blue_master
            self._promote_master("blue")
            if record_events and self.blue_master and self.blue_master != old_master:
                self._step_events.append({"type": "master_change", "team": "blue", "new_master": self.blue_master})
        if self.red_master and not self._is_alive(self.red_master):
            old_master = self.red_master
            self._promote_master("red")
            if record_events and self.red_master and self.red_master != old_master:
                self._step_events.append({"type": "master_change", "team": "red", "new_master": self.red_master})

        snap = self._termination_snapshot()
        self._finalize_episode_outcome(snap, rewards=None)

    def _termination_snapshot(self) -> _EpisodeTermSnapshot:
        blue_alive = sum(1 for a in self.blue_ids if self._is_alive(a))
        red_alive = sum(1 for a in self.red_ids if self._is_alive(a))

        convoy_success = False
        if self._blue_cargo_ids:
            for cid in self._blue_cargo_ids:
                if not self._is_alive(cid):
                    continue
                gaxis = self._cargo_assigned_goal(cid)
                if gaxis is None:
                    continue
                p = self.positions[cid]
                if _horizontal_dist_xy(p, gaxis) <= self.CONVOY_TARGET_RADIUS:
                    convoy_success = True
                    break

        blue_cargo_alive = sum(1 for cid in self._blue_cargo_ids if self._is_alive(cid))
        has_convoy_objective = bool(self._blue_cargo_ids)
        convoy_fail = (self._blue_cargo_ids and blue_cargo_alive == 0) or blue_alive == 0
        red_eliminated = red_alive == 0
        blue_eliminated = blue_alive == 0

        done = (
            self._step_count >= self.max_steps
            or convoy_success
            or convoy_fail
            or red_eliminated
            or (red_eliminated and not has_convoy_objective)
            or blue_eliminated
        )
        return _EpisodeTermSnapshot(
            convoy_success=convoy_success,
            blue_alive=blue_alive,
            red_alive=red_alive,
            blue_cargo_alive=blue_cargo_alive,
            has_convoy_objective=has_convoy_objective,
            convoy_fail=convoy_fail,
            red_eliminated=red_eliminated,
            blue_eliminated=blue_eliminated,
            done=done,
        )

    def _finalize_episode_outcome(
        self, snap: _EpisodeTermSnapshot, rewards: dict[str, float] | None
    ) -> None:
        """Set _game_over / _winner from lifecycle flags. Optional rewards dict for RL terminal bonuses."""
        if self._game_over or not snap.done:
            return

        convoy_success = snap.convoy_success
        blue_alive = snap.blue_alive
        red_alive = snap.red_alive
        blue_cargo_alive = snap.blue_cargo_alive
        has_convoy_objective = snap.has_convoy_objective
        convoy_fail = snap.convoy_fail
        red_eliminated = snap.red_eliminated
        blue_eliminated = snap.blue_eliminated

        def _red_ids_for_terminal_bonus() -> list[str]:
            reds = [aid for aid in self.red_ids if self._is_alive(aid)]
            if rewards is None:
                return reds
            return [aid for aid in reds if aid in rewards]

        if convoy_success:
            self._game_over = True
            self._winner = "blue"
            red_alive_ids = _red_ids_for_terminal_bonus()
            if rewards is not None and red_alive_ids:
                br_amt = (self.REWARD_RED_CARGO_ESCAPE_PENALTY / float(len(red_alive_ids))) * self.reward_scale
                for aid in red_alive_ids:
                    rewards[aid] += br_amt
                    self._bump_reward_breakdown(aid, "on_blue_success_red", br_amt)
        elif red_eliminated and not blue_eliminated and not convoy_success and not has_convoy_objective:
            # Elimination win: must run before convoy_fail so escorts clearing the field
            # after cargo loss still count as blue winning the engagement.
            self._game_over = True
            self._winner = "blue"
        elif red_eliminated and not blue_eliminated and not convoy_success and has_convoy_objective:
            # Reds wiped out before intercepting convoy.
            self._game_over = True
            self._winner = "blue"
        elif blue_eliminated and red_eliminated:
            self._game_over = True
            self._winner = "draw"
        elif convoy_fail and (blue_eliminated or blue_cargo_alive == 0) and not red_eliminated:
            # Convoy / team eliminated while reds still live — red wins the episode.
            self._game_over = True
            self._winner = "red"
            red_alive_ids = _red_ids_for_terminal_bonus()
            if rewards is not None and red_alive_ids:
                fr_amt = (self.REWARD_RED_INTERCEPT_SUCCESS / float(len(red_alive_ids))) * self.reward_scale
                for aid in red_alive_ids:
                    rewards[aid] += fr_amt
                    self._bump_reward_breakdown(aid, "convoy_fail_red", fr_amt)
        elif self._step_count >= self.max_steps and not convoy_success:
            # Time-limit miss counts as convoy failure pressure:
            # blue should learn to commit to the objective instead of orbiting.
            self._game_over = True
            if self._blue_cargo_ids:
                self._winner = "red" if red_alive > 0 else "draw"
            else:
                # No convoy slot: treat horizon as a stalemate, not an automatic red win.
                if blue_alive > 0 and red_alive > 0:
                    self._winner = "draw"
                elif blue_alive > 0:
                    self._winner = "blue"
                elif red_alive > 0:
                    self._winner = "red"
                else:
                    self._winner = "draw"

    def _cargo_assigned_goal(self, cid: str) -> np.ndarray | None:
        ti = self._cargo_goal_idx.get(cid)
        if ti is None or ti < 0 or ti >= self.num_targets:
            return None
        return self.target_positions[ti]

    def _nearest_escort_goal_point(self, pos: np.ndarray) -> np.ndarray | None:
        """Nearest point on any live cargo's assigned cylinder axis (for blue escort pursuit)."""
        best: np.ndarray | None = None
        best_d = float("inf")
        for cid in self._blue_cargo_ids:
            if not self._is_alive(cid):
                continue
            c = self._closest_on_assigned_cylinder(cid, pos)
            if c is None:
                continue
            d = _dist(pos, c)
            if d < best_d:
                best_d = d
                best = c
        return best

    def _own_target_obs_tail(self) -> np.ndarray:
        out = np.zeros((TARGET_OBS_DIM,), dtype=np.float32)
        fsx = max(float(self.field_size_x), 1e-6)
        fsy = max(float(self.field_size_y), 1e-6)
        fsz = max(float(self.field_size_z), 1e-6)
        k = 0
        for i in range(MAX_TARGET_SLOTS):
            if i < self.num_targets:
                tp = self.target_positions[i]
                out[k] = float(tp[0]) / fsx
                out[k + 1] = float(tp[1]) / fsy
                out[k + 2] = float(tp[2]) / fsz
                out[k + 3] = 1.0
            k += 4
        return out

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        # Only red agents are controlled/trained; blues are scripted.
        self.agents = self.red_ids.copy()
        self._step_count = 0
        self._game_over = False
        self._winner = None
        self._step_events = []

        rng = np.random.default_rng(seed)

        fx = float(self.field_size_x)
        fy = float(self.field_size_y)
        fz = float(self.field_size_z)
        fs_xy = max(fx, fy)
        spawn_margin = fs_xy * 0.04
        # Spawn teams in compact edge "mini quadrants" (25% x 25%) in opposite corners
        # so starts are tighter while still leaving a large center separation gap.
        mini_frac = 0.25
        left_x_max = fx * mini_frac
        right_x_min = fx * (1.0 - mini_frac)
        low_y_max = fy * mini_frac
        high_y_min = fy * (1.0 - mini_frac)
        # Randomize which diagonal to keep maps varied while preserving separation.
        use_primary_diag = bool(rng.integers(0, 2))

        def _quarter_xy(team: str) -> tuple[tuple[float, float], tuple[float, float]]:
            if use_primary_diag:
                # blue: bottom-left mini quadrant, red: top-right mini quadrant
                if team == "blue":
                    x0, x1 = spawn_margin, left_x_max - spawn_margin
                    y0, y1 = spawn_margin, low_y_max - spawn_margin
                else:
                    x0, x1 = right_x_min + spawn_margin, fx - spawn_margin
                    y0, y1 = high_y_min + spawn_margin, fy - spawn_margin
            else:
                # blue: top-left mini quadrant, red: bottom-right mini quadrant
                if team == "blue":
                    x0, x1 = spawn_margin, left_x_max - spawn_margin
                    y0, y1 = high_y_min + spawn_margin, fy - spawn_margin
                else:
                    x0, x1 = right_x_min + spawn_margin, fx - spawn_margin
                    y0, y1 = spawn_margin, low_y_max - spawn_margin
            # Keep ranges valid for small maps.
            if x1 <= x0:
                x0, x1 = spawn_margin, max(spawn_margin + 1.0, fx - spawn_margin)
            if y1 <= y0:
                y0, y1 = spawn_margin, max(spawn_margin + 1.0, fy - spawn_margin)
            return (x0, x1), (y0, y1)

        (bx0, bx1), (by0, by1) = _quarter_xy("blue")
        # Keep all targets out of blue home quarter so convoy always traverses the map.
        def _target_allowed_xy(x: float, y: float) -> bool:
            in_blue_home = (bx0 <= x <= bx1) and (by0 <= y <= by1)
            return not in_blue_home

        margin_xy = max(5.0, float(self.CONVOY_TARGET_RADIUS))
        margin_z = max(8.0, float(BORDER_MARGIN_Z) * 0.05)
        min_sep = max(float(self._min_target_separation_m), margin_xy * 2)
        def _sample_targets(blue_cargo_positions_xy: list[np.ndarray]) -> list[np.ndarray]:
            """
            Sample objective targets. If cargo positions are provided, enforce that
            each target is at least half the field edge away from every blue cargo.
            """
            min_target_from_blue = 0.5 * min(float(fx), float(fy))
            placed: list[np.ndarray] = []
            for _attempt in range(2000):
                if len(placed) >= self.num_targets:
                    break
                cand = np.array(
                    [
                        float(rng.uniform(margin_xy, fx - margin_xy)),
                        float(rng.uniform(margin_xy, fy - margin_xy)),
                        float(rng.uniform(margin_z, fz - margin_z)),
                    ],
                    dtype=np.float32,
                )
                if not _target_allowed_xy(float(cand[0]), float(cand[1])):
                    continue
                if blue_cargo_positions_xy:
                    far_enough = all(
                        _horizontal_dist_xy(cand, bp) >= min_target_from_blue
                        for bp in blue_cargo_positions_xy
                    )
                    if not far_enough:
                        continue
                ok = all(_horizontal_dist_xy(cand, p) >= min_sep * 0.85 for p in placed)
                if ok:
                    placed.append(cand)

            fill_attempts = 0
            while len(placed) < self.num_targets and fill_attempts < 8000:
                fill_attempts += 1
                cand = np.array(
                    [
                        float(rng.uniform(margin_xy, fx - margin_xy)),
                        float(rng.uniform(margin_xy, fy - margin_xy)),
                        float(rng.uniform(margin_z, fz - margin_z)),
                    ],
                    dtype=np.float32,
                )
                if not _target_allowed_xy(float(cand[0]), float(cand[1])):
                    continue
                if blue_cargo_positions_xy:
                    far_enough = all(
                        _horizontal_dist_xy(cand, bp) >= min_target_from_blue
                        for bp in blue_cargo_positions_xy
                    )
                    if not far_enough:
                        continue
                placed.append(cand)

            if len(placed) < self.num_targets:
                (rx0, rx1), (ry0, ry1) = _quarter_xy("red")
                while len(placed) < self.num_targets:
                    cand = np.array(
                        [
                            float(rng.uniform(rx0, rx1)),
                            float(rng.uniform(ry0, ry1)),
                            float(rng.uniform(margin_z, fz - margin_z)),
                        ],
                        dtype=np.float32,
                    )
                    if blue_cargo_positions_xy:
                        far_enough = all(
                            _horizontal_dist_xy(cand, bp) >= min_target_from_blue
                            for bp in blue_cargo_positions_xy
                        )
                        if not far_enough:
                            continue
                    placed.append(cand)
            return placed[: self.num_targets]

        # Initial target sample; after cargo spawn we re-check against cargo distance
        # requirement and resample if needed.
        placed = _sample_targets([])
        self.target_positions[:] = 0.0
        for i, p in enumerate(placed):
            self.target_positions[i] = p
        self.target_pos = self.target_positions[0].copy()

        self.blue_master = self.blue_ids[0] if self.blue_ids else ""
        self.red_master = self.red_ids[0] if self.red_ids else ""

        def _normalize_counts(counts: dict[str, int], target_team_size: int) -> dict[str, int]:
            out = {t: int(counts.get(t, 0)) for t in DRONE_TYPES}
            total = sum(out.values())
            if total < target_team_size:
                out["armed"] += (target_team_size - total)
            elif total > target_team_size:
                overflow = total - target_team_size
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
            blue_counts = rng.multinomial(self.blue_team_size, self._randomize_type_probs)
            red_counts = rng.multinomial(self.red_team_size, self._randomize_type_probs)
            blue_counts = {t: int(c) for t, c in zip(DRONE_TYPES, blue_counts.tolist())}
            red_counts = {t: int(c) for t, c in zip(DRONE_TYPES, red_counts.tolist())}
            # Convoy (blue) must always have at least one cargo for the objective.
            if blue_counts.get("cargo", 0) < 1:
                blue_counts["cargo"] = 1
                for t in ("armed", "interceptor", "armed_interceptor"):
                    if blue_counts.get(t, 0) > 0:
                        blue_counts[t] -= 1
                        break
        else:
            blue_counts = self._fixed_blue_composition or {
                "cargo": 0,
                "armed": self.blue_team_size,
                "interceptor": 0,
                "armed_interceptor": 0,
            }
            red_counts = self._fixed_red_composition or {
                "cargo": 0,
                "armed": self.red_team_size,
                "interceptor": 0,
                "armed_interceptor": 0,
            }
            blue_counts = _normalize_counts(blue_counts, self.blue_team_size)
            red_counts = _normalize_counts(red_counts, self.red_team_size)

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

        # Track blue cargo drones (convoy members). Optionally deactivate a random
        # subset each episode to vary convoy size during training.
        self._blue_cargo_ids = [aid for aid in self.blue_ids if self.drone_types.get(aid) == "cargo"]
        active_blue_ids = set(self.blue_ids)
        if self._random_blue_cargo_each_episode and self._blue_cargo_ids:
            n_cargo_total = len(self._blue_cargo_ids)
            lo = min(self._random_blue_cargo_min, n_cargo_total)
            hi = min(self._random_blue_cargo_max, n_cargo_total)
            if hi < lo:
                hi = lo
            active_n = int(rng.integers(lo, hi + 1))
            chosen_idx = rng.choice(n_cargo_total, size=active_n, replace=False)
            active_cargo = {self._blue_cargo_ids[int(i)] for i in np.atleast_1d(chosen_idx)}
            active_blue_ids = set(active_cargo)
        self._cargo_goal_idx = {}
        for cid in self._blue_cargo_ids:
            self._cargo_goal_idx[cid] = int(rng.integers(0, self.num_targets))
        self._prev_target_dist = {}
        self._blue_script_speed = {}

        for aid in self.possible_agents:
            team = self._team_of(aid)
            dtype = self.drone_types[aid]
            (x0, x1), (y0, y1) = _quarter_xy(team)
            x = rng.uniform(x0, x1)
            y = rng.uniform(y0, y1)
            z = rng.uniform(fz * 0.15, fz * 0.85)
            self.positions[aid] = np.array([x, y, z], dtype=np.float32)
            self.velocities[aid] = np.zeros(3, dtype=np.float32)
            self.lifetimes[aid] = self.base_lifetime_sec
            self.ammo[aid] = MAX_AMMO if _can_fire(dtype) else 0
            if aid in self.blue_ids and aid not in active_blue_ids:
                self.lifetimes[aid] = 0.0
                self.ammo[aid] = 0
            self.known_enemies[aid] = {}
            self.known_friendlies[aid] = {}
            self._last_heading[aid] = 0.0 if team == "blue" else np.pi

            # Initialize pursuit-goal distances for blue (cargo → assigned target; escorts → nearest cargo goal).
            if self._team_of(aid) == "blue":
                if aid in self._blue_cargo_ids:
                    nav = self._closest_on_assigned_cylinder(aid, self.positions[aid])
                    if nav is not None:
                        self._prev_target_dist[aid] = _dist(self.positions[aid], nav)
                        # Feasible fixed cruise speed sampled once per episode.
                        to_goal = nav - self.positions[aid]
                        d3 = float(np.linalg.norm(to_goal))
                        if d3 > 1e-6:
                            ux = float(np.hypot(to_goal[0], to_goal[1])) / d3
                            uz = abs(float(to_goal[2])) / d3
                        else:
                            ux, uz = 1.0, 0.0
                        max_by_xy = float(self._max_speed_for(aid)) / max(ux, 1e-6)
                        max_by_z = float(self.max_climb_m_s) / max(uz, 1e-6) if uz > 1e-6 else float("inf")
                        feasible_max = min(float(self.BLUE_SCRIPT_SPEED_MAX), max_by_xy, max_by_z)
                        feasible_max = max(float(self.BLUE_SCRIPT_SPEED_MIN), feasible_max)
                        self._blue_script_speed[aid] = float(rng.uniform(self.BLUE_SCRIPT_SPEED_MIN, feasible_max))
                else:
                    g2 = self._nearest_escort_goal_point(self.positions[aid])
                    if g2 is not None:
                        self._prev_target_dist[aid] = _dist(self.positions[aid], g2)

        # Keep convoy list in sync with active (alive) blue cargo.
        self._blue_cargo_ids = [cid for cid in self._blue_cargo_ids if self._is_alive(cid)]
        blue_cargo_positions_xy = [self.positions[cid] for cid in self._blue_cargo_ids if self._is_alive(cid)]
        min_target_from_blue = 0.5 * min(float(fx), float(fy))
        if blue_cargo_positions_xy:
            needs_resample = False
            for i in range(self.num_targets):
                tp = self.target_positions[i]
                if any(_horizontal_dist_xy(tp, bp) < min_target_from_blue for bp in blue_cargo_positions_xy):
                    needs_resample = True
                    break
            if needs_resample:
                placed = _sample_targets(blue_cargo_positions_xy)
                self.target_positions[:] = 0.0
                for i, p in enumerate(placed):
                    self.target_positions[i] = p
                self.target_pos = self.target_positions[0].copy()

        # Re-initialize cargo goal assignments and derived scripted-speed state
        # after final target placement so training and simulation both respect
        # the same target-distance constraints from blue cargo spawn.
        self._cargo_goal_idx = {}
        self._prev_target_dist = {}
        self._blue_script_speed = {}
        for cid in self._blue_cargo_ids:
            self._cargo_goal_idx[cid] = int(rng.integers(0, self.num_targets))
            nav = self._closest_on_assigned_cylinder(cid, self.positions[cid])
            if nav is not None:
                self._prev_target_dist[cid] = _dist(self.positions[cid], nav)
                to_goal = nav - self.positions[cid]
                d3 = float(np.linalg.norm(to_goal))
                if d3 > 1e-6:
                    ux = float(np.hypot(to_goal[0], to_goal[1])) / d3
                    uz = abs(float(to_goal[2])) / d3
                else:
                    ux, uz = 1.0, 0.0
                max_by_xy = float(self._max_speed_for(cid)) / max(ux, 1e-6)
                max_by_z = float(self.max_climb_m_s) / max(uz, 1e-6) if uz > 1e-6 else float("inf")
                feasible_max = min(float(self.BLUE_SCRIPT_SPEED_MAX), max_by_xy, max_by_z)
                feasible_max = max(float(self.BLUE_SCRIPT_SPEED_MIN), feasible_max)
                self._blue_script_speed[cid] = float(rng.uniform(self.BLUE_SCRIPT_SPEED_MIN, feasible_max))

        # Training curriculum: deactivate high-index reds (stable red_0.. order) per JSON file.
        active_red = len(self.red_ids)
        if self._curriculum_enabled and self._curriculum_file:
            try:
                with open(self._curriculum_file, "r") as cf:
                    cdata = json.load(cf)
                active_red = int(cdata.get("active_red_count", active_red))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                active_red = len(self.red_ids)
        active_red = max(1, min(active_red, len(self.red_ids)))
        for i, rid in enumerate(self.red_ids):
            if i >= active_red:
                self.lifetimes[rid] = 0.0
                self.velocities[rid] = np.zeros(3, dtype=np.float32)
                self.ammo[rid] = 0
        self._promote_master("blue")
        self._promote_master("red")

        self._cumulative_kills = {a: 0 for a in self.possible_agents}
        self._cumulative_deaths = {a: 0 for a in self.possible_agents}
        self._cumulative_reward = {a: 0.0 for a in self.possible_agents}
        self._cumulative_reward_breakdown = {
            a: self._empty_reward_breakdown() for a in self.possible_agents
        }
        self._distance_traveled = {a: 0.0 for a in self.possible_agents}
        self._shots_fired = {a: 0 for a in self.possible_agents}
        self._shots_hit = {a: 0 for a in self.possible_agents}
        self._wall_contact_grace = {a: 0 for a in self.possible_agents}

        # First observation should already include mesh-shared enemy tracks (not only after step 1).
        self._sync_shared_intel()
        self._prev_red_cargo_dist = {}
        self._prev_red_focus_cargo = {}
        self._prev_red_actions = {}
        self._prev_red_target_u = {}
        self._kpi_steps_total = 0
        self._kpi_steps_cargo_in_range = 0
        self._kpi_min_red_cargo_dist_sum = 0.0
        self._kpi_min_red_cargo_dist_count = 0
        live_cargo = [cid for cid in self._blue_cargo_ids if self._is_alive(cid)]
        for rid in self.red_ids:
            if not self._is_alive(rid):
                continue
            if live_cargo:
                myp = self.positions[rid]
                nearest_cid = min(live_cargo, key=lambda cid: _dist(myp, self.positions[cid]))
                nearest_pos = self.positions[nearest_cid]
                self._prev_red_cargo_dist[rid] = _dist(myp, nearest_pos)
                self._prev_red_focus_cargo[rid] = nearest_cid
            else:
                self._prev_red_cargo_dist[rid] = 0.0
        self.agents = [a for a in self.red_ids if self._is_alive(a)]

        return self._get_obs(), {}

    def step(self, action_dict: dict):
        alive_at_step_start = {a for a in self.red_ids if self._is_alive(a)}
        self._step_count += 1
        self._step_events = []
        rewards = {a: 0.0 for a in alive_at_step_start}
        for aid in self.possible_agents:
            if self._wall_contact_grace.get(aid, 0) > 0:
                self._wall_contact_grace[aid] = int(self._wall_contact_grace[aid]) - 1
        # Normalize to [throttle, heading, climb, fire]; legacy 3-vectors = [t, h, fire].
        norm_actions: dict[str, np.ndarray] = {}
        for aid, a in action_dict.items():
            v = np.asarray(a, dtype=np.float32).reshape(-1)
            if v.size == 3:
                v = np.array([v[0], v[1], 0.0, v[2]], dtype=np.float32)
            elif v.size < 4:
                v = np.pad(v, (0, 4 - v.size), mode="constant")
            else:
                v = v[:4].astype(np.float32, copy=False)
            norm_actions[aid] = v
        action_dict = norm_actions
        # Keep previous positions so collision/ram checks can use swept paths
        # (prevents fast drones "passing through" between discrete timesteps).
        prev_positions = {a: self.positions[a].copy() for a in self.possible_agents}

        # --- Determine who is firing (they must stop to aim) ---
        # Only freeze movement when a shot can actually be taken: holding "fire"
        # with no target in (min_fire_distance, fire_range] would otherwise lock
        # drones in place forever (common with policies that bias fire high).
        firing_this_step: set[str] = set()
        for aid, action in action_dict.items():
            if not self._is_alive(aid):
                continue
            if not _can_fire(self.drone_types[aid]):
                continue
            fire_decision = float(action[3]) if len(action) > 3 else 0.0
            if fire_decision <= self._fire_threshold_for(aid) or self.ammo.get(aid, 0) <= 0:
                continue
            pos = self.positions[aid]
            can_take_shot = False
            for eid in self._enemies_of(aid):
                if not self._is_alive(eid):
                    continue
                ep = self.positions[eid]
                d = _dist(pos, ep)
                if self.min_fire_distance < d <= self.fire_range and _gun_elevation_within_cone(
                    pos, ep, self.gun_cone_half_rad
                ):
                    can_take_shot = True
                    break
            if can_take_shot:
                firing_this_step.add(aid)

        # --- Movement (reds are policy-controlled; blues are scripted) ---
        STOPPED_THRESHOLD = 0.01
        max_turn_rad = float(self.red_max_turn_rad_step)
        live_cargo_for_control = [cid for cid in self._blue_cargo_ids if self._is_alive(cid)]
        for aid in self.red_ids:
            if not self._is_alive(aid):
                continue
            action = action_dict.get(aid, np.zeros(4, dtype=np.float32))
            chase_s = self._red_chase_signals_for_live_cargo(aid, live_cargo_for_control)
            if aid in firing_this_step and self.red_fire_stops_movement:
                hold_still = True
                if chase_s is not None:
                    hold_still = (
                        chase_s["v_rad_now"] >= float(self.red_fire_stop_min_closure_mps)
                        and chase_s["heading_err"] <= float(self.red_fire_stop_max_heading_err)
                    )
                if hold_still:
                    self.velocities[aid] = np.zeros(3, dtype=np.float32)
                    continue
            speed_norm = float(np.clip(action[0], 0.0, 1.0))
            heading_norm = float(np.clip(action[1], -1.0, 1.0))
            climb_norm = float(np.clip(action[2], -1.0, 1.0)) if len(action) > 2 else 0.0
            if not (np.isfinite(speed_norm) and np.isfinite(heading_norm) and np.isfinite(climb_norm)):
                speed_norm, heading_norm, climb_norm = 0.0, 0.0, 0.0
            prev_cmd = self._prev_red_actions.get(aid)
            if prev_cmd is None:
                prev_cmd = np.array([speed_norm, heading_norm, climb_norm], dtype=np.float32)
            alpha = float(self.red_action_smoothing)
            # Adaptive responsiveness: continuously reduce smoothing as urgency rises.
            dxy_near = float("inf")
            alt_err_near = 0.0
            if chase_s is not None:
                vec = chase_s["vec"]
                u = chase_s["u"]
                d_near = float(chase_s["d_near"])
                v_rad_now = float(chase_s["v_rad_now"])
                heading_err = float(chase_s["heading_err"])
                dxy_near = float(chase_s["dxy_near"])
                alt_err_near = float(chase_s["alt_err_near"])
                c_vel = chase_s["c_vel"]
                proximity_urgency = float(np.clip((4.0 * float(self.fire_range) - d_near) / max(1e-6, 4.0 * float(self.fire_range)), 0.0, 1.0))
                # 1.0 when moving away fast, 0.0 when closing well.
                closure_urgency = float(np.clip((1.2 - v_rad_now) / 2.4, 0.0, 1.0))
                prev_u = self._prev_red_target_u.get(aid)
                bearing_shift_urgency = 0.0
                if prev_u is not None:
                    dotp = float(np.clip(np.dot(prev_u, u), -1.0, 1.0))
                    bearing_delta = float(math.acos(dotp))
                    bearing_shift_urgency = float(
                        np.clip(
                            bearing_delta / max(float(self.red_bearing_shift_scale_rad), 1e-6),
                            0.0,
                            1.0,
                        )
                    )
                self._prev_red_target_u[aid] = u.copy()
                alt_urgency = float(np.clip(abs(float(vec[2])) / max(8.0, float(self.fire_range) * 0.35), 0.0, 1.0))
                cargo_vel_urgency = float(
                    np.clip(float(np.hypot(float(c_vel[0]), float(c_vel[1]))) / 20.0, 0.0, 1.0)
                )
                cross_track_urgency = float(
                    np.clip(
                        float(chase_s["lateral_pass_mps"])
                        / max(float(self.red_cross_track_ref_mps), 1e-3),
                        0.0,
                        1.0,
                    )
                ) * float(self.red_cross_track_urgency_scale)
                opening_boost = (
                    float(
                        np.clip(
                            chase_s["opening_mps"]
                            / max(float(self.red_pursuit_lead_opening_ref_mps), 1e-3),
                            0.0,
                            1.0,
                        )
                    )
                    * float(self.red_chase_urgency_opening_boost_scale)
                )
                urgency = max(
                    proximity_urgency,
                    closure_urgency,
                    heading_err,
                    bearing_shift_urgency,
                    alt_urgency,
                    opening_boost,
                    cross_track_urgency,
                    0.52 * cargo_vel_urgency,
                )
                urgency_eff = float(
                    np.clip(urgency * float(self.red_chase_urgency_alpha_gain), 0.0, 1.0)
                )
                urgent_alpha = float(self.red_action_smoothing_urgent)
                alpha = float(np.clip(alpha - (alpha - urgent_alpha) * urgency_eff, urgent_alpha, alpha))
            deadband = float(self.red_action_deadband)
            if chase_s is not None:
                he_db = float(chase_s["heading_err"])
                db_scale = float(
                    np.clip(
                        1.0 - float(self.red_heading_deadband_shrink_gain) * he_db,
                        float(self.red_heading_deadband_min_scale),
                        1.0,
                    )
                )
                deadband *= db_scale
            deadband_climb = float(self.red_action_deadband_climb)
            if abs(speed_norm - float(prev_cmd[0])) < deadband:
                speed_norm = float(prev_cmd[0])
            if abs(heading_norm - float(prev_cmd[1])) < deadband:
                heading_norm = float(prev_cmd[1])
            if abs(climb_norm - float(prev_cmd[2])) < deadband_climb:
                climb_norm = float(prev_cmd[2])
            skip_alt_terminal_caps = False
            if chase_s is not None:
                skip_alt_terminal_caps = (
                    chase_s["heading_err"] >= float(self.red_alt_cap_skip_heading_err)
                    or chase_s["v_rad_now"] <= float(self.red_alt_cap_skip_closure_mps)
                )
            close_alt_window = (
                dxy_near <= float(self.red_close_altitude_align_dxy_m)
                and alt_err_near >= float(self.red_close_altitude_align_err_m)
                and not skip_alt_terminal_caps
            )
            if close_alt_window and live_cargo_for_control:
                # Keep terminal geometry tight: reduce peel-away turn/speed and bias climb.
                heading_cap = float(self.red_close_altitude_max_heading_norm)
                heading_norm = float(np.clip(heading_norm, -heading_cap, heading_cap))
                speed_norm = min(speed_norm, float(self.red_close_altitude_speed_cap_frac))
                nearest_cid = min(live_cargo_for_control, key=lambda cid: _dist(self.positions[aid], self.positions[cid]))
                nearest_pos = self.positions[nearest_cid]
                climb_dir = 1.0 if nearest_pos[2] > self.positions[aid][2] else -1.0
                climb_bias = float(np.clip(alt_err_near / max(20.0, float(self.fire_range) * 0.35), 0.3, 1.0))
                climb_norm = float(np.clip(0.35 * climb_norm + 0.65 * climb_dir * climb_bias, -1.0, 1.0))
            sm_speed = alpha * float(prev_cmd[0]) + (1.0 - alpha) * speed_norm
            sm_heading = alpha * float(prev_cmd[1]) + (1.0 - alpha) * heading_norm
            sm_climb = alpha * float(prev_cmd[2]) + (1.0 - alpha) * climb_norm
            self._prev_red_actions[aid] = np.array([sm_speed, sm_heading, sm_climb], dtype=np.float32)
            speed_cap = float(self._max_speed_for(aid))
            speed_norm = max(sm_speed, float(self.red_min_speed_frac))
            desired_speed = speed_norm * speed_cap

            v = self.velocities.get(aid, np.zeros(3, dtype=np.float32))
            vxy = np.array([v[0], v[1]], dtype=np.float32)
            vnorm_xy = float(np.linalg.norm(vxy))
            if vnorm_xy > STOPPED_THRESHOLD:
                cur_heading = float(np.arctan2(v[1], v[0]))
                self._last_heading[aid] = cur_heading
            else:
                cur_heading = self._last_heading.get(aid, 0.0)

            sm_heading_eff = float(sm_heading)
            turn_mul = 1.0
            if (
                chase_s is not None
                and self.red_turn_assist_enabled
                and float(self.red_turn_assist_heading_err_span) > 1e-6
            ):
                th = float(chase_s["target_heading_xy"])
                shortfall = _normalize_angle(th - cur_heading)
                he_step = abs(shortfall) / math.pi
                w_blend = float(
                    np.clip(
                        (he_step - float(self.red_turn_assist_heading_err_floor))
                        / float(self.red_turn_assist_heading_err_span),
                        0.0,
                        1.0,
                    )
                )
                pw = float(self.red_turn_assist_curve_power)
                if abs(pw - 1.0) > 1e-6:
                    w_blend = float(w_blend**pw)
                assist_cmd = float(np.clip(shortfall / float(max_turn_rad), -1.0, 1.0))
                sm_heading_eff = (1.0 - w_blend) * float(sm_heading) + w_blend * assist_cmd
                turn_mul = float(
                    np.clip(
                        1.0 + float(self.red_turn_gain_heading_err_scale) * he_step,
                        1.0,
                        float(self.red_turn_gain_max_multiplier),
                    )
                )

            delta = float(sm_heading_eff) * max_turn_rad * turn_mul
            delta = float(np.clip(delta, -math.pi * 0.995, math.pi * 0.995))
            new_heading = _normalize_angle(cur_heading + delta)
            max_dv = float(self.red_max_accel) * TIMESTEP_SEC
            new_speed = float(
                np.clip(
                    vnorm_xy + np.clip(desired_speed - vnorm_xy, -max_dv, max_dv),
                    0.0,
                    speed_cap,
                )
            )
            vz = float(v[2])
            desired_vz = sm_climb * self.max_climb_m_s
            max_dvz = float(self.red_max_accel) * TIMESTEP_SEC
            new_vz = float(
                np.clip(
                    vz + np.clip(desired_vz - vz, -max_dvz, max_dvz),
                    -self.max_climb_m_s,
                    self.max_climb_m_s,
                )
            )
            self.velocities[aid] = np.array(
                [
                    new_speed * math.cos(new_heading),
                    new_speed * math.sin(new_heading),
                    new_vz,
                ],
                dtype=np.float32,
            )
            self._last_heading[aid] = new_heading

        # Script blue cargo movement: straight-line pursuit to assigned goal with fixed cruise speed.
        for aid in self.blue_ids:
            if not self._is_alive(aid):
                continue
            if self.drone_types.get(aid) != "cargo":
                self.velocities[aid] = np.zeros(3, dtype=np.float32)
                continue
            goal = self._cargo_assigned_goal(aid)
            if goal is None:
                self.velocities[aid] = np.zeros(3, dtype=np.float32)
                continue
            vec = goal - self.positions[aid]
            d = float(np.linalg.norm(vec))
            if d < 1e-6:
                self.velocities[aid] = np.zeros(3, dtype=np.float32)
                continue
            u = vec / d
            speed = float(self._blue_script_speed.get(aid, self.BLUE_SCRIPT_SPEED_MIN))
            v = u * speed
            vxy = float(np.hypot(v[0], v[1]))
            speed_cap = float(self._max_speed_for(aid))
            if vxy > speed_cap:
                s = speed_cap / max(vxy, 1e-6)
                v[0] *= s
                v[1] *= s
            v[2] = float(np.clip(v[2], -float(self.max_climb_m_s), float(self.max_climb_m_s)))
            self.velocities[aid] = v.astype(np.float32)

        wall_clipped: set[str] = set()
        attempted_positions: dict[str, np.ndarray] = {}
        for aid in self.possible_agents:
            if not self._is_alive(aid):
                self.velocities[aid] = np.zeros(3, dtype=np.float32)
                continue
            old_pos = self.positions[aid].copy()
            new_pos = old_pos + self.velocities[aid] * TIMESTEP_SEC
            attempted_positions[aid] = new_pos.copy()
            clipped_pos = self._clip_to_box(new_pos)
            if float(np.linalg.norm(clipped_pos - new_pos)) > 1e-4:
                wall_clipped.add(aid)
                self._wall_contact_grace[aid] = max(
                    int(self._wall_contact_grace.get(aid, 0)),
                    max(1, int(self.wall_contact_grace_steps)),
                )
            self.positions[aid] = clipped_pos
            self._distance_traveled[aid] += _dist(old_pos, new_pos)

            speed = float(np.linalg.norm(self.velocities[aid]))
            drain = ENERGY_COEF_SQ * speed * speed + ENERGY_COEF_LIN * speed + 1.0
            self.lifetimes[aid] -= max(0.1, drain * ENERGY_DRAIN_MULT)
            if self._team_of(aid) == "blue":
                # Cargo should only be penalized by death and "not moving toward
                # target" logic below.
                if self.drone_types.get(aid) == "cargo":
                    continue
                # Escorts: penalize energy unless closing on a live cargo's assigned objective.
                goal = self._nearest_escort_goal_point(self.positions[aid])
                if goal is not None:
                    cur_d = _dist(self.positions[aid], goal)
                    prev_d = self._prev_target_dist.get(aid, cur_d)
                    toward = (prev_d - cur_d) > 1e-6
                    self._prev_target_dist[aid] = cur_d
                else:
                    toward = False

                if not toward:
                    pen = self.BLUE_ENERGY_DRAIN_PENALTY * float(drain) * self.reward_scale
                    if aid in rewards:
                        rewards[aid] += pen
                        self._bump_reward_breakdown(aid, "blue_energy", pen)

        # Camera sightings, 1-hop comm exchange, full mesh merge (friendlies + enemies).
        self._sync_shared_intel()

        # Treat drones close to boundaries as "wall-contact risk" for this step.
        # This avoids false-positive collision deaths caused by clipping/compression
        # near arena limits even when wall_clipped did not trigger numerically.
        wall_safe_buffer_xy = max(float(COLLISION_RADIUS) * 1.8, 2.0)
        wall_safe_buffer_z = max(float(COLLISION_RADIUS) * 1.8, 2.0)

        def _near_boundary(aid: str) -> bool:
            p = self.positions[aid]
            return (
                p[0] <= wall_safe_buffer_xy
                or p[0] >= self.field_size_x - wall_safe_buffer_xy
                or p[1] <= wall_safe_buffer_xy
                or p[1] >= self.field_size_y - wall_safe_buffer_xy
                or p[2] <= wall_safe_buffer_z
                or p[2] >= self.field_size_z - wall_safe_buffer_z
            )

        def _wall_protected(aid: str) -> bool:
            return (
                aid in wall_clipped
                or _near_boundary(aid)
                or int(self._wall_contact_grace.get(aid, 0)) > 0
            )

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
            fire_decision = float(action[3]) if len(action) > 3 else 0.0
            if fire_decision <= self._fire_threshold_for(aid):
                continue
            if self.ammo[aid] <= 0:
                continue

            pos = self.positions[aid]
            visible = []
            for eid in self._enemies_of(aid):
                if not self._is_alive(eid) or eid in kill_set:
                    continue
                ep = self.positions[eid]
                d = _dist(pos, ep)
                # Valid engagement band + elevation cone (narrow around horizontal).
                if self.min_fire_distance < d <= self.fire_range and _gun_elevation_within_cone(
                    pos, ep, self.gun_cone_half_rad
                ):
                    visible.append((eid, d))

            # Curriculum gate: do not allow firing unless at least one enemy
            # is in the valid distance band.
            if not visible:
                continue

            visible.sort(key=lambda x: x[1])
            target_id, target_dist = visible[0]
            self.ammo[aid] -= 1
            self._shots_fired[aid] += 1

            hit_prob = self._gun_hit_probability(target_dist)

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
            if _wall_protected(aid):
                # Ignore ram initiation right after wall contact/clipping.
                continue
            if not _can_ram(self.drone_types[aid]):
                continue
            for eid in self._enemies_of(aid):
                if not self._is_alive(eid) or eid in kill_set:
                    continue
                if _wall_protected(eid):
                    # Prevent wall-induced ram deaths for the clipped side.
                    continue
                pair = (min(aid, eid), max(aid, eid))
                if pair in processed_pairs:
                    continue
                processed_pairs.add(pair)
                close_now = _dist(self.positions[aid], self.positions[eid]) <= COLLISION_RADIUS
                close_swept = (
                    _min_dist_over_step(
                        prev_positions[aid], self.positions[aid],
                        prev_positions[eid], self.positions[eid],
                    ) <= COLLISION_RADIUS
                )
                # Boundary-safe filter: if overlap only appears after clipping to walls,
                # do not count it as a physical ram collision.
                raw_a1 = attempted_positions.get(aid, self.positions[aid])
                raw_b1 = attempted_positions.get(eid, self.positions[eid])
                raw_close_now = _dist(raw_a1, raw_b1) <= COLLISION_RADIUS
                raw_close_swept = (
                    _min_dist_over_step(
                        prev_positions[aid], raw_a1,
                        prev_positions[eid], raw_b1,
                    ) <= COLLISION_RADIUS
                )
                if (aid in wall_clipped or eid in wall_clipped) and (not raw_close_now and not raw_close_swept):
                    continue
                if not (close_now or close_swept):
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
                    if _wall_protected(a) or _wall_protected(b):
                        # Wall contact should not immediately turn into a collision kill.
                        continue
                    close_now = _dist(self.positions[a], self.positions[b]) <= COLLISION_RADIUS
                    close_swept = (
                        _min_dist_over_step(
                            prev_positions[a], self.positions[a],
                            prev_positions[b], self.positions[b],
                        ) <= COLLISION_RADIUS
                    )
                    # Boundary-safe filter: ignore overlap induced by clipping.
                    raw_a1 = attempted_positions.get(a, self.positions[a])
                    raw_b1 = attempted_positions.get(b, self.positions[b])
                    raw_close_now = _dist(raw_a1, raw_b1) <= COLLISION_RADIUS
                    raw_close_swept = (
                        _min_dist_over_step(
                            prev_positions[a], raw_a1,
                            prev_positions[b], raw_b1,
                        ) <= COLLISION_RADIUS
                    )
                    if (a in wall_clipped or b in wall_clipped) and (not raw_close_now and not raw_close_swept):
                        continue
                    if close_now or close_swept:
                        kill_set.add(a)
                        kill_set.add(b)
                        self._step_events.append({"type": "kill", "killer": b, "victim": a, "method": "friendly_collision"})
                        self._step_events.append({"type": "kill", "killer": a, "victim": b, "method": "friendly_collision"})

        # Interceptor-type drones do not get death penalty if they died by ramming.
        no_death_penalty_from_ram: set[str] = set()
        for ev in self._step_events:
            if ev.get("type") == "kill" and ev.get("method") == "ram":
                victim = ev.get("victim")
                if victim in self.possible_agents and self.drone_types.get(victim) in ("interceptor", "armed_interceptor"):
                    no_death_penalty_from_ram.add(victim)

        # --- Apply kills and compute rewards ---
        for vid in kill_set:
            self.lifetimes[vid] = 0.0
            self.velocities[vid] = np.zeros(3, dtype=np.float32)
            self._cumulative_deaths[vid] += 1
            if vid not in no_death_penalty_from_ram:
                d_amt = self.REWARD_RED_DEATH * self.reward_scale
                if self._team_of(vid) == "red" and vid in rewards:
                    rewards[vid] += d_amt
                    self._bump_reward_breakdown(vid, "death", d_amt)
        # Forget dead enemies immediately so no stale "ghost" tracks remain this step.
        self._prune_dead_enemy_tracks()

        for ev in self._step_events:
            if ev["type"] == "kill":
                killer = ev["killer"]
                victim = ev["victim"]
                if self._team_of(killer) != self._team_of(victim):
                    self._cumulative_kills[killer] = self._cumulative_kills.get(killer, 0) + 1
                    # Red-only reward shaping: primary objective is intercepting cargo.
                    team = self._team_of(killer)
                    if team == "red" and killer in rewards and self.drone_types.get(victim) == "cargo":
                        ck_amt = self.REWARD_CARGO_KILL_RED * self.reward_scale
                        rewards[killer] += ck_amt
                        self._bump_reward_breakdown(killer, "cargo_kill_bonus", ck_amt)

        # --- Master succession ---
        if self.blue_master and not self._is_alive(self.blue_master):
            old_master = self.blue_master
            self._promote_master("blue")
            if self.blue_master and self.blue_master != old_master:
                self._step_events.append({"type": "master_change", "team": "blue", "new_master": self.blue_master})

        if self.red_master and not self._is_alive(self.red_master):
            old_master = self.red_master
            self._promote_master("red")
            if self.red_master and self.red_master != old_master:
                self._step_events.append({"type": "master_change", "team": "red", "new_master": self.red_master})

        # Red shaping: encourage 3D closure on nearest cargo + light in-range cue.
        # Objective weight is still on sparse signals (cargo kill, convoy fail/success).
        live_cargo = [cid for cid in self._blue_cargo_ids if self._is_alive(cid)]

        for rid in self.red_ids:
            if not self._is_alive(rid) or rid not in rewards:
                continue
            if not live_cargo:
                self._prev_red_cargo_dist[rid] = 0.0
                self._prev_red_focus_cargo.pop(rid, None)
                continue
            myp = self.positions[rid]
            nearest_d = float("inf")
            nearest_cid = None
            for cid in live_cargo:
                cpos = self.positions[cid]
                d = _dist(myp, cpos)
                if d < nearest_d:
                    nearest_d = d
                    nearest_cid = cid
            if nearest_d == float("inf") or nearest_cid is None:
                self._prev_red_cargo_dist[rid] = 0.0
                self._prev_red_focus_cargo.pop(rid, None)
                continue

            cur = nearest_d
            prev_focus = self._prev_red_focus_cargo.get(rid)
            focus_changed = bool(prev_focus is not None and nearest_cid is not None and prev_focus != nearest_cid)
            prev_dist = cur if focus_changed else float(self._prev_red_cargo_dist.get(rid, cur))
            closure_m = prev_dist - cur

            cap = float(self.RED_CLOSURE_PROGRESS_CAP_M)
            if closure_m > 0:
                amt = min(cap, closure_m) * self.REWARD_RED_INTERCEPT_PROGRESS_PER_M * self.reward_scale
            else:
                amt = float(self.REWARD_RED_NO_CLOSURE_STEP) * self.reward_scale
            rewards[rid] += amt
            self._bump_reward_breakdown(rid, "red_chase_blue", amt)

            if self.min_fire_distance < cur <= float(self.fire_range):
                ir = self.REWARD_RED_IN_RANGE_BONUS * self.reward_scale
                rewards[rid] += ir
                self._bump_reward_breakdown(rid, "red_chase_blue", ir)

            self._prev_red_cargo_dist[rid] = cur
            self._prev_red_focus_cargo[rid] = nearest_cid

        # Episode KPI accumulators (for training observability).
        if live_cargo:
            self._kpi_steps_total += 1
            red_alive_ids = [rid for rid in self.red_ids if self._is_alive(rid)]
            if red_alive_ids:
                min_rc = float("inf")
                in_range = False
                for rid in red_alive_ids:
                    rp = self.positions[rid]
                    for cid in live_cargo:
                        cp = self.positions[cid]
                        d = _dist(rp, cp)
                        if d < min_rc:
                            min_rc = d
                        if self.min_fire_distance < d <= self.fire_range:
                            in_range = True
                if min_rc < float("inf"):
                    self._kpi_min_red_cargo_dist_sum += float(min_rc)
                    self._kpi_min_red_cargo_dist_count += 1
                if in_range:
                    self._kpi_steps_cargo_in_range += 1

        # --- Convoy / blockade objective + termination ---
        snap = self._termination_snapshot()
        self._finalize_episode_outcome(snap, rewards)

        done = snap.done
        convoy_success = snap.convoy_success
        blue_cargo_alive = snap.blue_cargo_alive

        for aid, rew in rewards.items():
            self._cumulative_reward[aid] = self._cumulative_reward.get(aid, 0.0) + rew

        alive_now = {a for a in self.red_ids if self._is_alive(a)}
        newly_dead = alive_at_step_start - alive_now
        terminateds: dict[str, bool] = {a: True for a in newly_dead}
        if done:
            timeout_reached = bool(self._step_count >= self.max_steps and not convoy_success)
            # Intercept semantics: convoy neutralized means no blue cargo remains alive.
            cargo_intercepted = int(bool(self._blue_cargo_ids) and blue_cargo_alive == 0 and not convoy_success)
            cargo_escaped = int(convoy_success)
            red_kills = int(sum(self._cumulative_kills.get(a, 0) for a in self.red_ids))
            blue_kills = int(sum(self._cumulative_kills.get(a, 0) for a in self.blue_ids))
            bn = max(1, int(self.blue_team_size))
            rn = max(1, int(self.red_team_size))
            _base = float(self.base_lifetime_sec) or 1.0
            _fracs = [
                max(0.0, min(1.0, float(self.lifetimes.get(aid, 0.0)) / _base))
                for aid in self.blue_ids
            ]
            _nb = len(_fracs)
            _mean_frac = float(sum(_fracs) / _nb) if _nb > 0 else 0.0
            blue_collective_energy_remaining = round(
                float(max(0.0, min(1.0, _mean_frac))), 5
            )
            _red_fracs = [
                max(0.0, min(1.0, float(self.lifetimes.get(aid, 0.0)) / _base))
                for aid in self.red_ids
            ]
            _nr = len(_red_fracs)
            _red_mean_frac = float(sum(_red_fracs) / _nr) if _nr > 0 else 0.0
            red_collective_energy_remaining = round(
                float(max(0.0, min(1.0, _red_mean_frac))), 5
            )
            kpi = {
                "winner": self._winner,
                "red_team_size": int(self.red_team_size),
                "blue_team_size": int(self.blue_team_size),
                "red_kills": red_kills,
                "blue_kills": blue_kills,
                "red_kills_blue_rate": round(
                    min(1.0, float(red_kills) / float(bn)), 5
                ),
                "blue_kills_red_rate": round(
                    min(1.0, float(blue_kills) / float(rn)), 5
                ),
                "red_kills_per_attacker": round(float(red_kills) / float(rn), 5),
                "blue_collective_energy_remaining": round(float(blue_collective_energy_remaining), 5),
                "red_collective_energy_remaining": round(float(red_collective_energy_remaining), 5),
                "cargo_intercepted": cargo_intercepted,
                "cargo_escaped": cargo_escaped,
                "convoy_neutralized": bool(cargo_intercepted),
                "red_eliminated": int(bool(snap.red_eliminated)),
                "time_to_attacker_elim_steps": int(self._step_count)
                if snap.red_eliminated
                else None,
                "timeout_reached": timeout_reached,
                "time_to_intercept_steps": int(self._step_count) if cargo_intercepted else None,
                "steps_total": int(self._step_count),
                "cargo_in_range_fraction": (
                    float(self._kpi_steps_cargo_in_range) / float(self._kpi_steps_total)
                    if self._kpi_steps_total > 0 else 0.0
                ),
                "avg_min_red_cargo_dist": (
                    float(self._kpi_min_red_cargo_dist_sum) / float(self._kpi_min_red_cargo_dist_count)
                    if self._kpi_min_red_cargo_dist_count > 0 else float(self.field_size_diag)
                ),
            }
            if self._kpi_log_path:
                try:
                    with open(self._kpi_log_path, "a") as f:
                        f.write(json.dumps(kpi) + "\n")
                except OSError:
                    pass
            for aid in alive_now:
                terminateds[aid] = True
            self.agents = []
            obs = {}
            infos = {}
        else:
            self.agents = [a for a in self.possible_agents if a in alive_now]
            obs = self._get_obs()
            infos = {
                a: {
                    "cumulative_reward": self._cumulative_reward.get(a, 0.0),
                    "kills": self._cumulative_kills.get(a, 0),
                }
                for a in obs.keys()
            }
        terminateds["__all__"] = done
        truncateds = {"__all__": False}

        return obs, rewards, terminateds, truncateds, infos

    def _apply_camera_enemy_detection(self) -> None:
        for aid in self.possible_agents:
            if not self._is_alive(aid):
                continue
            pos = self.positions[aid]
            for eid in self._enemies_of(aid):
                if not self._is_alive(eid):
                    continue
                if self._team_of(aid) == "red":
                    # Reds: omniscient enemy tracks (UI / comm still merge; obs uses true state).
                    self.known_enemies[aid][eid] = self.positions[eid].copy()
                elif _dist(pos, self.positions[eid]) <= self.camera_range:
                    self.known_enemies[aid][eid] = self.positions[eid].copy()

    def _prune_dead_enemy_tracks(self) -> None:
        """Drop stale enemy tracks for enemies that are no longer alive."""
        for aid in self.possible_agents:
            if aid not in self.known_enemies:
                continue
            stale = [eid for eid in self.known_enemies[aid].keys() if not self._is_alive(eid)]
            for eid in stale:
                self.known_enemies[aid].pop(eid, None)

    def _exchange_enemy_intel_comm_neighbors(self) -> None:
        """Merge enemy last-known positions between teammates within comm_range (1-hop)."""
        for aid in self.possible_agents:
            if not self._is_alive(aid):
                continue
            pos = self.positions[aid]
            for fid in self._teammates(aid):
                if fid == aid or not self._is_alive(fid):
                    continue
                if fid < aid:
                    continue
                if _dist(pos, self.positions[fid]) > self.comm_range:
                    continue
                ke_a = self.known_enemies[aid]
                ke_f = self.known_enemies[fid]
                for eid in set(ke_a.keys()) | set(ke_f.keys()):
                    if not self._is_alive(eid):
                        continue
                    true_p = self.positions[eid]
                    best = _better_enemy_track(ke_a.get(eid), ke_f.get(eid), true_p)
                    ke_a[eid] = best.copy()
                    ke_f[eid] = best.copy()

    def _merge_intel_across_team_mesh(self) -> tuple[dict[str, int], dict[int, int]]:
        """Union friendlies/enemies across each comm-connected component; prefer fresher enemy tracks."""
        connected_components = self._compute_team_components()
        comp_members: dict[int, list[str]] = {}
        for node, comp_id in connected_components.items():
            if not self._is_alive(node):
                continue
            comp_members.setdefault(comp_id, []).append(node)
        comp_sizes = {cid: len(members) for cid, members in comp_members.items()}
        for members in comp_members.values():
            merged_e: dict[str, np.ndarray] = {}
            merged_f: dict[str, np.ndarray] = {}
            for m in members:
                for eid, epos in self.known_enemies.get(m, {}).items():
                    if not self._is_alive(eid):
                        continue
                    true_p = self.positions[eid]
                    if eid not in merged_e:
                        merged_e[eid] = epos.copy()
                    else:
                        merged_e[eid] = _better_enemy_track(merged_e[eid], epos, true_p)
                for tid, tpos in self.known_friendlies.get(m, {}).items():
                    merged_f[tid] = tpos.copy()
            for m in members:
                self.known_enemies[m].update(merged_e)
                self.known_friendlies[m].update(merged_f)
        return connected_components, comp_sizes

    def _sync_shared_intel(self) -> tuple[dict[str, int], dict[int, int]]:
        """Update known_enemies / known_friendlies from sensors and comm mesh."""
        self._prune_dead_enemy_tracks()
        self._apply_camera_enemy_detection()
        for aid in self.possible_agents:
            if not self._is_alive(aid):
                continue
            pos = self.positions[aid]
            for fid in self._teammates(aid):
                if fid == aid or not self._is_alive(fid):
                    continue
                fpos = self.positions[fid]
                if _dist(pos, fpos) <= self.comm_range:
                    self.known_friendlies[aid][fid] = fpos.copy()
        self._exchange_enemy_intel_comm_neighbors()
        return self._merge_intel_across_team_mesh()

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

        for aid in self.agents:
            pos = self.positions[aid]
            vel = self.velocities.get(aid, np.zeros(3, dtype=np.float32))
            team_ids = self._teammates(aid)
            enemy_ids = self._enemies_of(aid)
            master = self._master_of(aid)
            dtype = self.drone_types[aid]
            dtype_oh = _type_one_hot(dtype)

            energy = max(0.0, self.lifetimes.get(aid, 0.0)) / self.base_lifetime_sec
            fsx = max(float(self.field_size_x), 1e-6)
            fsy = max(float(self.field_size_y), 1e-6)
            fsz = max(float(self.field_size_z), 1e-6)
            px = float(pos[0]) / fsx
            py = float(pos[1]) / fsy
            pz = float(pos[2]) / fsz
            own_speed_cap = float(self._max_speed_for(aid))
            vx = float(vel[0]) / max(own_speed_cap, 1e-6)
            vy = float(vel[1]) / max(own_speed_cap, 1e-6)
            vz = float(vel[2]) / max(float(self.max_climb_m_s), 1e-6)
            min_border_xy = min(pos[0], self.field_size_x - pos[0], pos[1], self.field_size_y - pos[1])
            norm_border_xy = min(1.0, float(min_border_xy) / BORDER_MARGIN_XY)
            min_border_z = min(pos[2], self.field_size_z - pos[2])
            norm_border_z = min(1.0, float(min_border_z) / BORDER_MARGIN_Z)
            ammo_frac = self.ammo.get(aid, 0) / MAX_AMMO
            is_master_f = 1.0 if self._is_master(aid) else 0.0
            master_alive = bool(master) and self._is_alive(master)
            comp_self = components.get(aid)
            comp_master = components.get(master) if master else None
            connected_to_master = 1.0 if (master_alive and comp_self is not None and comp_self == comp_master) else 0.0
            team_alive = sum(1 for a in team_ids if self._is_alive(a))
            enemy_alive = sum(1 for a in enemy_ids if self._is_alive(a))
            team_alive_ratio = team_alive / max(1, len(team_ids))
            enemy_alive_ratio = enemy_alive / max(1, len(enemy_ids))

            # Blue cargo: relative offset to closest point on assigned cylinder axis.
            # Red blockade: offset to nearest cargo (velocity-lead blended) so chase is anchored
            # in fixed own_core indices (survives masking of global objective tail in the policy).
            rel_tx, rel_ty, rel_tz = 0.0, 0.0, 0.0
            if self._team_of(aid) == "blue" and dtype == "cargo":
                nav = self._closest_on_assigned_cylinder(aid, pos)
                if nav is not None:
                    rel_tx = np.clip((nav[0] - pos[0]) / fsx, -1.0, 1.0)
                    rel_ty = np.clip((nav[1] - pos[1]) / fsy, -1.0, 1.0)
                    rel_tz = np.clip((nav[2] - pos[2]) / fsz, -1.0, 1.0)
            elif self._team_of(aid) == "red":
                live_c = [cid for cid in self._blue_cargo_ids if self._is_alive(cid)]
                rsig = self._red_chase_signals_for_live_cargo(aid, live_c)
                if rsig is not None:
                    cv = rsig["vec"]
                    rel_tx = float(np.clip(float(cv[0]) / fsx, -1.0, 1.0))
                    rel_ty = float(np.clip(float(cv[1]) / fsy, -1.0, 1.0))
                    rel_tz = float(np.clip(float(cv[2]) / fsz, -1.0, 1.0))

            # Weapon range (meters) as a normalized distance all agents can use for planning.
            norm_fire_range_m = (
                min(1.0, float(self.fire_range) / max(float(self.field_size_diag), 1e-6))
                if _can_fire(dtype)
                else 0.0
            )

            own_core = np.array(
                [
                    px,
                    py,
                    pz,
                    vx,
                    vy,
                    vz,
                    min(1.0, energy),
                    norm_border_xy,
                    norm_border_z,
                    ammo_frac,
                    is_master_f,
                    connected_to_master,
                    team_alive_ratio,
                    enemy_alive_ratio,
                ]
                + dtype_oh
                + [rel_tx, rel_ty, rel_tz, norm_fire_range_m],
                dtype=np.float32,
            )
            own = np.concatenate([own_core, self._own_target_obs_tail()], axis=0)

            # Friendlies: in comm range = live position (connected=1); else last-known from mesh (connected=0).
            friendlies_arr = np.zeros((MAX_FRIENDLY_SLOTS, FRIENDLY_DIM), dtype=np.float32)
            fmask = np.zeros(MAX_FRIENDLY_SLOTS, dtype=np.float32)
            slot = 0
            known_f = self.known_friendlies.get(aid, {})
            for fid in sorted(team_ids):
                if fid == aid or slot >= MAX_FRIENDLY_SLOTS:
                    continue
                if not self._is_alive(fid):
                    continue
                fpos_true = self.positions[fid]
                in_comm = _dist(pos, fpos_true) <= self.comm_range
                if in_comm:
                    fpos = fpos_true
                    connected = 1.0
                elif fid in known_f:
                    fpos = known_f[fid]
                    connected = 0.0
                else:
                    continue
                cr = max(float(self.comm_range), 1e-6)
                rel_x = np.clip((fpos[0] - pos[0]) / cr, -1, 1)
                rel_y = np.clip((fpos[1] - pos[1]) / cr, -1, 1)
                rel_z = np.clip((fpos[2] - pos[2]) / cr, -1, 1)
                f_is_master = 1.0 if self._is_master(fid) else 0.0
                f_can_fire = 1.0 if _can_fire(self.drone_types[fid]) else 0.0
                f_can_ram = 1.0 if _can_ram(self.drone_types[fid]) else 0.0
                friendlies_arr[slot] = [rel_x, rel_y, rel_z, connected, f_is_master, f_can_fire, f_can_ram, 0.0]
                fmask[slot] = 1.0
                slot += 1

            # Enemies: blues use camera + mesh; reds always see true positions (full-field encoding).
            enemies_arr = np.zeros((MAX_ENEMY_SLOTS, ENEMY_DIM), dtype=np.float32)
            emask = np.zeros(MAX_ENEMY_SLOTS, dtype=np.float32)
            slot = 0
            known = self.known_enemies.get(aid, {})
            red_global = self._team_of(aid) == "red"
            rel_scale = float(self.field_size_diag) if red_global else float(self.camera_range)
            enemies_ordered = sorted(
                enemy_ids,
                key=lambda e: _dist(pos, self.positions[e]) if self._is_alive(e) else float("inf"),
            )
            for eid in enemies_ordered:
                if slot >= MAX_ENEMY_SLOTS:
                    break
                if not self._is_alive(eid):
                    continue
                camera_visible = _dist(pos, self.positions[eid]) <= self.camera_range
                if red_global:
                    epos = self.positions[eid]
                    vis = 1.0
                elif camera_visible:
                    epos = self.positions[eid]
                    vis = 1.0
                elif eid in known:
                    epos = known[eid]
                    vis = 0.0
                else:
                    continue
                rs = max(rel_scale, 1e-6)
                rel_x = np.clip((epos[0] - pos[0]) / rs, -1, 1)
                rel_y = np.clip((epos[1] - pos[1]) / rs, -1, 1)
                rel_z = np.clip((epos[2] - pos[2]) / rs, -1, 1)
                e_can_fire = 1.0 if _can_fire(self.drone_types[eid]) else 0.0
                e_can_ram = 1.0 if _can_ram(self.drone_types[eid]) else 0.0
                e_is_master = 1.0 if self._is_master(eid) else 0.0
                enemies_arr[slot] = [rel_x, rel_y, rel_z, vis, e_can_fire, e_can_ram, e_is_master, 0.0]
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
        velocities = {a: self.velocities.get(a, np.zeros(3)).tolist() for a in self.possible_agents}
        energy = {a: max(0.0, self.lifetimes.get(a, 0.0) / self.base_lifetime_sec) for a in self.possible_agents}
        ammo = {a: self.ammo.get(a, 0) for a in self.possible_agents}
        teams = {a: self._team_of(a) for a in self.possible_agents}
        is_master = {a: self._is_master(a) for a in self.possible_agents}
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

        perception: dict[str, dict] = {}
        for a in self.possible_agents:
            if not self._is_alive(a):
                continue
            p = {
                "known_enemies": {
                    eid: epos.tolist()
                    for eid, epos in self.known_enemies.get(a, {}).items()
                },
                "known_friendlies": {
                    fid: fpos.tolist()
                    for fid, fpos in self.known_friendlies.get(a, {}).items()
                    if self._is_alive(fid)
                },
                "camera_visible": (
                    list(self._enemies_of(a))
                    if self._team_of(a) == "red"
                    else [
                        eid
                        for eid in self._enemies_of(a)
                        if self._is_alive(eid)
                        and _dist(self.positions[a], self.positions[eid]) <= self.camera_range
                    ]
                ),
            }
            # Minimap: cargo sees its assigned objective; reds see every objective.
            if self._team_of(a) == "blue" and self.drone_types.get(a) == "cargo":
                gpos = self._cargo_assigned_goal(a)
                if gpos is not None:
                    p["flag_position"] = gpos.tolist()
                    p["flag_target_radius"] = float(self.CONVOY_TARGET_RADIUS)
            elif self._team_of(a) == "red":
                p["objectives"] = [
                    self.target_positions[i].tolist() for i in range(self.num_targets)
                ]
            perception[a] = p

        state = {
            "field_size_x": float(self.field_size_x),
            "field_size_y": float(self.field_size_y),
            "field_size_z": float(self.field_size_z),
            "fire_range": float(self.fire_range),
            "min_fire_distance": float(self.min_fire_distance),
            "gun_cone_half_rad": float(self.gun_cone_half_rad),
            "positions": positions,
            "velocities": velocities,
            "energy": energy,
            "ammo": ammo,
            "teams": teams,
            "is_master": is_master,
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
            "reward_breakdown": {
                a: dict(
                    self._cumulative_reward_breakdown.get(
                        a, self._empty_reward_breakdown()
                    )
                )
                for a in self.possible_agents
            },
            "distance_traveled": dict(self._distance_traveled),
            "shots_fired": dict(self._shots_fired),
            "shots_hit": dict(self._shots_hit),
            "perception": perception,
        }
        # Omniscient objectives for arena rendering (primary flag = slot 0 for legacy drag).
        state["viz_targets"] = [
            {
                "index": i,
                "kind": "cylinder",
                "position": self.target_positions[i].tolist(),
                "radius_xy": float(self.CONVOY_TARGET_RADIUS),
                "radius": float(self.CONVOY_TARGET_RADIUS),
            }
            for i in range(self.num_targets)
        ]
        if self.target_pos is not None:
            state["viz_flag_position"] = self.target_pos.tolist()
            state["viz_flag_target_radius"] = float(self.CONVOY_TARGET_RADIUS)
        return state
