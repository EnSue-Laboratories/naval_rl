"""Match configuration and physical constants for naval combat.

All lengths are in "world units" on a square sea of size ``map_size``
(bounds [0, map_size]^2); all times are in seconds; one tick = ``dt`` seconds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

# ---- map / time ---------------------------------------------------------
MAP_SIZE = 1000.0
DT = 0.1                 # simulation seconds per tick
TIMEOUT_S = 120.0        # match clock; timeout decides by remaining-HP ratio

# ---- ship hull ----------------------------------------------------------
SHIP_RADIUS = 18.0      # collision radius (world units)
SHIP_TURN_RATE = 1.5    # rad/s bow turning (independent of loadout)
DRAG = 1.0              # 1/s linear drag on velocity (inertia)
BASE_THRUST = 120.0
THRUST_PER_SPEED_PT = 4.0

# ---- turret / shells ----------------------------------------------------
RANGE_LEVELS = 4
RANGE_LEVEL_FACTORS: Tuple[float, ...] = (0.5, 0.75, 1.0, 1.25)
BASE_SHELL_SPEED = 100.0       # px/s at range level 0 (x factor)
SHELL_SPEED_PER_RANGE_PT = 2.0
BASE_SPREAD = 0.015            # rad, angular shot error at zero range
SPREAD_PER_PX = 0.00005        # added rad of error per px of range to target
TURN_SPREAD_PENALTY = 0.035    # extra rad when firing while rotating the turret
SHELL_DAMAGE = 30.0
SHELL_MAX_FLIGHT_S = 12.0
SHELL_RADIUS = 3.0

# ---- turret / reload loadout stats --------------------------------------
BASE_TURRET_RATE = 0.4
TURRET_RATE_PER_POINT = 0.03
RELOAD_S_MAX = 6.0
RELOAD_S_PER_POINT = 0.08

# ---- armor ----------------------------------------------------------------
BASE_HP = 100.0
HP_PER_ARMOR_PT = 3.0

# ---- radar / rewards ----------------------------------------------------
RADAR_RANGE = 450.0
REWARD_WIN = 50.0
REWARD_LOSE = -50.0
HIT_REWARD_PER_DAMAGE = 0.05   # shaping: + per damage dealt, - per damage taken

# ---- observation normalization -------------------------------------------
VEL_NORM = 250.0        # px/s
SHELL_VEL_NORM = 220.0  # px/s
MAX_SHELL_SLOTS = 8     # own in-flight shells tracked per observation


@dataclass(frozen=True)
class MatchConfig:
    """Everything that defines a match. Defaults = the small 1v1 map."""

    map_size: float = MAP_SIZE
    dt: float = DT
    timeout_s: float = TIMEOUT_S

    ship_radius: float = SHIP_RADIUS
    ship_turn_rate: float = SHIP_TURN_RATE
    drag: float = DRAG
    base_thrust: float = BASE_THRUST
    thrust_per_speed_pt: float = THRUST_PER_SPEED_PT

    range_level_factors: Tuple[float, ...] = RANGE_LEVEL_FACTORS
    base_shell_speed: float = BASE_SHELL_SPEED
    shell_speed_per_range_pt: float = SHELL_SPEED_PER_RANGE_PT
    base_spread: float = BASE_SPREAD
    spread_per_px: float = SPREAD_PER_PX
    turn_spread_penalty: float = TURN_SPREAD_PENALTY
    shell_damage: float = SHELL_DAMAGE
    shell_max_flight_s: float = SHELL_MAX_FLIGHT_S

    base_turret_rate: float = BASE_TURRET_RATE
    turret_rate_per_point: float = TURRET_RATE_PER_POINT
    reload_s_max: float = RELOAD_S_MAX
    reload_s_per_point: float = RELOAD_S_PER_POINT
    base_hp: float = BASE_HP
    hp_per_armor_pt: float = HP_PER_ARMOR_PT

    radar_range: float = RADAR_RANGE
    reward_win: float = REWARD_WIN
    reward_lose: float = REWARD_LOSE
    hit_reward_per_damage: float = HIT_REWARD_PER_DAMAGE
    shaping: bool = True  # False = pure win/lose terminal reward only

    islands: Tuple[Tuple[float, float, float], ...] = ()  # (x, y, radius)
    spawn_margin: float = 100.0

    def spawns(self) -> Dict[str, Tuple[Tuple[float, float], float]]:
        """{agent: ((x, y), heading)} — west/east midline, facing each other."""
        m = self.map_size
        return {
            "ship_0": ((self.spawn_margin, m / 2.0), 0.0),
            "ship_1": ((m - self.spawn_margin, m / 2.0), math.pi),
        }
