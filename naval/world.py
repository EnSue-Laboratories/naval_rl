"""Deterministic match simulation: ships, turrets, shells, torpedoes, missiles,
islands, damage.

All randomness (shell spread) is drawn from a single ``numpy.random.Generator``
passed in at construction, so a fixed seed + fixed action stream fully
determines the match.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .config import (IFF_CORRIDOR, IFF_MARGIN, PART_CHANCE, PART_DURATION, PARTS,
                     RANGE_LEVELS, MatchConfig, SHELL_RADIUS, SALVO_OPTIONS, TORPEDO_IFF_DEG,
                     TORPEDO_IFF_PAD)
from .loadout import Loadout
from .ships import ShipClass, get_class

#: (throttle, turn, turret, range_level, fire, launch, missile) — "hold everything"
HOLD_ACTION = (1, 1, 1, 0, 0, 0, 0)


@dataclass
class Charge:
    """An anti-submarine weapon on its way: a depth charge sinking at its
    drop point, or an ASW rocket pattern flying to its landing point. It
    goes off after ``t_left`` s, hurting only SUBMERGED submarines within
    ``radius`` of (x, y)."""
    id: int
    owner: str
    kind: str                 # "depth_charge" | "asw_rocket"
    x: float                  # where it goes off
    y: float
    t_left: float
    radius: float
    damage: float
    sx: float = 0.0           # rocket: launch point (for the viewer)
    sy: float = 0.0


@dataclass
class Decoy:
    """An anti-torpedo decoy (诱饵) drifting where it was dropped: enemy
    torpedoes passing within ``radius`` may take it (``decoy_p``, once per
    torpedo) and blow up harmlessly."""
    id: int
    owner: str
    team: int
    x: float
    y: float
    t_left: float
    radius: float


@dataclass
class Att:
    """An anti-torpedo torpedo (反鱼雷) homing on enemy torpedo ``target``."""
    id: int
    owner: str
    target: int               # Torpedo.id
    x: float
    y: float
    t_left: float


@dataclass
class Shell:
    """An artillery shell in flight towards a fixed impact point (tx, ty).

    It cannot hit anything mid-flight (it arcs over the sea); it explodes at
    the impact point after ``flight`` seconds. Islands still block it.
    """
    owner: str
    x: float
    y: float
    vx: float
    vy: float
    tx: float
    ty: float
    flight: float
    age: float = 0.0
    damage: float = 30.0      # per hit (from the shooter's gun)
    effect: float = 1.0       # x fire / part / detonation chances (gun calibre)
    calibre: float = 76.0     # mm (CIWS: heavy shells are harder to kill)
    ciws_engaged: bool = False   # a CIWS already fired at it (at most once per shell)
    battery: str = "main"     # "main" (policy-fired) | "secondary" / "ciws" (automatic)

    @property
    def t_left(self) -> float:
        return max(0.0, self.flight - self.age)


@dataclass
class Torpedo:
    """A straight-running torpedo (``homing``: it turns gently towards the
    nearest enemy hull / decoy in its seeker cone). It hits the first ship
    (any but its launcher) whose hull capsule it touches; after ``max_run``
    px it sinks."""
    id: int
    owner: str
    x: float
    y: float
    heading: float
    speed: float
    run: float = 0.0          # px travelled so far
    tried: tuple = ()         # decoy ids this torpedo has already passed
    homing: bool = False      # refit 猫猫号: seeker turns it towards a contact
    damage: Optional[float] = None   # None: cfg.torpedo_damage (air-dropped: their own)
    max_run: Optional[float] = None  # None: cfg.torpedo_max_run
    flood: float = 0.0        # s of flooding a hit causes (air-dropped torpedo)
    src: str = ""             # "plane" (torpedo bomber) | "helo" (ASW helicopter)

    @property
    def vx(self) -> float:
        return self.speed * math.cos(self.heading)

    @property
    def vy(self) -> float:
        return self.speed * math.sin(self.heading)


@dataclass
class Smoke:
    """A smoke screen: a circle that blocks radar / eye sight lines through
    it (both ways; sonar still works) until ``t_left`` runs out."""
    id: int
    owner: str
    x: float
    y: float
    radius: float
    t_left: float


def _seg_hits_circle(ax: float, ay: float, bx: float, by: float,
                     cx: float, cy: float, r: float) -> bool:
    """Whether segment a-b passes within ``r`` of (cx, cy)."""
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    u = 0.0 if L2 <= 1e-12 else max(0.0, min(1.0, ((cx - ax) * dx + (cy - ay) * dy) / L2))
    px, py = ax + u * dx - cx, ay + u * dy - cy
    return px * px + py * py <= r * r


@dataclass
class Missile:
    """A homing missile (``kind`` "missile") or interceptor ("interceptor").

    A missile flies at ``speed`` and turns towards its ``target`` ship
    (pure pursuit, at most ``turn_rate`` rad/s) until it touches that
    ship's hull capsule; an interceptor does the same towards the missile
    with id ``target_id`` and, on reaching it, kills it with a probability.
    """
    id: int
    owner: str
    kind: str                 # "missile" | "interceptor"
    x: float
    y: float
    heading: float
    speed: float
    turn_rate: float
    max_flight: float
    target: str = ""          # missile: the locked ship
    target_id: int = 0        # interceptor: the missile it chases
    age: float = 0.0
    chased_by: int = 0        # missile: id of the interceptor assigned to it (0 = none)
    damage: float = 150.0     # missile: warhead damage (from the launcher's class)
    src: str = ""             # "plane": released by a carrier's strike plane
    vs: str = ""              # ship SAM ("ssam"): "plane" | "missile" (what target_id is)
    p: float = 0.0            # ship SAM: kill chance on reaching the target
    wpn: str = ""             # ship SAM: weapon name for events (bb_sam / area_sam / sr_sam)

    @property
    def vx(self) -> float:
        return self.speed * math.cos(self.heading)

    @property
    def vy(self) -> float:
        return self.speed * math.sin(self.heading)

    def steer(self, tx: float, ty: float, dt: float) -> None:
        """Turn towards (tx, ty) by at most turn_rate * dt, then fly dt."""
        want = math.atan2(ty - self.y, tx - self.x)
        d = _wrap(want - self.heading)
        lim = self.turn_rate * dt
        self.heading = _wrap(self.heading + max(-lim, min(lim, d)))
        self.x += self.speed * math.cos(self.heading) * dt
        self.y += self.speed * math.sin(self.heading) * dt
        self.age += dt


@dataclass
class Plane:
    """A carrier aircraft (scripted, never policy-driven): a strike plane
    (``kind`` "strike", 小鹈鹕) or the AEW plane ("aew", 预警机). ``owner``
    is the carrier. Strike states: "out" (to the target), "home" (back to
    the carrier); the AEW is always "orbit"."""
    id: int
    owner: str
    kind: str                 # "strike" | "aew"
    x: float
    y: float
    heading: float
    speed: float
    state: str = "out"        # "out" | "home" | "orbit"
    loadout: str = "antiship"
    target: str = ""          # ship it is sent against
    tx: float = 0.0           # where it is heading (last known target position)
    ty: float = 0.0
    missiles: int = 0
    flown: float = 0.0        # px flown this sortie (fuel)
    chased_by: int = 0        # id of an enemy interceptor (SAM) after it
    phase: float = 0.0        # AEW / patrol: orbit angle (fighters: CAP fan offset)
    cd: float = 0.0           # s until its next drop / air-to-air shot
    orbit: float = 0.0        # patrol orbit angle (ASW search / CAP)
    fuel: float = 2000.0      # px it may fly this sortie (cfg.plane_range / plane_asw_range)
    gun: int = 0              # attack plane: 30 mm bursts left
    passes: int = 0           # attack plane: strafing passes flown
    leg: str = ""             # attack plane: "" (running in) | "extend" (running out)
    lx: float = 0.0           # attack plane: extend point
    ly: float = 0.0
    iff_held: bool = False    # attack plane: bombs held off a friendly hull (logged once)


def sail_factor(cfg, heading: float, wind: float) -> float:
    """Fraction of a sailing ship's top speed on ``heading`` with the wind
    blowing toward ``wind`` (rad): full speed up to ``sail_full_deg`` off
    the downwind direction (running / reaching), falling linearly to
    ``sail_close_frac`` at ``sail_close_deg`` (close-hauled) and on to
    ``sail_nogo_frac`` at ``sail_nogo_deg`` and beyond (the no-go zone,
    within ~35 deg of the wind's eye)."""
    off = math.degrees(abs(math.atan2(math.sin(heading - wind), math.cos(heading - wind))))
    if off <= cfg.sail_full_deg:
        return 1.0
    if off <= cfg.sail_close_deg:
        k = (off - cfg.sail_full_deg) / (cfg.sail_close_deg - cfg.sail_full_deg)
        return 1.0 + (cfg.sail_close_frac - 1.0) * k
    if off <= cfg.sail_nogo_deg:
        k = (off - cfg.sail_close_deg) / (cfg.sail_nogo_deg - cfg.sail_close_deg)
        return cfg.sail_close_frac + (cfg.sail_nogo_frac - cfg.sail_close_frac) * k
    return cfg.sail_nogo_frac


def _wrap(a: float) -> float:
    """Angle wrapped to (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Ship:
    __slots__ = (
        "agent", "x", "y", "vx", "vy", "heading", "turret",
        "hp", "max_hp", "thrust", "turret_rate", "max_range", "shell_ranges",
        "reload_time", "reload_t", "dead", "burn_t", "burn_by",
        "damage_control", "last_hit_t", "repairing", "parts", "flood_by",
        "throttle_in", "turn_in", "turret_in", "range_level",
        "ship_class", "team", "turn_rate", "hull_half_len", "hull_beam",
        "gun_mounts", "barrels", "barrel_gap", "shell_damage", "shell_speed",
        "base_spread", "spread_per_px", "range_spread_frac", "turn_spread_penalty",
        "effect_scale", "rapid_fire", "radar_range", "detonation_mult",
        "heal_radius", "heal_rate", "cargo", "cargo_max", "thrust_full", "thrust_empty",
        "healed", "torpedo_tubes", "tube_left", "satellite",
        "vls_cells", "vls_left", "intercept_left", "salvo_left", "salvo_t", "salvo_target", "salvo_n",
        "interceptors_left", "calibre_mm", "ciws_left", "sonar_range", "telescope",
        "rangefinder", "fire_control_arc", "armor", "sec", "sec_reload_t", "missile_damage", "vls_per_missile",
        "interceptors", "submarine", "submerged", "dive_t", "dive_dir", "thrust_submerged",
        "nukes_left", "nuke_prep_t", "nuke_prep", "quiet_speed", "emp_left", "emp_t",
        "torp_speed_mult", "torp_homing",
        "asw", "ping_cd", "ping_t", "dc_cd", "rocket_cd", "alert_t", "alert_by", "alert_xy",
        "sail", "bs", "bs_left", "boarding", "board_t", "point_defense", "intercept_stock",
        "big_launchers", "big_damage", "big_cooldown", "big_left", "smoke_left",
        "auto_asw", "heavy_armor", "shell_armor", "torpedo_armor", "v2_head", "light_arms", "ak_t", "rpg_t", "rpg_left",
        "mg_mounts", "mg_dmg", "mg_t", "mg_reload_mult", "mg_range_mult", "ciws_p_mult",
        "ciws_surface_mult", "ciws_surface_dmg_mult", "ciws_missile_p", "ciws_missile_range",
        "auto_iff",
        "torpedo_iff", "_emp_speed", "air_wing", "deck_ready", "rearm", "planes_lost", "air_cmd",
        "air_loadout", "launch_t", "catapults", "aew", "aew_up", "aew_t", "air_target", "uw_left", "decoys_left", "decoy_cd", "atts_left", "att_cd",
        "sam_left", "sam_stock", "sam_range", "sam_cd", "sam_area", "sam_name",
        "helo", "helo_up", "helo_t", "helo_lost", "strike2", "mg_down", "flood_rate",
        "air_launched",
    )

    def __init__(self, agent: str, stats: Dict, x: float, y: float, heading: float,
                 team: int = 0):
        """``stats``: a ``ShipClass.stats()`` dict; ``team``: allies share it."""
        self.agent = agent
        self.team = team
        self.x, self.y = x, y
        self.vx = self.vy = 0.0
        self.heading = heading
        self.turret = heading          # independent turret heading
        self.max_hp = stats["max_hp"]
        self.hp = stats["max_hp"]
        self.thrust = stats["thrust"]
        self.turret_rate = stats["turret_rate"]
        self.max_range: float = stats["max_range"]
        self.shell_ranges: Tuple[float, ...] = stats["shell_ranges"]
        self.reload_time = stats["reload_s"]
        self.reload_t = 0.0
        self.dead = False
        self.burn_t = 0.0              # seconds of fire left (0 = not burning)
        self.burn_by = ""              # agent credited with the fire damage
        self.damage_control = False    # set by World from cfg.dc_min_hp
        self.last_hit_t = -1e9
        self.repairing = False
        self.parts = {p: 0.0 for p in PARTS}   # seconds until each part is fixed
        self.flood_by = ""
        # per-tick action inputs (replayed + kept consistent within a tick)
        self.throttle_in = 1
        self.turn_in = 1
        self.turret_in = 1
        self.range_level = 0
        # ship-class fields
        self.ship_class: str = stats["ship_class"]
        self.turn_rate: float = stats["turn_rate"]
        self.hull_half_len: float = stats["hull_half_len"]
        self.hull_beam: float = stats["hull_beam"]
        self.gun_mounts: Tuple[float, ...] = tuple(stats["gun_mounts"])
        self.barrels: int = int(stats["barrels"])
        self.barrel_gap: float = stats["barrel_gap"]
        self.shell_damage: float = stats["shell_damage"]
        self.shell_speed: float = stats["shell_speed"]
        self.base_spread: float = stats["base_spread"]
        self.spread_per_px: float = stats["spread_per_px"]
        self.range_spread_frac: float = stats["range_spread_frac"]
        self.turn_spread_penalty: float = stats["turn_spread_penalty"]
        self.effect_scale: float = stats["effect_scale"]
        self.rapid_fire: bool = bool(stats["rapid_fire"])
        self.radar_range: float = stats["radar_range"]
        self.detonation_mult: float = stats["detonation_mult"]
        self.heal_radius: float = stats["heal_radius"]
        self.heal_rate: float = stats["heal_rate"]
        self.cargo: float = stats["cargo"]          # healing HP left on board
        self.cargo_max: float = stats["cargo"]
        self.thrust_full: float = stats["thrust"]   # top-speed thrust at full cargo ...
        self.thrust_empty: float = stats["thrust_empty"]   # ... and with an empty hold
        self.healed = 0.0                           # HP given to allies last tick
        # torpedo tubes: fixed directions (rad, rel. to the bow); seconds until
        # each is loaded again (0 = loaded; every tube starts loaded)
        self.torpedo_tubes: Tuple[float, ...] = tuple(
            math.radians(a) for a in stats.get("torpedo_tubes", ()))
        self.tube_left: List[float] = [0.0] * len(self.torpedo_tubes)
        self.satellite: bool = bool(stats.get("satellite", False))
        # missile VLS: seconds until the next missile / interceptor launch
        self.vls_cells: int = int(stats.get("vls_cells", 0))
        self.vls_left = 0.0
        self.intercept_left = 0.0
        self.salvo_left = 0          # missiles of the current salvo still to fire
        self.salvo_t = 0.0           # s until the next one
        self.salvo_target = None
        self.salvo_n = 0
        self.interceptors_left = 0   # set by World from cfg.interceptor_stock
        self.calibre_mm: float = float(stats.get("calibre_mm", 76.0))
        # CIWS: seconds until each mount can engage again (0 = ready)
        self.ciws_left: List[float] = [0.0] * int(stats.get("ciws", 0))
        self.sonar_range: float = float(stats.get("sonar_range", 0.0))
        self.telescope: float = float(stats.get("telescope", 0.0))
        self.rangefinder: bool = bool(stats.get("rangefinder", False))
        self.fire_control_arc: float = float(stats.get("fire_control_arc", 0.0))
        self.armor: bool = bool(stats.get("armor", False))
        self.sec: Optional[Dict] = stats.get("secondary")    # 副炮 spec (automatic)
        self.sec_reload_t = 0.0
        self.missile_damage: float = float(stats.get("missile_damage", 150.0))
        self.vls_per_missile: float = float(stats.get("vls_per_missile", 2.5))
        self.interceptors: bool = bool(stats.get("interceptors", True))
        # point-defence interceptors without a VLS (柯基号): limited stock
        self.point_defense: bool = bool(stats.get("point_defense", False))
        self.intercept_stock: int = int(stats.get("intercept_stock", 0))
        # submarine: submerged state, dive / surface switch in progress
        # (dive_t s left; dive_dir +1 diving, -1 surfacing), nuclear missile
        self.submarine: bool = bool(stats.get("submarine", False))
        self.submerged = False
        self.dive_t = 0.0
        self.dive_dir = 0
        self.thrust_submerged: float = float(stats.get("thrust_submerged", stats["thrust"]))
        self.nukes_left: int = int(stats.get("nukes", 0))
        self.nuke_prep_t = 0.0       # s of launch preparation left (0 = none)
        self.nuke_prep: float = float(stats.get("nuke_prep", 15.0))   # full countdown
        # 猫猫号 refit: quiet running threshold (px/s, 0 = never), EMP missiles
        # left, EMP disable time left on THIS ship (any class), torpedo kit
        self.quiet_speed: float = float(stats.get("quiet_speed", 0.0))
        self.emp_left: int = int(stats.get("emp_missiles", 0))
        self.emp_t: float = 0.0
        self.torp_speed_mult: float = float(stats.get("torpedo_speed_mult", 1.0))
        self.torp_homing: bool = bool(stats.get("torpedo_homing", False))
        self._emp_speed: float = 0.5   # set by World from cfg.emp_speed_mult
        # anti-submarine kit (柯基号): cooldowns, active-ping reveal time;
        # a submarine that hears a ping knows the pinger (alert_by at alert_xy)
        self.asw: bool = bool(stats.get("asw", False))
        self.ping_cd = 0.0
        self.ping_t = 0.0
        self.dc_cd = 0.0
        self.rocket_cd = 0.0
        self.alert_t = 0.0
        self.alert_by = ""
        self.alert_xy = (0.0, 0.0)
        # pirates: sails (speed follows the wind), broadsides (s until the
        # left / right side is loaded again; both start loaded), boarding
        # (s spent alongside each crippled enemy)
        self.sail: bool = bool(stats.get("sail", False))
        self.bs: Optional[Dict] = stats.get("broadside")
        self.bs_left: List[float] = [0.0, 0.0]
        self.boarding: bool = bool(stats.get("boarding", False))
        self.board_t: Dict[str, float] = {}
        # 狗子号 v2: big-missile launchers (own cooldowns), smoke screens,
        # automatic ASW rockets, heavy armour vs missiles / torpedoes
        self.big_launchers: int = int(stats.get("big_launchers", 0))
        self.big_damage: float = float(stats.get("big_missile_damage", 300.0))
        self.big_cooldown: float = float(stats.get("big_cooldown", 30.0))
        self.big_left: List[float] = [0.0] * self.big_launchers
        self.smoke_left: int = int(stats.get("smoke", 0))
        self.auto_asw: bool = bool(stats.get("auto_asw", False))
        self.heavy_armor: float = float(stats.get("heavy_armor", 1.0))
        self.shell_armor: float = float(stats.get("shell_armor", 1.0))
        self.torpedo_armor: float = float(stats.get("torpedo_armor", self.heavy_armor))
        self.decoys_left: int = int(stats.get("decoys", 0))
        self.uw_left: int = int(stats.get("uw_missiles", 0))
        self.decoy_cd: float = 0.0
        self.atts_left: int = int(stats.get("atts", 0))
        self.att_cd: float = 0.0
        # missile head 1-5 medium salvo, 6 big pair, 7 smoke (狗子号 v2)
        self.v2_head: bool = self.big_launchers > 0 or self.smoke_left > 0
        # skiff crew light weapons: s since the last AK burst / RPG, RPGs left
        self.light_arms: bool = bool(stats.get("light_arms", False))
        self.ak_t = 1e9                  # loaded at the start
        self.rpg_t = 1e9
        self.rpg_left = 0                # set by World from cfg.rpg_stock
        mgd = stats.get("mg_damage")
        self.mg_dmg: Optional[float] = float(mgd) if mgd is not None else None
        self.mg_mounts: Tuple[Tuple[float, float], ...] = tuple(
            tuple(m) for m in stats.get("mg_mounts", ()))
        self.mg_t = 1e9                  # loaded at the start
        self.mg_reload_mult = float(stats.get("mg_reload_mult", 1.0))
        self.mg_range_mult = float(stats.get("mg_range_mult", 1.0))
        self.ciws_p_mult = float(stats.get("ciws_p_mult", 1.0))
        self.ciws_surface_mult = float(stats.get("ciws_surface_mult", 1.0))
        self.ciws_surface_dmg_mult = float(stats.get("ciws_surface_dmg_mult", 1.0))
        self.ciws_missile_p = float(stats.get("ciws_missile_p", 0.0))
        self.ciws_missile_range = float(stats.get("ciws_missile_range", 300.0))
        self.auto_iff = bool(stats.get("auto_iff", False))
        self.torpedo_iff = bool(stats.get("torpedo_iff", False))
        # aircraft carrier: strike planes in the air wing; ``deck`` holds the
        # rearm time left of every plane on deck (0 = ready to launch); the
        # rest are airborne (World.planes) or lost. ``air_cmd`` is the last
        # air order (0 hold, 1 strike, 2 recall, 3 strike at the turret
        # target); ``aew_up`` = the AEW plane is airborne (full-map sight);
        # ``aew_t`` = s until a lost AEW is replaced
        self.air_wing: int = int(stats.get("air_wing", 0))
        self.deck_ready: int = self.air_wing      # on deck, armed, ready to launch
        self.rearm: List[float] = []              # s left for each plane rearming on deck
        self.planes_lost = 0
        self.air_cmd = 0
        self.air_loadout = "antiship"
        self.launch_t = 0.0
        self.catapults: int = max(1, int(stats.get("catapults", 1)))
        self.aew: bool = bool(stats.get("aew", False))
        self.aew_up = False
        self.aew_t = 0.0
        self.air_target = ""
        # refit2: ship SAMs (stock left, per-launcher cooldowns), ASW helicopter
        # (airborne / s until ready on deck / shot down), carrier strike2
        # loadouts, shot-up Gatling mounts (s each stays out), flood rate
        # override while an air-dropped torpedo's flooding lasts (0 = cfg)
        self.sam_stock: int = int(stats.get("sam_stock", 0))
        self.sam_left: int = self.sam_stock
        self.sam_range: float = float(stats.get("sam_range", 0.0))
        self.sam_cd: List[float] = [0.0] * int(stats.get("sam_launchers", 0))
        self.sam_area: bool = bool(stats.get("sam_area", False))
        self.sam_name: str = str(stats.get("sam_name", "ship_sam"))
        self.helo: int = int(stats.get("helo", 0))
        self.helo_up = False
        self.helo_t = 0.0
        self.helo_lost = False
        self.strike2: bool = bool(stats.get("strike2", False))
        self.mg_down: List[float] = [0.0] * len(self.mg_mounts)
        self.flood_rate = 0.0
        self.air_launched: Dict[str, int] = {}   # strike planes launched per loadout

    @property
    def has_vls(self) -> bool:
        return self.vls_cells > 0

    @property
    def surfaced_steady(self) -> bool:
        """On the surface and not switching (a submarine can launch missiles
        only then; any other ship always is)."""
        return not self.submerged and self.dive_t <= 0.0

    @property
    def emp(self) -> bool:
        """Disabled by an EMP pulse right now (refit 猫猫号's EMP missile)."""
        return self.emp_t > 0.0

    @property
    def quiet(self) -> bool:
        """Quiet running: submerged at or below the class quiet speed."""
        return (self.quiet_speed > 0.0 and self.submerged
                and math.hypot(self.vx, self.vy) <= self.quiet_speed + 1e-9)

    def sight(self, cfg) -> float:
        """Detection radius for surface ships: the whole map with a satellite
        link, else radar, or only the visual range while it is down (or for
        a ship without radar, or under an EMP)."""
        if self.submarine and self.submerged:
            return self.sonar_range        # under water: sonar only
        if (self.satellite or self.aew_up) and not self.emp:
            return math.hypot(cfg.map_size, cfg.map_size)   # satellite / AEW link
        eyes = max(cfg.visual_range, self.telescope)
        if self.parts["radar"] > 0.0 or self.radar_range <= 0.0 or self.emp:
            return eyes
        return max(self.radar_range, eyes)

    def torpedo_detect(self, cfg) -> float:
        """Radius within which this ship notices enemy torpedoes: the eye
        (cfg.torpedo_detect) or its sonar, whichever reaches farther.
        (Submarines later: sonar will also be the only way to see a
        submerged submarine.)"""
        return max(cfg.torpedo_detect, self.sonar_range)

    def update_cargo_speed(self) -> None:
        """Top speed moves linearly from full-cargo to empty-hold speed as
        the cargo is used up (no-op for ships without a hold)."""
        if self.cargo_max > 0.0:
            used = 1.0 - self.cargo / self.cargo_max
            self.thrust = self.thrust_full + (self.thrust_empty - self.thrust_full) * used

    def tube_point(self, k: int) -> Tuple[float, float]:
        """World position of tube ``k`` (on the hull outline, in its direction)."""
        a = self.torpedo_tubes[k]
        lx, ly = math.cos(a) * self.hull_half_len, math.sin(a) * self.hull_beam
        ch, sh = math.cos(self.heading), math.sin(self.heading)
        return self.x + lx * ch - ly * sh, self.y + lx * sh + ly * ch

    def best_tube(self, cfg, loaded_only: bool = True) -> Tuple[int, float]:
        """(index, |angle| between tube and turret bearing) of the closest
        (loaded) tube, or (-1, pi) if there is none."""
        best, best_d = -1, math.pi
        for k, a in enumerate(self.torpedo_tubes):
            if loaded_only and self.tube_left[k] > 0.0:
                continue
            d = abs(_wrap(self.turret - (self.heading + a)))
            if d < best_d:
                best, best_d = k, d
        return best, best_d

    def thrust_now(self) -> float:
        k = 0.5 if self.parts["engine"] > 0.0 else 1.0
        if self.parts["flooding"] > 0.0:
            k *= 0.8
        if self.emp_t > 0.0:
            k *= self._emp_speed
        return (self.thrust_submerged if self.submerged else self.thrust) * k


class World:
    def __init__(self, cfg: MatchConfig, loadouts: Dict[str, Optional[Loadout]],
                 rng: np.random.Generator, spawns: Dict[str, Tuple[Tuple[float, float], float]],
                 classes: Optional[Dict[str, str]] = None,
                 teams: Optional[Dict[str, int]] = None):
        """``loadouts``: agent -> Loadout (``None`` for classes without one);
        ``classes``: agent -> ship-class name (default patrol);
        ``teams``: agent -> team id (default: every ship its own team)."""
        self.cfg = cfg
        self.rng = rng
        self.t = 0.0
        self.shells: List[Shell] = []
        self.torpedoes: List[Torpedo] = []
        self._torp_id = 0
        self.missiles: List[Missile] = []    # anti-ship missiles + interceptors
        self.planes: List[Plane] = []        # carrier aircraft in the air
        # anti-sub air contacts: team -> {sub agent: world time the contact lasts}
        self.air_spot: Dict[int, Dict[str, float]] = {}
        # torpedo datum (carrier sides): team -> (x, y, time) of the latest
        # enemy torpedo launch point, backtracked along a torpedo it detected
        self.sub_datum: Dict[int, Tuple[float, float, float]] = {}
        self._plane_id = 0
        self._missile_id = 0
        self._ciws_tried: Set[Tuple[str, int]] = set()   # (ship, missile id): Phalanx tries
        self.charges: List[Charge] = []      # depth charges + ASW rockets (反潜)
        self._charge_id = 0
        self.smokes: List[Smoke] = []        # smoke screens (狗子号 v2)
        self.decoys: List[Decoy] = []        # anti-torpedo decoys
        self.atts: List[Att] = []            # anti-torpedo torpedoes in flight
        self._decoy_id = 0
        self._smoke_id = 0
        self.event_log: List[dict] = []
        self.ships: Dict[str, Ship] = {}
        self._tick_n = 0                     # bumps every step: invalidates caches
        self._near_cache: Dict[Tuple[str, bool], Optional[str]] = {}
        self._near_tick = -1
        # scenario target hint (缉私 mode): ``hint(a) -> agent | None``; when it
        # names a live enemy in ``a``'s sight, that enemy is ``a``'s primary
        # target (observation block, aim) and its missile lock
        self.target_hint = None
        # 缉私 mode with aircraft (env sets it): (cx, cy, r) of the protected
        # zone. Carrier planes then sort targets for the swarm (see
        # ``air_target``), re-pick from where the plane is, and attack planes
        # hold their bombs near friendly hulls. None = stock behaviour.
        self.smuggle_zone = None
        # wind (sailing ships): direction it blows toward; env.reset may set it
        self.wind: float = float(cfg.wind_dir) if cfg.wind_dir is not None else math.pi
        classes = classes or {}
        teams = teams or {}
        for n, (a, lo) in enumerate(loadouts.items()):
            (sx, sy), sh = spawns[a]
            sc: ShipClass = get_class(classes.get(a))
            self.ships[a] = Ship(a, sc.stats(cfg, lo), sx, sy, sh, team=teams.get(a, n))
            self.ships[a].damage_control = self.ships[a].max_hp > cfg.dc_min_hp
            self.ships[a].interceptors_left = (self.ships[a].intercept_stock
                                               or int(cfg.interceptor_stock))
            if self.ships[a].light_arms:
                self.ships[a].rpg_left = int(cfg.rpg_stock)
            self.ships[a]._emp_speed = float(cfg.emp_speed_mult)

    def spawn_ship(self, a: str, cls: Optional[str], loadout: Optional[Loadout],
                   x: float, y: float, heading: float, team: int) -> "Ship":
        """(Re)create ship ``a`` at full strength (wave mode reuses dead slots)."""
        sc: ShipClass = get_class(cls)
        s = Ship(a, sc.stats(self.cfg, loadout), x, y, heading, team=team)
        s.damage_control = s.max_hp > self.cfg.dc_min_hp
        s.interceptors_left = s.intercept_stock or int(self.cfg.interceptor_stock)
        if s.light_arms:
            s.rpg_left = int(self.cfg.rpg_stock)
        s._emp_speed = float(self.cfg.emp_speed_mult)
        self.ships[a] = s
        self._tick_n += 1
        return s

    def nearest_enemy(self, a: str, visible_only: bool = False) -> Optional[str]:
        """Nearest live enemy of ``a`` (prefers ones ``a`` can see). Falls back
        to any enemy ship (dead included) so 1v1 code always gets "the other
        ship"; ``None`` only if ``a`` has no enemy at all. Cached per world
        tick: call ``invalidate()`` after editing ships by hand."""
        if self._near_tick != self._tick_n:          # positions moved: recompute
            self._near_cache.clear()
            self._near_tick = self._tick_n
        key = (a, visible_only)
        if key not in self._near_cache and self.target_hint is not None:
            h = self.target_hint(a)
            if h is not None:
                self._near_cache[key] = h
        if key in self._near_cache:
            return self._near_cache[key]
        s = self.ships[a]
        names = [k for k, t in self.ships.items() if k != a and t.team != s.team]
        if not names:
            self._near_cache[key] = None
            return None
        xy = np.array([(self.ships[k].x, self.ships[k].y) for k in names])
        d = np.hypot(xy[:, 0] - s.x, xy[:, 1] - s.y)          # vectorised distances
        order = sorted(range(len(names)), key=lambda i: (d[i], names[i]))
        best_live = best_any = None
        found = None
        for i in order:
            k = names[i]
            if best_any is None:
                best_any = k
            if self.ships[k].dead:
                continue
            if best_live is None:
                best_live = k
            if self.can_see(a, k):
                found = k
                break
        if visible_only:
            out = found
        else:
            out = found or best_live or best_any
        self._near_cache[key] = out
        return out

    def invalidate(self) -> None:
        """Drop per-tick caches (after moving / killing ships by hand)."""
        self._tick_n += 1

    def _lockable(self, a: str, t: str) -> bool:
        """Whether ``a`` holds a missile lock on ship ``t`` (live enemy, not
        submerged, inside ``a``'s sight)."""
        s, ts = self.ships[a], self.ships.get(t)
        if ts is None or ts.dead or s.dead or ts.team == s.team or ts.submerged:
            return False
        return (math.hypot(ts.x - s.x, ts.y - s.y) <= s.sight(self.cfg)
                and not self.smoked(s, ts))

    def missile_target(self, a: str) -> Optional[str]:
        """Salvo target allocation: among the locked enemies outside the
        minimum range, the one with the fewest missiles already inbound from
        ``a``'s team (nearest first on ties). 1v1: the lock target."""
        s = self.ships[a]
        inbound: Dict[str, int] = {}
        for m in self.missiles:
            if m.kind == "missile" and m.target and self.ships[m.owner].team == s.team:
                inbound[m.target] = inbound.get(m.target, 0) + 1
        for o in self.ships.values():          # salvos already started count too
            if o.team == s.team and o.salvo_left > 0 and o.salvo_target:
                inbound[o.salvo_target] = inbound.get(o.salvo_target, 0) + o.salvo_left
        best, key = None, None
        for t_a in self.ships:
            if not self._lockable(a, t_a) or self._too_close(a, t_a):
                continue
            ts = self.ships[t_a]
            k = (inbound.get(t_a, 0), math.hypot(ts.x - s.x, ts.y - s.y), t_a)
            if key is None or k < key:
                best, key = t_a, k
        return best

    def missile_retarget(self, a: str) -> Tuple[Optional[str], bool]:
        """Per-missile target pick inside a rippled salvo (multi-target
        salvos, wpd: 导弹锁定多个目标). With fewer than two lockable enemies
        it returns (None, False) and the salvo keeps its target (1v1
        unchanged). Otherwise every missile goes to the locked enemy with the
        most "unmet need": need = HP x (1.5 if it can intercept, else 1.0),
        minus the expected damage already inbound from ``a``'s team
        (missile damage x the chance to get through its interceptors).
        When every target is already covered it returns (None, True): the
        rest of the salvo is not fired (no 8 x 150 at a 220-HP boat)."""
        s = self.ships[a]
        cfg = self.cfg
        cands = [t for t in self.ships
                 if self._lockable(a, t) and not self._too_close(a, t)]
        if len(cands) < 2:
            return None, False
        through = {}
        for t in cands:
            ts = self.ships[t]
            can_int = ((ts.has_vls or (ts.point_defense and ts.interceptors_left > 0))
                       and ts.interceptors and not ts.submerged)
            through[t] = (1.0 - cfg.intercept_p) if can_int else 1.0
        exp = {t: 0.0 for t in cands}
        for m in self.missiles:
            if (m.kind == "missile" and m.target in exp
                    and self.ships[m.owner].team == s.team):
                exp[m.target] += m.damage * through[m.target]
        for o in self.ships.values():            # missiles still to come in salvos
            if (o.team == s.team and o.salvo_left > 0 and o.salvo_target in exp
                    and o is not s):
                exp[o.salvo_target] += o.salvo_left * o.missile_damage * through[o.salvo_target]
        best, key = None, None
        for t in cands:
            ts = self.ships[t]
            factor = 1.5 if through[t] < 1.0 else 1.0
            need = ts.hp * factor - exp[t]
            if need <= 0.0:
                continue
            k = (-need, math.hypot(ts.x - s.x, ts.y - s.y), t)
            if key is None or k < key:
                best, key = t, k
        if best is None:
            return None, True
        return best, False

    # ------------------------------------------------------------------
    def step(self, actions: Dict[str, np.ndarray]) -> Dict:
        """Advance one tick. Returns events / damage bookkeeping / new deaths."""
        cfg = self.cfg
        dt = cfg.dt
        self._tick_n += 1
        events: List[dict] = []
        newly_dead: Set[str] = set()
        dealt = {a: 0.0 for a in self.ships}
        taken = {a: 0.0 for a in self.ships}

        # --- turret rotation, reload, firing (pre-move positions) ---
        for a, s in self.ships.items():
            if s.dead:
                continue
            act = _norm_action(actions.get(a))
            s.throttle_in, s.turn_in, s.turret_in, s.range_level, fire, launch, fire_msl = act
            level = min(s.range_level, len(s.shell_ranges) - 1)
            s.range_level = level
            if s.parts["rudder"] > 0.0:      # jammed rudder: bow can't turn
                s.turn_in = 1
            if s.parts["turret"] > 0.0:      # jammed turret: can't rotate
                s.turret_in = 1
            if s.turn_in == 0:
                s.heading += s.turn_rate * dt
            elif s.turn_in == 2:
                s.heading -= s.turn_rate * dt
            if s.turret_in == 0:
                s.turret += s.turret_rate * dt
            elif s.turret_in == 2:
                s.turret -= s.turret_rate * dt
            s.reload_t += dt
            if s.emp_t > 0.0:                # EMP: counts down; weapons dead meanwhile
                left = s.emp_t - dt
                s.emp_t = left if left > 1e-6 else 0.0
                if s.emp_t <= 0.0:
                    events.append({"type": "emp_end", "agent": a})
            emp = s.emp_t > 0.0
            # rapid-fire guns tolerate float drift and keep the leftover time,
            # so e.g. a 0.25 s reload fires every 3rd / 2nd tick (0.25 s average)
            ready = s.reload_t >= s.reload_time - (1e-9 if s.rapid_fire else 0.0)
            if fire == 1 and ready and not emp:
                # spread depends only on what the shooter chose (aimed
                # distance, turret motion), never on the true enemy position
                aim = s.shell_ranges[level]
                bearing = s.turret
                if s.rangefinder:      # 测距仪: aim at the locked enemy's true distance
                    tgt = self.lock_target(a)
                    if tgt is not None:
                        ts = self.ships[tgt]
                        aim = min(s.max_range, max(cfg.ship_radius * 2.0,
                                                   math.hypot(ts.x - s.x, ts.y - s.y)))
                        tb = math.atan2(ts.y - s.y, ts.x - s.x)
                        if abs(_wrap(tb - s.turret)) <= s.fire_control_arc:
                            bearing = tb   # director: laser-aimed at where it is now
                spread = (s.base_spread
                          + s.spread_per_px * aim
                          + (s.turn_spread_penalty if s.turret_in in (0, 2) else 0.0))
                # salvo: every mount (patrol: fore + aft turret) and barrel aims
                # at the same point (turret bearing x aimed distance from the
                # ship's centre), each shell with its own spread
                ax = s.x + math.cos(bearing) * aim
                ay = s.y + math.sin(bearing) * aim
                mounts = [(off, 0.0) for off in s.gun_mounts]
                split = self._split_target(a, s) if len(mounts) >= 4 else None
                if split is not None:
                    # fleet: the aft mounts lay on a second enemy (director-aimed)
                    fwd = [m for m in mounts if m[0] >= 0.0]
                    aft = [m for m in mounts if m[0] < 0.0]
                    t2 = self.ships[split]
                    aim2 = min(s.max_range, math.hypot(t2.x - s.x, t2.y - s.y))
                    sp2 = s.base_spread + s.spread_per_px * aim2
                    self._fire_salvo(a, s, aft, s.barrels, s.barrel_gap, t2.x, t2.y, aim2, sp2,
                                     s.range_spread_frac, s.shell_speed, s.shell_damage,
                                     s.effect_scale, s.calibre_mm, "main", level, events)
                    mounts = fwd
                self._fire_salvo(a, s, mounts, s.barrels, s.barrel_gap, ax, ay, aim, spread,
                                 s.range_spread_frac, s.shell_speed, s.shell_damage,
                                 s.effect_scale, s.calibre_mm, "main", level, events)
                s.reload_t = max(0.0, s.reload_t - s.reload_time) if s.rapid_fire else 0.0
            if s.sec is not None and not emp:
                self._fire_secondary(a, s, events)
            if s.light_arms:
                self._fire_light_arms(a, s, dt, events)
            if s.mg_mounts and not emp:
                self._fire_mg(a, s, dt, events)
            if s.bs is not None:
                self._fire_broadside(a, s, fire == 1, level, dt, events)
            # torpedo tubes reload on their own; a launch fires one torpedo
            # along the turret bearing from the closest loaded tube within the arc
            for k in range(len(s.tube_left)):
                left = s.tube_left[k] - dt
                s.tube_left[k] = left if left > 1e-6 else 0.0   # no float residue
            if launch == 1 and s.torpedo_tubes:
                k, off = s.best_tube(cfg)
                if k >= 0 and off <= math.radians(cfg.torpedo_arc_deg) + 1e-9:
                    tx, ty = s.tube_point(k)
                    if s.torpedo_iff and self.torpedo_path_blocked(s, tx, ty, s.turret):
                        events.append({"type": "torpedo_hold", "agent": a, "reason": "iff"})
                        k = -1                       # IFF: tube stays loaded
                if k >= 0 and off <= math.radians(cfg.torpedo_arc_deg) + 1e-9:
                    self._torp_id += 1
                    tp = Torpedo(self._torp_id, a, tx, ty, s.turret,
                                 cfg.torpedo_speed * s.torp_speed_mult, homing=s.torp_homing)
                    self.torpedoes.append(tp)
                    s.tube_left[k] = cfg.torpedo_reload_s
                    events.append({"type": "torpedo_launch", "agent": a, "id": tp.id,
                                   "tube": k, "x": round(tx, 2), "y": round(ty, 2),
                                   "heading": round(tp.heading, 4)})
            if s.submarine:
                self._step_dive(a, s, fire == 1, s.range_level == RANGE_LEVELS - 1, dt, events)
                if s.emp_left > 0 and s.range_level == RANGE_LEVELS - 2:
                    self._launch_emp(a, s, events)
            if s.air_wing or s.aew:   # carrier: the "missile" input is the air order
                self._carrier_order(s, fire_msl, s.range_level)
                fire_msl = 0
            if s.asw:          # 反潜: the "missile" input drives the ASW kit
                self._step_asw(a, s, fire_msl, dt, events)
            if s.alert_t > 0.0:
                s.alert_t = max(0.0, s.alert_t - dt)
            # VLS: one salvo per launch, only at an enemy in sight (lock)
            if s.point_defense and not s.has_vls:
                left = s.intercept_left - dt
                s.intercept_left = left if left > 1e-6 else 0.0
            if s.v2_head:      # 狗子号 v2: 6 = big pair, 7 = smoke, 1-5 medium
                self._step_v2_head(a, s, fire_msl, dt, events, emp=emp)
                if fire_msl >= 6:
                    fire_msl = 0
            if emp:
                fire_msl = 0                 # EMP: no missile launches
                s.salvo_left = 0
            if s.auto_asw:
                self._step_auto_asw(a, s, dt, events, emp=emp)
            if s.has_vls:
                left = s.vls_left - dt
                s.vls_left = left if left > 1e-6 else 0.0
                left = s.intercept_left - dt
                s.intercept_left = left if left > 1e-6 else 0.0
                # wpd: under water (steady) or while surfacing a submarine may
                # launch, but only small salvos from a limited stock; fully
                # surfaced unlocks the full salvo sizes
                rising = s.submarine and not s.submerged and s.dive_dir == -1
                uw = (rising or (s.submerged and s.dive_t <= 0.0)) and s.uw_left > 0
                up = s.surfaced_steady
                if (fire_msl >= 1 and s.vls_left <= 0.0 and s.salvo_left == 0
                        and (up or uw)):
                    tgt = self.missile_target(a)   # 1v1: the lock target, if not
                                                   # inside the missile minimum range
                    if tgt is not None:     # start a rippled salvo of the chosen size
                        n_salvo = int(cfg.salvo_options[min(fire_msl, len(cfg.salvo_options)) - 1])
                        if not up:                     # under water: small, limited
                            n_salvo = min(n_salvo, cfg.sub_uw_salvo, s.uw_left)
                        s.salvo_left = max(1, min(n_salvo, s.vls_cells))
                        s.salvo_n = s.salvo_left
                        s.salvo_t = 0.0
                        s.salvo_target = tgt
                        s.vls_left = s.vls_per_missile * s.salvo_left
                if s.salvo_left > 0:
                    s.salvo_t -= dt
                    tgt = s.salvo_target
                    if tgt not in self.ships or self.ships[tgt].dead \
                            or not self._lockable(a, tgt) or self._too_close(a, tgt) \
                            or not (up or uw):
                        s.salvo_left = 0             # target gone / lock lost / too close
                                                     # / diving or surfacing / no
                                                     # submerged launches left
                    elif s.salvo_t <= 1e-9:
                        if s.salvo_n > 1 and cfg.salvo_retarget:   # multi-target salvo
                            nt, saturated = self.missile_retarget(a)
                            if saturated:      # every target covered: stop, refund cells
                                s.vls_left = max(0.0, s.vls_left
                                                 - s.vls_per_missile * s.salvo_left)
                                s.salvo_left = 0
                                continue
                            if nt is not None:
                                tgt = s.salvo_target = nt
                        ts = self.ships[tgt]
                        n = max(1, s.salvo_n)
                        j = n - s.salvo_left
                        off = 0.0 if n == 1 else cfg.salvo_spread * (j / (n - 1) - 0.5) * 2
                        self._missile_id += 1
                        m = Missile(self._missile_id, a, "missile", s.x, s.y,
                                    math.atan2(ts.y - s.y, ts.x - s.x) + off,
                                    cfg.missile_speed, cfg.missile_turn_rate,
                                    cfg.missile_max_flight, target=tgt,
                                    damage=s.missile_damage)
                        self.missiles.append(m)
                        events.append({"type": "missile_launch", "agent": a, "id": m.id,
                                       "target": tgt, "x": round(s.x, 2), "y": round(s.y, 2),
                                       "heading": round(m.heading, 4),
                                       **({"uw": True} if not up else {})})
                        if not up:
                            s.uw_left -= 1
                        s.salvo_left -= 1
                        s.salvo_t = cfg.salvo_ripple
        self._step_smokes(dt)
        self._step_ciws(dt, events, dealt, taken, newly_dead)
        if self.planes or any(s.air_wing or s.aew or s.helo for s in self.ships.values()):
            self._step_air(dt, events, dealt, taken, newly_dead)
        self._step_charges(dt, events, dealt, taken, newly_dead)
        self._step_shells(dt, events, dealt, taken, newly_dead)
        self._step_anti_torpedo(dt, events)
        self._step_torpedoes(dt, events, dealt, taken, newly_dead)
        self._step_missiles(dt, events, dealt, taken, newly_dead)
        self._step_fires(dt, events, dealt, taken, newly_dead)
        self._step_parts(dt, events, dealt, taken, newly_dead)
        self._step_boarding(dt, events, newly_dead)
        self._step_repairs(dt, events)
        self._step_heal(dt)
        self._step_ships(dt)
        self._tick_n += 1                     # ships moved: drop cached lookups
        self.t += dt
        self.event_log.extend(events)
        return {"events": events, "damage_dealt": dealt,
                "damage_taken": taken, "newly_dead": newly_dead}

    # ------------------------------------------------------------------
    # aircraft carrier: orders, scripted planes, anti-air
    # ------------------------------------------------------------------
    AIR_HOLD, AIR_STRIKE, AIR_RECALL, AIR_STRIKE_AIM = 0, 1, 2, 3
    AIR_LOADOUTS = {4: "antiship", 5: "asw", 6: "fighter"}

    STRIKE2_LEVELS = {1: "torpedo", 2: "attack"}

    def _carrier_order(self, s: "Ship", cmd: int, level: int = 0) -> None:
        """The carrier's "missile" input: 0 hold (no new launches; planes in
        the air finish their sortie), 1 strike (launch at the automatic
        target), 2 recall (every strike plane turns home), 3 strike at the
        enemy nearest the turret bearing (target choice), 4..6 select the
        loadout of later launches (4 anti-ship, 5 anti-sub, 6 fighter),
        7 = hold."""
        if cmd in self.AIR_LOADOUTS:
            s.air_loadout = self.AIR_LOADOUTS[cmd]
            if cmd == 4 and s.strike2:   # refit2: range level 1 / 2 = torpedo / attack
                s.air_loadout = self.STRIKE2_LEVELS.get(level, "antiship")
        elif cmd in (0, 1, 2, 3):
            s.air_cmd = cmd
        else:
            s.air_cmd = 0

    def strike_radius(self, lo: str = "antiship") -> float:
        """How far from its carrier a target may be for a strike plane to
        reach release range and still fly home on one tank (``lo``: the
        loadout; torpedo bombers / attack planes carry drop tanks but must
        close to 300 px / overfly the target)."""
        cfg = self.cfg
        turn = math.pi * cfg.plane_speed / max(cfg.plane_turn_rate, 1e-6)   # the 180 deg turn
        rng, stand = cfg.plane_range, cfg.plane_standoff
        if lo == "torpedo":
            rng, stand = cfg.plane_torp_range, cfg.plane_torp_drop
        elif lo == "attack":
            rng, stand = cfg.plane_attack_range, 0.0
        return (rng - cfg.plane_bingo_pad - turn) / 2.0 + stand - 30.0

    def air_target(self, a: str, aim: bool = False, lo: str = "antiship",
                   origin: Optional[Tuple[float, float]] = None) -> Optional[str]:
        """Strike target for carrier ``a``: a live surface enemy it sees,
        within strike radius. ``aim``: the one nearest the turret bearing;
        else the nearest whose HP is not yet covered by the missiles already
        on their way (planes with missiles + missiles in flight, x 0.3 for
        what gets through), falling back to the nearest.

        缉私 mode (``smuggle_zone`` set): attack planes go for skiffs first
        (30 mm vs small boats), the nearest to ``origin`` (the plane when it
        re-picks, else the carrier); anti-ship / torpedo planes go for the
        motherships first, the one closest to the zone (most urgent); the
        other kind only when none of the preferred is in reach."""
        s = self.ships[a]
        cfg = self.cfg
        reach = self.strike_radius(lo)
        cands = []
        for t, ts in self.ships.items():
            if ts.dead or ts.team == s.team or ts.submerged or not self.can_see(a, t):
                continue
            d = math.hypot(ts.x - s.x, ts.y - s.y)
            if d <= reach:
                cands.append((d, t, ts))
        if not cands:
            return None
        zone = self.smuggle_zone
        if zone is not None and not aim:
            small = lo == "attack"
            pref = [c for c in cands if (c[2].ship_class == "skiff") == small]
            cands = pref or cands
            if small and origin is not None:
                cands = [(math.hypot(c[2].x - origin[0], c[2].y - origin[1]), c[1], c[2])
                         for c in cands]
            elif not small:
                cands = [(math.hypot(c[2].x - zone[0], c[2].y - zone[1]), c[1], c[2])
                         for c in cands]
        if aim:
            return min(cands, key=lambda c: (abs(_wrap(math.atan2(c[2].y - s.y, c[2].x - s.x)
                                                       - s.turret)), c[0], c[1]))[1]
        if len(cands) == 1:
            return cands[0][1]
        inbound: Dict[str, float] = {}
        unit = cfg.plane_missile_damage * 0.3
        for p in self.planes:
            if p.owner == a and p.kind == "strike" and p.missiles > 0:
                if p.loadout == "torpedo":       # (refit2) in anti-ship-missile units
                    w_ = cfg.plane_torp_damage * 0.5 / unit
                elif p.loadout == "attack":
                    w_ = cfg.plane_bomb_damage * 0.5 / unit
                else:
                    w_ = 1.0
                inbound[p.target] = inbound.get(p.target, 0.0) + p.missiles * w_
        for m in self.missiles:
            if m.kind == "missile" and m.owner == a:
                inbound[m.target] = inbound.get(m.target, 0.0) + 1.0
        dmg = cfg.plane_missile_damage * 0.3
        return min(cands, key=lambda c: (c[2].hp - inbound.get(c[1], 0.0) * dmg <= 0.0,
                                         c[0], c[1]))[1]

    def _step_air(self, dt: float, events: List[dict], dealt=None, taken=None,
                  newly_dead=None) -> None:
        """Carriers rearm / launch (loadout: anti-ship, anti-sub, fighter),
        the AEW orbits, every plane flies its sortie (out -> attack / patrol
        -> home -> land, bingo fuel always respected), then enemy Phalanx /
        Gatlings / secondaries engage aircraft in range."""
        cfg = self.cfg
        self._hit_books = (dealt, taken, newly_dead)
        for a, s in self.ships.items():      # refit2: 柯基号's ASW helicopter
            if not s.helo or s.dead or s.helo_lost or s.helo_up:
                continue
            s.helo_t = max(0.0, s.helo_t - dt)
            if s.helo_t <= 0.0 and not s.emp:
                self._plane_id += 1
                p = Plane(self._plane_id, a, "helo", s.x, s.y, s.heading, cfg.helo_speed,
                          state="out", missiles=int(cfg.helo_torps), fuel=math.inf)
                self.planes.append(p)
                s.helo_up = True
                events.append({"type": "helo_launch", "agent": a, "plane": p.id,
                               "x": round(s.x, 1), "y": round(s.y, 1)})
        for a, s in self.ships.items():
            if not (s.air_wing or s.aew) or s.dead:
                continue
            if s.rearm:
                left = [t - dt for t in s.rearm]
                s.rearm = [t for t in left if t > 1e-6]
                s.deck_ready += len(left) - len(s.rearm)
            s.launch_t = max(0.0, s.launch_t - dt)
            if s.aew and not s.aew_up:
                s.aew_t = max(0.0, s.aew_t - dt)
                if s.aew_t <= 0.0 and not s.emp:
                    self._plane_id += 1
                    p = Plane(self._plane_id, a, "aew", s.x, s.y, s.heading, cfg.aew_speed,
                              state="orbit", phase=s.heading)
                    self.planes.append(p)
                    s.aew_up = True
                    events.append({"type": "aew_launch", "agent": a, "plane": p.id,
                                   "x": round(s.x, 1), "y": round(s.y, 1)})
            if (s.air_cmd in (self.AIR_STRIKE, self.AIR_STRIKE_AIM) and s.deck_ready > 0
                    and s.launch_t <= 0.0 and not s.emp):
                lo = s.air_loadout
                tgt = None
                if lo in ("antiship", "torpedo", "attack"):
                    tgt = self.air_target(a, aim=s.air_cmd == self.AIR_STRIKE_AIM, lo=lo)
                    if tgt is None:
                        continue
                    gx, gy = self.ships[tgt].x, self.ships[tgt].y
                    ammo = int(cfg.plane_missiles if lo == "antiship" else
                               1 if lo == "torpedo" else cfg.plane_bombs)
                elif lo == "asw":
                    gx, gy = self._asw_station(a, s)
                    ammo = int(cfg.plane_asw_charges)
                else:
                    gx, gy = self._cap_station(a, s, 0.0)
                    ammo = int(cfg.plane_aams)
                n = min(s.catapults, s.deck_ready)
                ch, sh = math.cos(s.heading), math.sin(s.heading)
                ids = []
                for k in range(n):
                    # catapults: two at the bow, two on the angled deck
                    along = s.hull_half_len * (0.8 if k % 2 == 0 else 0.2)
                    across = s.hull_beam * (0.35 if k < 2 else -0.35) * (1 if k % 2 else -1)
                    x = s.x + ch * along - sh * across
                    y = s.y + sh * along + ch * across
                    self._plane_id += 1
                    p = Plane(self._plane_id, a, "strike", x, y,
                              s.heading + (0.25 if k >= 2 else 0.0), cfg.plane_speed,
                              state="out", loadout=lo, target=tgt or "",
                              tx=gx, ty=gy, missiles=ammo,
                              phase=(k - (n - 1) / 2.0) * 0.6,   # CAP: fan out
                              fuel=(cfg.plane_asw_range if lo == "asw" else
                                    cfg.plane_torp_range if lo == "torpedo" else
                                    cfg.plane_attack_range if lo == "attack" else cfg.plane_range),
                              gun=int(cfg.plane_gun_bursts) if lo == "attack" else 0)
                    self.planes.append(p)
                    ids.append(p.id)
                s.deck_ready -= n
                s.air_launched[lo] = s.air_launched.get(lo, 0) + n
                s.launch_t = cfg.plane_launch_s
                s.air_target = tgt or ""
                events.append({"type": "plane_launch", "agent": a, "planes": ids,
                               "loadout": lo, "target": tgt,
                               "x": round(s.x, 1), "y": round(s.y, 1)})
        if self.torpedoes:             # torpedo datum for the anti-sub planes
            for s in self.ships.values():
                if not s.air_wing or s.dead:
                    continue
                for tp in self.torpedoes:
                    if self.ships[tp.owner].team == s.team or tp.src:
                        continue                 # (air-dropped: no sub behind it)
                    if any(o.team == s.team and not o.dead
                           and math.hypot(tp.x - o.x, tp.y - o.y) <= o.torpedo_detect(cfg)
                           for o in self.ships.values()):
                        self.sub_datum[s.team] = (tp.x - tp.run * math.cos(tp.heading),
                                                  tp.y - tp.run * math.sin(tp.heading), self.t)
        if self.air_spot:              # anti-sub contacts age out
            for team in list(self.air_spot):
                self.air_spot[team] = {k: v for k, v in self.air_spot[team].items()
                                       if v >= self.t}
        if not self.planes:
            return
        gone: Dict[int, str] = {}
        shot: Dict[int, Tuple[str, str]] = {}
        for p in self.planes:
            if p.id in shot:
                continue
            c = self.ships.get(p.owner)
            if c is None or c.dead:
                gone[p.id] = "carrier_sunk"
                continue
            if p.kind == "aew":
                # orbit the carrier: chase a point running round it
                p.phase += p.speed / max(cfg.aew_orbit_r, 1.0) * dt
                gx = c.x + cfg.aew_orbit_r * math.cos(p.phase)
                gy = c.y + cfg.aew_orbit_r * math.sin(p.phase)
                self._fly(p, gx, gy, dt)
                continue
            if p.kind == "helo":
                self._helo_step(p, c, events, dt, gone)
                continue
            p.cd = max(0.0, p.cd - dt)
            goal = None
            if p.state == "out":
                if c.air_cmd == self.AIR_RECALL:
                    p.state = "home"
                elif p.loadout == "asw":
                    goal = self._asw_sortie(p, c, events)
                elif p.loadout == "fighter":
                    goal = self._fighter_sortie(p, c, events, shot)
                else:
                    t = self.ships.get(p.target)
                    if t is None or t.dead or t.submerged:
                        nt = self.air_target(p.owner, lo=p.loadout,
                                             origin=(p.x, p.y) if self.smuggle_zone else None)
                        if nt is None:
                            p.state = "home"
                        else:
                            p.target, t = nt, self.ships[nt]
                    if p.state == "out":
                        d = math.hypot(t.x - p.x, t.y - p.y)
                        tracked = d <= cfg.plane_sight or self.can_see(p.owner, p.target)
                        if tracked:
                            p.tx, p.ty = t.x, t.y
                            if p.loadout == "torpedo":
                                goal = self._torp_run(p, t, d, events)
                            elif p.loadout == "attack":
                                goal = self._attack_run(p, t, d, events)
                            elif d <= cfg.plane_standoff:
                                self._release(p, t, events)
                                p.state = "home"
                        elif math.hypot(p.tx - p.x, p.ty - p.y) < 30.0:
                            p.state = "home"          # nothing where it was told to go
                if p.state == "out" and (p.flown + self._fuel_home(p, c)
                                         + cfg.plane_bingo_pad >= p.fuel):
                    p.state = "home"                  # bingo fuel
                    events.append({"type": "plane_bingo", "agent": p.owner, "plane": p.id})
            if p.state == "out":
                gx, gy = goal if goal is not None else (p.tx, p.ty)
                self._fly(p, gx, gy, dt)
            else:
                self._fly(p, c.x, c.y, dt)
                if math.hypot(c.x - p.x, c.y - p.y) <= cfg.plane_land_r:
                    gone[p.id] = "landed"
                    c.rearm.append(cfg.plane_rearm_s)
                    events.append({"type": "plane_land", "agent": p.owner, "plane": p.id,
                                   "x": round(p.x, 1), "y": round(p.y, 1)})
                    continue
            if p.flown >= p.fuel:
                gone[p.id] = "fuel"
        for p in self.planes:
            r = gone.get(p.id)
            if p.id in shot:
                by, wpn = shot[p.id]
                self._plane_lost(p, "shot", by, wpn, events)
            elif r in ("carrier_sunk", "fuel"):
                self._plane_lost(p, r, "", "", events)
        if gone or shot:
            self.planes = [p for p in self.planes if p.id not in gone and p.id not in shot]
        self._step_aa(dt, events)

    # ---- phase 2 loadouts ----------------------------------------------
    def _patrol(self, p: "Plane", cx: float, cy: float, dt: float,
                r: float = 120.0) -> Tuple[float, float]:
        """A point to chase that circles (cx, cy) once the plane is near it."""
        if math.hypot(cx - p.x, cy - p.y) > r + 80.0:
            return cx, cy
        p.orbit += p.speed / r * dt
        return cx + r * math.cos(p.orbit), cy + r * math.sin(p.orbit)

    def _known_threat(self, a: str, s: "Ship") -> Optional["Ship"]:
        best, bd = None, math.inf
        for t, ts in self.ships.items():
            if ts.dead or ts.team == s.team or not self.can_see(a, t):
                continue
            d = math.hypot(ts.x - s.x, ts.y - s.y)
            if d < bd:
                best, bd = ts, d
        return best

    def _asw_station(self, a: str, s: "Ship") -> Tuple[float, float]:
        """Anti-sub sortie goal: the team's freshest sub contact, else the
        torpedo datum (an enemy torpedo's launch point, backtracked along its
        track; fresh for 120 s), else a screen station plane_asw_screen px
        out, round the carrier by launch."""
        spot = self.air_spot.get(s.team) or {}
        live = [self.ships[k] for k in spot if not self.ships[k].dead]
        if live:
            t = min(live, key=lambda o: math.hypot(o.x - s.x, o.y - s.y))
            return t.x, t.y
        dat = self.sub_datum.get(s.team)
        if dat is not None and self.t - dat[2] <= 120.0:     # where a torpedo came from
            k = self._plane_id // 4 % 4
            return (dat[0] + 150.0 * math.cos(k * math.pi / 2.0),
                    dat[1] + 150.0 * math.sin(k * math.pi / 2.0))
        th = self._known_threat(a, s)
        base = (math.atan2(th.y - s.y, th.x - s.x) if th is not None else s.heading)
        ang = base + (self._plane_id // 4 % 4) * (math.pi / 2.0)
        r = self.cfg.plane_asw_screen
        return s.x + r * math.cos(ang), s.y + r * math.sin(ang)

    def _cap_station(self, a: str, s: "Ship", spread: float) -> Tuple[float, float]:
        """Fighter CAP station: plane_cap_r px from the carrier towards the
        nearest known enemy ship (else ahead), fanned by ``spread`` rad."""
        th = self._known_threat(a, s)
        base = (math.atan2(th.y - s.y, th.x - s.x) if th is not None else s.heading)
        r = self.cfg.plane_cap_r
        return s.x + r * math.cos(base + spread), s.y + r * math.sin(base + spread)

    def _asw_sortie(self, p: "Plane", c: "Ship", events: List[dict]):
        """反潜 小鹈鹕: search for enemy subs (sonobuoys / MAD), share the
        contact, drop depth bombs on a submerged one; returns the point to fly to."""
        cfg = self.cfg
        prey, pd = None, math.inf
        for k, o in self.ships.items():
            if o.dead or not o.submarine or o.team == c.team:
                continue
            d = math.hypot(o.x - p.x, o.y - p.y)
            if d <= (cfg.plane_asw_detect if o.submerged else cfg.plane_sight) and d < pd:
                prey, pd = k, d
        if prey is None:
            spot = self.air_spot.get(c.team) or {}
            live = [k for k in spot if not self.ships[k].dead]
            if live:                      # another plane / ship holds the contact
                o = self.ships[min(live, key=lambda k: math.hypot(self.ships[k].x - p.x,
                                                                   self.ships[k].y - p.y))]
                return o.x, o.y
            return self._patrol(p, p.tx, p.ty, cfg.dt)
        o = self.ships[prey]
        team = self.air_spot.setdefault(c.team, {})
        if prey not in team:
            events.append({"type": "asw_contact", "agent": p.owner, "plane": p.id,
                           "on": prey, "x": round(o.x, 1), "y": round(o.y, 1)})
        team[prey] = self.t + cfg.plane_asw_spot_s
        p.target = prey
        lead = cfg.plane_asw_fuse
        ax, ay = o.x + o.vx * lead, o.y + o.vy * lead
        if (o.submerged and p.missiles > 0 and p.cd <= 0.0
                and math.hypot(ax - p.x, ay - p.y) <= cfg.plane_asw_drop_r):
            self._charge_id += 1
            self.charges.append(Charge(self._charge_id, p.owner, "air_dc", ax, ay,
                                       cfg.plane_asw_fuse, cfg.plane_asw_radius,
                                       cfg.plane_asw_damage, sx=p.x, sy=p.y))
            events.append({"type": "air_dc", "agent": p.owner, "plane": p.id, "on": prey,
                           "x": round(ax, 1), "y": round(ay, 1)})
            p.missiles -= 1
            p.cd = cfg.plane_asw_cooldown
            if p.missiles <= 0:
                p.state = "home"
        return ax, ay

    def _fighter_sortie(self, p: "Plane", c: "Ship", events: List[dict], shot):
        """制空 小鹈鹕: hold a CAP station off the carrier, chase enemy aircraft
        near it or the carrier (armed strike planes first, then an AEW; never
        beyond plane_fighter_leash from its carrier) and shoot them down with
        air-to-air missiles."""
        cfg = self.cfg
        prey, pd, key = None, math.inf, None
        for q in self.planes:
            if q.id in shot or self.ships[q.owner].team == c.team:
                continue
            d = math.hypot(q.x - p.x, q.y - p.y)
            dc = math.hypot(q.x - c.x, q.y - c.y)
            if dc > cfg.plane_fighter_leash or not (d <= cfg.plane_fighter_detect
                                                    or dc <= cfg.plane_fighter_detect):
                continue
            # armed strike planes first, then the AEW, then everything else
            k = (0 if (q.kind == "strike" and q.loadout != "fighter" and q.missiles > 0)
                 else 1 if q.kind == "aew" else 2, d)
            if key is None or k < key:
                prey, pd, key = q, d, k
        if prey is None:
            sx, sy = self._cap_station(p.owner, c, p.phase)
            return self._patrol(p, sx, sy, cfg.dt, r=100.0)
        if pd <= cfg.plane_aam_range and p.cd <= 0.0 and p.missiles > 0:
            kill = self.rng.random() < cfg.plane_aam_p
            events.append({"type": "aa_fire", "agent": p.owner, "weapon": "aam",
                           "plane": prey.id, "x": round(p.x, 1), "y": round(p.y, 1),
                           "sx": round(prey.x, 1), "sy": round(prey.y, 1), "kill": kill,
                           "by_plane": p.id})
            if kill:
                shot[prey.id] = (p.owner, "aam")
            p.missiles -= 1
            p.cd = cfg.plane_aam_cooldown
            if p.missiles <= 0:
                p.state = "home"
        return prey.x, prey.y

    # ---- refit2: torpedo bomber, attack plane, ASW helicopter ----------
    def _torp_run(self, p: "Plane", t: "Ship", d: float, events: List[dict]):
        """鱼雷机: run in low at the target's predicted position and drop the
        torpedo within plane_torp_drop px when pointed at it; then home."""
        cfg = self.cfg
        lead = min(d / max(cfg.plane_torp_speed, 1e-6), 20.0)
        ax, ay = t.x + t.vx * lead, t.y + t.vy * lead
        brg = math.atan2(ay - p.y, ax - p.x)
        if (p.missiles > 0 and d <= cfg.plane_torp_drop
                and abs(_wrap(brg - p.heading)) <= 0.35):
            self._torp_id += 1
            tp = Torpedo(self._torp_id, p.owner, p.x, p.y, brg, cfg.plane_torp_speed,
                         homing=True, damage=cfg.plane_torp_damage,
                         max_run=cfg.plane_torp_run, flood=cfg.plane_torp_flood_s, src="plane")
            self.torpedoes.append(tp)
            events.append({"type": "torpedo_launch", "agent": p.owner, "id": tp.id,
                           "plane": p.id, "air": True, "target": t.agent,
                           "x": round(p.x, 2), "y": round(p.y, 2),
                           "heading": round(brg, 4)})
            p.missiles = 0
            p.state = "home"
            return None
        return ax, ay

    def _attack_run(self, p: "Plane", t: "Ship", d: float, events: List[dict]):
        """攻击机: strafe with the 30 mm on the way in, drop both bombs from
        overhead, run out plane_extend px, come back for a second strafing
        pass, then home."""
        cfg = self.cfg
        if p.leg == "extend":
            if math.hypot(p.lx - p.x, p.ly - p.y) > 40.0:
                return p.lx, p.ly
            p.leg = ""
        if self._attack_done(p):
            p.state = "home"
            return None
        lead = cfg.plane_bomb_fuse
        ax, ay = t.x + t.vx * lead, t.y + t.vy * lead
        off = abs(_wrap(math.atan2(t.y - p.y, t.x - p.x) - p.heading))
        if p.gun > 0 and p.cd <= 0.0:
            ts = t if (d <= cfg.plane_gun_range and off <= cfg.plane_gun_arc) else None
            if ts is None and self.smuggle_zone is not None:
                ts = self._strafe_alt(p)     # swarm: any skiff in the gun's cone
            if ts is not None:
                self._strafe(p, ts, events)
                p.gun -= 1
                p.cd = cfg.plane_gun_burst
        if (p.missiles > 0 and math.hypot(ax - p.x, ay - p.y) <= cfg.plane_bomb_drop_r
                and not self._bomb_iff_hold(p, ax, ay, events)):
            for _ in range(p.missiles):
                self._charge_id += 1
                bx = ax + self.rng.normal() * cfg.plane_bomb_spread
                by = ay + self.rng.normal() * cfg.plane_bomb_spread
                self.charges.append(Charge(self._charge_id, p.owner, "bomb", bx, by,
                                           cfg.plane_bomb_fuse, cfg.plane_bomb_radius,
                                           cfg.plane_bomb_damage, sx=p.x, sy=p.y))
                events.append({"type": "bomb_drop", "agent": p.owner, "plane": p.id,
                               "on": t.agent, "x": round(bx, 1), "y": round(by, 1)})
            p.missiles = 0
        if d < 200.0 and off > math.pi / 2.0:                  # overflown: pass done
            p.passes += 1
            p.leg = "extend"
            m = cfg.map_size
            p.lx = min(max(p.x + math.cos(p.heading) * cfg.plane_extend, 0.0), m)
            p.ly = min(max(p.y + math.sin(p.heading) * cfg.plane_extend, 0.0), m)
            if self._attack_done(p):
                p.state = "home"
                return None
            if self.smuggle_zone is not None:   # swarm: next pass on the nearest skiff
                nt = self.air_target(p.owner, lo="attack", origin=(p.x, p.y))
                if nt is not None:
                    p.target = nt
            return p.lx, p.ly
        return ax, ay

    SMUGGLE_MAX_PASSES = 6

    def _attack_done(self, p: "Plane") -> bool:
        """Attack plane out of things to do: guns and bombs spent, or two
        passes flown (缉私 mode: while 30 mm is left, up to
        SMUGGLE_MAX_PASSES passes over the swarm; fuel / bingo still rule)."""
        if p.gun <= 0 and p.missiles <= 0:
            return True
        if self.smuggle_zone is not None and p.gun > 0:
            return p.passes >= self.SMUGGLE_MAX_PASSES
        return p.passes >= 2

    def _strafe_alt(self, p: "Plane") -> Optional["Ship"]:
        """缉私 mode: the nearest enemy skiff inside the 30 mm cone (range +
        arc) -- enemies only (IFF), never a friendly hull."""
        cfg = self.cfg
        team = self.ships[p.owner].team
        best, bd = None, math.inf
        for o in self.ships.values():
            if o.dead or o.team == team or o.submerged or o.ship_class != "skiff":
                continue
            d = math.hypot(o.x - p.x, o.y - p.y)
            if d > cfg.plane_gun_range or d >= bd:
                continue
            if abs(_wrap(math.atan2(o.y - p.y, o.x - p.x) - p.heading)) <= cfg.plane_gun_arc:
                best, bd = o, d
        return best

    def _bomb_iff_hold(self, p: "Plane", ax: float, ay: float, events: List[dict]) -> bool:
        """缉私 mode only (``smuggle_zone``): an attack plane keeps its bombs
        while a friendly hull lies within reach of the bomb pattern (beam +
        burst radius + 3 sigma of the spread) around the aim point -- the
        skiffs swarm our ships, the 30 mm (hit-scan on the target) still
        fires."""
        if self.smuggle_zone is None:
            return False
        cfg = self.cfg
        team = self.ships[p.owner].team
        pad = cfg.plane_bomb_radius + 3.0 * cfg.plane_bomb_spread
        for o in self.ships.values():
            if o.dead or o.team != team or o.submerged:
                continue
            if _hull_dist(o, ax, ay, cfg) <= o.hull_beam + pad:
                if not p.iff_held:
                    events.append({"type": "bomb_iff_hold", "agent": p.owner,
                                   "plane": p.id, "near": o.agent})
                    p.iff_held = True
                return True
        return False

    def _strafe(self, p: "Plane", ts: "Ship", events: List[dict]) -> None:
        """One 30 mm burst (hit-scan): hull damage (the belt halves it) and a
        chance to shoot up an exposed Gatling / Phalanx mount or the radar."""
        cfg = self.cfg
        dmg = cfg.plane_gun_damage
        if ts.armor and 30.0 < cfg.armor_min_mm:
            dmg *= cfg.armor_factor
        dmg *= ts.shell_armor
        events.append({"type": "strafe", "agent": p.owner, "plane": p.id, "on": ts.agent,
                       "x": round(p.x, 1), "y": round(p.y, 1),
                       "sx": round(ts.x, 1), "sy": round(ts.y, 1)})
        dealt, taken, newly_dead = self._hit_books
        if dealt is None:
            dealt, taken, newly_dead = {k: 0.0 for k in self.ships}, {k: 0.0 for k in self.ships}, set()
        self._apply_hit(ts.agent, p.owner, dmg, 0.05, ts.x, ts.y, events, dealt, taken,
                        newly_dead, extra={"weapon": "cannon"})
        if ts.dead:
            return
        r = self.rng.random
        live = [k for k, t_ in enumerate(ts.mg_down) if t_ <= 0.0]
        if live and r() < cfg.plane_part_mg_p:
            k = live[int(r() * len(live)) % len(live)]
            ts.mg_down[k] = cfg.aa_part_down_s
            events.append({"type": "part_damage", "agent": ts.agent, "part": "gatling",
                           "by": p.owner, "x": ts.x, "y": ts.y})
        ok = [k for k, t_ in enumerate(ts.ciws_left) if t_ < cfg.aa_part_down_s * 0.5]
        if ok and r() < cfg.plane_part_ciws_p:
            k = ok[int(r() * len(ok)) % len(ok)]
            ts.ciws_left[k] = cfg.aa_part_down_s
            events.append({"type": "part_damage", "agent": ts.agent, "part": "phalanx",
                           "by": p.owner, "x": ts.x, "y": ts.y})
        if (ts.radar_range > 0.0 and not ts.satellite and ts.parts["radar"] <= 0.0
                and r() < cfg.plane_part_radar_p):
            ts.parts["radar"] = PART_DURATION["radar"] * (cfg.dc_fire_factor
                                                           if ts.damage_control else 1.0)
            events.append({"type": "part_damage", "agent": ts.agent, "part": "radar",
                           "by": p.owner, "x": ts.x, "y": ts.y})

    def _helo_step(self, p: "Plane", c: "Ship", events: List[dict], dt: float,
                   gone: Dict[int, str]) -> None:
        """柯基号's ASW helicopter: search / attack (``_helo_sortie``), then
        fly home, land and rearm (helo_rearm_s)."""
        cfg = self.cfg
        p.cd = max(0.0, p.cd - dt)
        if p.state == "out":
            goal = self._helo_sortie(p, c, events)
            if p.state == "out":
                gx, gy = goal
                dd = math.hypot(gx - c.x, gy - c.y)
                if dd > cfg.helo_leash:                 # stay near the destroyer
                    gx = c.x + (gx - c.x) * cfg.helo_leash / dd
                    gy = c.y + (gy - c.y) * cfg.helo_leash / dd
                self._fly(p, gx, gy, dt)
                return
        self._fly(p, c.x, c.y, dt)
        if math.hypot(c.x - p.x, c.y - p.y) <= cfg.helo_land_r:
            gone[p.id] = "landed"
            c.helo_up = False
            c.helo_t = cfg.helo_rearm_s
            events.append({"type": "helo_land", "agent": p.owner, "plane": p.id,
                           "x": round(p.x, 1), "y": round(p.y, 1)})

    def _helo_sortie(self, p: "Plane", c: "Ship", events: List[dict]):
        cfg = self.cfg
        prey, pd = None, math.inf
        for k, o in self.ships.items():
            if o.dead or not o.submarine or o.team == c.team:
                continue
            d = math.hypot(o.x - p.x, o.y - p.y)
            if d <= (cfg.helo_detect if o.submerged else cfg.plane_sight) and d < pd:
                prey, pd = k, d
        if prey is not None:
            o = self.ships[prey]
            team = self.air_spot.setdefault(c.team, {})
            if prey not in team:
                events.append({"type": "asw_contact", "agent": p.owner, "plane": p.id,
                               "on": prey, "x": round(o.x, 1), "y": round(o.y, 1),
                               "helo": True})
            team[prey] = self.t + cfg.plane_asw_spot_s
            p.target = prey
            lead = pd / max(cfg.helo_torp_speed, 1e-6)
            ax, ay = o.x + o.vx * lead, o.y + o.vy * lead
            if p.missiles > 0 and p.cd <= 0.0 and pd <= cfg.helo_drop_r:
                brg = math.atan2(ay - p.y, ax - p.x)
                self._torp_id += 1
                tp = Torpedo(self._torp_id, p.owner, p.x, p.y, brg, cfg.helo_torp_speed,
                             homing=True, damage=cfg.helo_torp_damage,
                             max_run=cfg.helo_torp_run, src="helo")
                self.torpedoes.append(tp)
                events.append({"type": "torpedo_launch", "agent": p.owner, "id": tp.id,
                               "plane": p.id, "air": True, "helo": True, "target": prey,
                               "x": round(p.x, 2), "y": round(p.y, 2),
                               "heading": round(brg, 4)})
                p.missiles -= 1
                p.cd = cfg.helo_drop_cooldown
                if p.missiles <= 0:
                    p.state = "home"
            return ax, ay
        spot = self.air_spot.get(c.team) or {}
        live = [k for k in spot if not self.ships[k].dead]
        if live:                      # a team contact: go and dip there
            o = self.ships[min(live, key=lambda k: math.hypot(self.ships[k].x - p.x,
                                                               self.ships[k].y - p.y))]
            return o.x, o.y
        dat = self.sub_datum.get(c.team)
        if dat is not None and self.t - dat[2] <= 120.0:
            return self._patrol(p, dat[0], dat[1], cfg.dt, r=100.0)
        th = self._known_threat(c.agent, c)
        base = math.atan2(th.y - c.y, th.x - c.x) if th is not None else c.heading
        sx = c.x + cfg.helo_station * math.cos(base)
        sy = c.y + cfg.helo_station * math.sin(base)
        return self._patrol(p, sx, sy, cfg.dt, r=100.0)

    def _fuel_home(self, p: "Plane", c: "Ship") -> float:
        """px still to fly to land on carrier ``c``: the turn towards it (at
        the plane's turn radius) plus the straight leg."""
        off = abs(_wrap(math.atan2(c.y - p.y, c.x - p.x) - p.heading))
        return math.hypot(c.x - p.x, c.y - p.y) + off * p.speed / max(self.cfg.plane_turn_rate,
                                                                       1e-6)

    def _fly(self, p: "Plane", tx: float, ty: float, dt: float) -> None:
        want = math.atan2(ty - p.y, tx - p.x)
        d = _wrap(want - p.heading)
        lim = (self.cfg.helo_turn_rate if p.kind == "helo" else self.cfg.plane_turn_rate) * dt
        p.heading = _wrap(p.heading + max(-lim, min(lim, d)))
        p.x += p.speed * math.cos(p.heading) * dt
        p.y += p.speed * math.sin(p.heading) * dt
        p.flown += p.speed * dt

    def _release(self, p: "Plane", t: "Ship", events: List[dict]) -> None:
        """A strike plane fires its anti-ship missiles at ``t`` (ordinary
        missiles: interceptors and Phalanx can stop them)."""
        cfg = self.cfg
        n = p.missiles
        base = math.atan2(t.y - p.y, t.x - p.x)
        for k in range(n):
            off = 0.0 if n == 1 else 0.2 * (k - (n - 1) / 2.0)
            self._missile_id += 1
            m = Missile(self._missile_id, p.owner, "missile", p.x, p.y, base + off,
                        cfg.missile_speed, cfg.missile_turn_rate, cfg.missile_max_flight,
                        target=p.target, damage=cfg.plane_missile_damage, src="plane")
            self.missiles.append(m)
            events.append({"type": "missile_launch", "agent": p.owner, "id": m.id,
                           "target": p.target, "x": round(p.x, 2), "y": round(p.y, 2),
                           "heading": round(m.heading, 4), "plane": p.id})
        p.missiles = 0

    def _plane_lost(self, p: "Plane", reason: str, by: str, weapon: str,
                    events: List[dict]) -> None:
        """Book-keeping for an aircraft gone for good (the caller removes it)."""
        c = self.ships.get(p.owner)
        if c is not None:
            if p.kind == "aew":
                c.aew_up = False
                c.aew_t = self.cfg.aew_relaunch_s
            elif p.kind == "helo":
                c.helo_up = False
                c.helo_lost = True
            else:
                c.planes_lost += 1
        ev = {"type": "plane_down" if reason == "shot" else "plane_lost", "agent": p.owner,
              "plane": p.id, "kind": p.kind, "reason": reason,
              "x": round(p.x, 1), "y": round(p.y, 1)}
        if by:
            ev["by"] = by
            ev["weapon"] = weapon
        events.append(ev)

    def _step_aa(self, dt: float, events: List[dict]) -> None:
        """Ships against enemy aircraft: Phalanx (one ready mount per plane
        within its missile range), Gatlings (the nearest plane in range, a
        per-burst-cycle kill chance), secondaries (flak, a salvo per reload
        when no ship took it)."""
        cfg = self.cfg
        if not self.planes:
            return
        down: Dict[int, Tuple[str, str]] = {}
        for a, s in self.ships.items():
            if s.dead or s.emp or s.submerged:
                continue
            has_ciws = s.ciws_missile_p > 0.0 and s.ciws_left
            has_mg = bool(s.mg_mounts)
            has_sec = s.sec is not None
            if not (has_ciws or has_mg or has_sec):
                continue
            reach = max(s.ciws_missile_range if has_ciws else 0.0,
                        cfg.mg_range * s.mg_range_mult if has_mg else 0.0,
                        float(s.sec["max_range"]) if has_sec else 0.0)
            near = []
            for p in self.planes:
                if p.id in down or self.ships[p.owner].team == s.team:
                    continue
                d = math.hypot(p.x - s.x, p.y - s.y)
                if d <= reach:
                    near.append((d, p.id, p))
            if not near:
                continue
            near.sort(key=lambda q: (q[0], q[1]))

            def shoot(p, weapon, prob, d):
                kill = self.rng.random() < prob
                events.append({"type": "aa_fire", "agent": a, "weapon": weapon,
                               "plane": p.id, "x": round(s.x, 1), "y": round(s.y, 1),
                               "sx": round(p.x, 1), "sy": round(p.y, 1), "kill": kill})
                if kill:
                    down[p.id] = (a, weapon)
            if has_ciws:
                ready = [k for k, t in enumerate(s.ciws_left) if t <= 0.0]
                for d, _, p in near:
                    if not ready or d > s.ciws_missile_range:
                        break
                    if p.id in down:
                        continue
                    k = ready.pop(0)
                    s.ciws_left[k] = cfg.ciws_cooldown
                    shoot(p, "ciws", cfg.plane_ciws_p, d)
            if has_mg:
                rng_ = cfg.mg_range * s.mg_range_mult
                tgt = next(((d, p) for d, _, p in near if d <= rng_ and p.id not in down), None)
                if tgt is not None:
                    cyc = max(1e-6, cfg.mg_reload * s.mg_reload_mult)
                    if any(s.mg_down):     # shot-up mounts: fewer guns in the air
                        live = sum(1 for t in s.mg_down if t <= 0.0) / len(s.mg_down)
                        cyc /= max(live, 1e-6)
                    prob = 1.0 - (1.0 - cfg.plane_mg_p) ** (dt / cyc)
                    shoot(tgt[1], "mg", prob, tgt[0])
            if has_sec and s.sec_reload_t >= s.sec["reload_s"] - 1e-9:
                rng_ = float(s.sec["max_range"])
                tgt = next(((d, p) for d, _, p in near if d <= rng_ and p.id not in down), None)
                if tgt is not None:
                    s.sec_reload_t = 0.0
                    shoot(tgt[1], "flak", cfg.plane_flak_p, tgt[0])
        if down:
            for p in self.planes:
                if p.id in down:
                    by, wpn = down[p.id]
                    self._plane_lost(p, "shot", by, wpn, events)
            self.planes = [p for p in self.planes if p.id not in down]

    def _step_v2_head(self, a: str, s: "Ship", cmd: int, dt: float,
                      events: List[dict], emp: bool = False) -> None:
        """狗子号 v2 missile head extras: 6 = fire the big-missile pair (one
        per ready launcher, each then reloads ``big_cooldown`` s) at the
        salvo target; 7 = lay a smoke screen on its own position."""
        cfg = self.cfg
        for k in range(len(s.big_left)):
            left = s.big_left[k] - dt
            s.big_left[k] = left if left > 1e-6 else 0.0
        if cmd == 6 and s.surfaced_steady and not emp:
            ready = [k for k, v in enumerate(s.big_left) if v <= 0.0]
            if not ready:
                return
            tgt = self.missile_target(a)
            if tgt is None:
                return
            ts = self.ships[tgt]
            base = math.atan2(ts.y - s.y, ts.x - s.x)
            n = len(ready)
            for j, k in enumerate(ready):
                off = 0.0 if n == 1 else cfg.salvo_spread * (j / (n - 1) - 0.5) * 2
                s.big_left[k] = s.big_cooldown
                self._missile_id += 1
                m = Missile(self._missile_id, a, "missile", s.x, s.y, base + off,
                            cfg.missile_speed, cfg.missile_turn_rate,
                            cfg.missile_max_flight, target=tgt, damage=s.big_damage)
                self.missiles.append(m)
                events.append({"type": "missile_launch", "agent": a, "id": m.id,
                               "target": tgt, "x": round(s.x, 2), "y": round(s.y, 2),
                               "heading": round(m.heading, 4), "big": True})
        elif cmd == 7 and s.smoke_left > 0 and not any(
                sm.owner == a and sm.t_left > cfg.smoke_time - cfg.smoke_gap
                for sm in self.smokes):
            s.smoke_left -= 1
            self._smoke_id += 1
            self.smokes.append(Smoke(self._smoke_id, a, s.x, s.y,
                                     cfg.smoke_radius, cfg.smoke_time))
            events.append({"type": "smoke", "agent": a, "id": self._smoke_id,
                           "x": round(s.x, 2), "y": round(s.y, 2),
                           "r": cfg.smoke_radius})

    def _step_auto_asw(self, a: str, s: "Ship", dt: float, events: List[dict],
                       emp: bool = False) -> None:
        """狗子号 v2: an automatic ASW rocket salvo at the nearest detected
        submerged enemy submarine within ``auto_rocket_range`` (cooldown
        ``rocket_cooldown``): ``auto_rocket_count`` rockets, one on its
        predicted position and the rest in a ring ``auto_rocket_spread``
        around it; like 柯基号's, they hurt only submerged subs."""
        cfg = self.cfg
        left = s.rocket_cd - dt
        s.rocket_cd = left if left > 1e-6 else 0.0
        if s.rocket_cd > 0.0 or emp:
            return
        best, bd = None, cfg.auto_rocket_range
        for t, ts in self.ships.items():
            if ts.dead or ts.team == s.team or not ts.submerged:
                continue
            d = math.hypot(ts.x - s.x, ts.y - s.y)
            if d <= bd and self.can_see(a, t):
                best, bd = ts, d
        if best is None:
            return
        flight = bd / max(cfg.rocket_speed, 1e-6)
        cx, cy = best.x + best.vx * flight, best.y + best.vy * flight
        if s.auto_iff and self.iff_blocked(        # IFF: a friendly sub under the pattern
                s, cx, cy, corridor=-1e9, submerged=True,
                splash=cfg.auto_rocket_spread + cfg.rocket_radius + IFF_MARGIN):
            return
        s.rocket_cd = cfg.auto_rocket_cooldown
        n = max(1, int(cfg.auto_rocket_count))
        spots = [(cx, cy)]
        for k in range(n - 1):
            th = 2.0 * math.pi * k / max(1, n - 1) + best.heading
            spots.append((cx + cfg.auto_rocket_spread * math.cos(th),
                          cy + cfg.auto_rocket_spread * math.sin(th)))
        for tx, ty in spots:
            self._charge_id += 1
            fl = math.hypot(tx - s.x, ty - s.y) / max(cfg.rocket_speed, 1e-6)
            self.charges.append(Charge(self._charge_id, a, "asw_rocket", tx, ty, fl,
                                       cfg.rocket_radius, cfg.rocket_damage, s.x, s.y))
            events.append({"type": "asw_rocket", "agent": a, "id": self._charge_id,
                           "x": round(s.x, 2), "y": round(s.y, 2),
                           "tx": round(tx, 2), "ty": round(ty, 2)})

    def _torp_threats(self, s: "Ship", reach: float) -> List[Tuple[float, "Torpedo"]]:
        """Enemy torpedoes within ``reach`` (and heard: torpedo_detect or
        sonar range) whose straight run passes over ``s``'s hull."""
        cfg = self.cfg
        hear = max(cfg.torpedo_detect, s.sonar_range)
        out = []
        for tp in self.torpedoes:
            o = self.ships.get(tp.owner)
            if o is None or o.team == s.team:
                continue
            dx, dy = s.x - tp.x, s.y - tp.y
            d = math.hypot(dx, dy)
            if d > reach or d > hear:
                continue
            c, sn = math.cos(tp.heading), math.sin(tp.heading)
            along = dx * c + dy * sn
            if along <= 0.0:
                continue
            if abs(dx * sn - dy * c) <= s.hull_half_len + s.hull_beam:
                out.append((d, tp))
            elif (tp.homing and d <= cfg.torpedo_seek_range and abs(_wrap(
                    math.atan2(dy, dx) - tp.heading)) <= math.radians(cfg.torpedo_seek_cone_deg)):
                out.append((d, tp))           # a homing torpedo that has us in its cone
        out.sort(key=lambda p: p[0])
        return out

    def _step_anti_torpedo(self, dt: float, events: List[dict]) -> None:
        """Automatic anti-torpedo defence: drop a decoy towards the nearest
        threatening torpedo, launch anti-torpedo torpedoes at close ones,
        then move decoys / anti-torpedo torpedoes."""
        cfg = self.cfg
        for a, s in self.ships.items():
            if s.dead or (s.decoys_left <= 0 and s.atts_left <= 0):
                continue
            s.decoy_cd = max(0.0, s.decoy_cd - dt)
            s.att_cd = max(0.0, s.att_cd - dt)
            if (s.decoys_left > 0 and s.decoy_cd <= 0.0) or (s.atts_left > 0 and s.att_cd <= 0.0):
                thr = self._torp_threats(s, max(cfg.decoy_trigger, cfg.att_range))
            else:
                thr = []
            if thr and s.decoys_left > 0 and s.decoy_cd <= 0.0 \
                    and cfg.decoy_min <= thr[0][0] <= cfg.decoy_trigger:
                d, tp = thr[0]
                ux, uy = (tp.x - s.x) / max(d, 1e-6), (tp.y - s.y) / max(d, 1e-6)
                off = min(cfg.decoy_offset, d * 0.5)
                self._decoy_id += 1
                self.decoys.append(Decoy(self._decoy_id, a, s.team, s.x + ux * off,
                                         s.y + uy * off, cfg.decoy_life, cfg.decoy_radius))
                s.decoys_left -= 1
                s.decoy_cd = cfg.decoy_cooldown
                events.append({"type": "decoy", "agent": a, "id": self._decoy_id,
                               "x": round(s.x + ux * off, 2), "y": round(s.y + uy * off, 2)})
            if thr and s.atts_left > 0 and s.att_cd <= 0.0:
                chased = {at.target for at in self.atts}
                for d, tp in thr:
                    if d <= cfg.att_range and tp.id not in chased:
                        self._decoy_id += 1
                        self.atts.append(Att(self._decoy_id, a, tp.id, s.x, s.y,
                                             cfg.att_max_flight))
                        s.atts_left -= 1
                        s.att_cd = cfg.att_cooldown
                        events.append({"type": "att_launch", "agent": a, "id": self._decoy_id,
                                       "target": tp.id, "x": round(s.x, 2), "y": round(s.y, 2)})
                        break
        if self.decoys:
            for dc in self.decoys:
                dc.t_left -= dt
            self.decoys = [dc for dc in self.decoys if dc.t_left > 0.0]
        if self.atts:
            torps = {tp.id: tp for tp in self.torpedoes}
            keep, dead = [], set()
            for at in self.atts:
                tp = torps.get(at.target)
                at.t_left -= dt
                if tp is None or tp.id in dead or at.t_left <= 0.0:
                    continue
                dx, dy = tp.x - at.x, tp.y - at.y
                d = math.hypot(dx, dy)
                step = cfg.att_speed * dt
                if d <= step + 6.0:
                    if self.rng.random() < cfg.att_p:
                        dead.add(tp.id)
                        events.append({"type": "att_kill", "agent": at.owner, "id": at.id,
                                       "torpedo": tp.id, "x": round(tp.x, 2), "y": round(tp.y, 2)})
                    else:
                        events.append({"type": "att_miss", "agent": at.owner, "id": at.id,
                                       "x": round(tp.x, 2), "y": round(tp.y, 2)})
                    continue
                at.x += dx / d * step
                at.y += dy / d * step
                keep.append(at)
            self.atts = keep
            if dead:
                for tp in self.torpedoes:
                    if tp.id in dead:
                        events.append({"type": "torpedo_end", "agent": tp.owner, "id": tp.id,
                                       "reason": "att", "x": round(tp.x, 2), "y": round(tp.y, 2)})
                self.torpedoes = [tp for tp in self.torpedoes if tp.id not in dead]

    def _step_smokes(self, dt: float) -> None:
        if self.smokes:
            for sm in self.smokes:
                sm.t_left -= dt
            self.smokes = [sm for sm in self.smokes if sm.t_left > 0.0]

    # ------------------------------------------------------------------
    def _step_dive(self, a: str, s: "Ship", want_down: bool, want_nuke: bool, dt: float,
                   events: List[dict]) -> None:
        """Submarine: dive / surface switch (``cfg.dive_time``; it counts as
        surfaced until a dive completes; a started switch always completes,
        so a flickering input cannot leave it half way) and
        the nuclear missile's launch preparation."""
        cfg = self.cfg
        if s.dive_t > 0.0:              # a switch, once started, runs to the end
            s.dive_t = max(0.0, s.dive_t - dt)
            if s.dive_t <= 1e-9:
                s.dive_t = 0.0
                if s.dive_dir > 0:
                    s.submerged = True
                    events.append({"type": "submerged", "agent": a, "x": s.x, "y": s.y})
                else:
                    events.append({"type": "surfaced", "agent": a, "x": s.x, "y": s.y})
                s.dive_dir = 0
        elif want_down and not s.submerged:
            s.dive_t, s.dive_dir = cfg.dive_time, 1
            events.append({"type": "dive", "agent": a, "x": s.x, "y": s.y})
        elif not want_down and s.submerged:
            s.submerged = False                           # seen again from now on
            s.dive_t, s.dive_dir = cfg.dive_time, -1
            events.append({"type": "surface", "agent": a, "x": s.x, "y": s.y})
        # nuclear missile: 15 s of preparation (refit: 8 s; everyone is
        # warned), surfaced; an EMP cuts the countdown off
        if s.nuke_prep_t > 0.0:
            if not s.surfaced_steady or s.emp:
                s.nuke_prep_t = 0.0
                events.append({"type": "nuke_abort", "agent": a,
                               "reason": "emp" if s.emp else "dived",
                               "x": s.x, "y": s.y})
                return
            s.nuke_prep_t = max(0.0, s.nuke_prep_t - dt)
            if s.nuke_prep_t <= 1e-9:
                s.nuke_prep_t = 0.0
                tgt = self.lock_target(a)
                if tgt is None:
                    events.append({"type": "nuke_abort", "agent": a, "reason": "no_lock",
                                   "x": s.x, "y": s.y})
                    return
                ts = self.ships[tgt]
                self._missile_id += 1
                m = Missile(self._missile_id, a, "nuke", s.x, s.y,
                            math.atan2(ts.y - s.y, ts.x - s.x), cfg.missile_speed,
                            cfg.missile_turn_rate, cfg.missile_max_flight, target=tgt,
                            damage=cfg.nuke_damage)
                self.missiles.append(m)
                s.nukes_left -= 1
                events.append({"type": "nuke_launch", "agent": a, "id": m.id, "target": tgt,
                               "x": round(s.x, 2), "y": round(s.y, 2)})
        elif (want_nuke and s.nukes_left > 0 and s.surfaced_steady and not s.emp
              and self.lock_target(a) is not None):
            s.nuke_prep_t = s.nuke_prep
            events.append({"type": "nuke_warning", "agent": a,
                           "x": round(s.x, 2), "y": round(s.y, 2)})

    def _launch_emp(self, a: str, s: "Ship", events: List[dict]) -> None:
        """Refit 猫猫号's EMP missile (range level 3): surfaced, surfacing or
        steady under water (wpd 2026-12-13: 水下也能发, 它不怕水), a lock
        (sonar contact when submerged), not EMP'd herself; no preparation.
        It flies like a missile at the lock target (see ``_step_missiles`` /
        ``_detonate_emp``)."""
        cfg = self.cfg
        rising = not s.submerged and s.dive_dir == -1
        steady_uw = s.submerged and s.dive_t <= 0.0
        if not (s.surfaced_steady or rising or steady_uw) or s.emp or s.emp_left <= 0:
            return
        tgt = self.lock_target(a)
        if tgt is None:
            return
        ts = self.ships[tgt]
        self._missile_id += 1
        m = Missile(self._missile_id, a, "emp", s.x, s.y, math.atan2(ts.y - s.y, ts.x - s.x),
                    cfg.emp_missile_speed, cfg.emp_missile_turn_rate, cfg.missile_max_flight,
                    target=tgt, damage=0.0)
        self.missiles.append(m)
        s.emp_left -= 1
        events.append({"type": "emp_launch", "agent": a, "id": m.id, "target": tgt,
                       "x": round(s.x, 2), "y": round(s.y, 2), "heading": round(m.heading, 4)})

    def _detonate_emp(self, m: "Missile", x: float, y: float, how: str,
                      events: List[dict]) -> None:
        """EMP pulse: every live ship within ``emp_radius`` (friend, foe and
        the launcher) is disabled for ``emp_time`` s (``emp_sub_time`` if
        submerged); a salvo or nuke countdown in progress stops. No damage."""
        cfg = self.cfg
        hit = []
        for t_a, ts in self.ships.items():
            if ts.dead or math.hypot(ts.x - x, ts.y - y) > cfg.emp_radius:
                continue
            dur = cfg.emp_sub_time if ts.submerged else cfg.emp_time
            ts.emp_t = max(ts.emp_t, dur)
            ts.salvo_left = 0
            hit.append(t_a)
        events.append({"type": "emp_detonation", "agent": m.owner, "id": m.id, "how": how,
                       "x": round(x, 2), "y": round(y, 2), "radius": cfg.emp_radius,
                       "ships": hit})

    def _step_asw(self, a: str, s: "Ship", cmd: int, dt: float, events: List[dict]) -> None:
        """柯基号's anti-submarine kit, driven by the "missile" input:
        1 = active sonar ping, 2 = drop a depth charge, 3 = fire an ASW
        rocket pattern (along the turret bearing, distance = rocket_range x
        the range-level factor). Other values hold."""
        cfg = self.cfg
        for attr in ("ping_cd", "ping_t", "dc_cd", "rocket_cd"):
            v = getattr(s, attr) - dt
            setattr(s, attr, v if v > 1e-6 else 0.0)
        if cmd == 1 and s.ping_cd <= 0.0:
            s.ping_cd = cfg.ping_cooldown
            s.ping_t = cfg.ping_reveal
            heard = []
            for t_a, ts in self.ships.items():
                if t_a == a or ts.dead or not ts.submarine:
                    continue
                if math.hypot(ts.x - s.x, ts.y - s.y) <= cfg.ping_heard:
                    ts.alert_t = cfg.ping_reveal       # the sub hears where it came from
                    ts.alert_by = a
                    ts.alert_xy = (s.x, s.y)
                    heard.append(t_a)
            events.append({"type": "ping", "agent": a, "x": round(s.x, 2), "y": round(s.y, 2),
                           "range": cfg.ping_range, "heard_by": heard})
        elif cmd == 2 and s.dc_cd <= 0.0:
            s.dc_cd = cfg.dc_cooldown
            bx = s.x - math.cos(s.heading) * s.hull_half_len    # rolls off the stern
            by = s.y - math.sin(s.heading) * s.hull_half_len
            self._charge_id += 1
            self.charges.append(Charge(self._charge_id, a, "depth_charge", bx, by,
                                       cfg.dc_fuse, cfg.dc_radius, cfg.dc_damage, bx, by))
            events.append({"type": "depth_charge", "agent": a, "id": self._charge_id,
                           "x": round(bx, 2), "y": round(by, 2)})
        elif cmd == 3 and s.rocket_cd <= 0.0 and not s.emp:
            s.rocket_cd = cfg.rocket_cooldown
            f = cfg.range_level_factors[min(s.range_level, len(cfg.range_level_factors) - 1)]
            dist = cfg.rocket_range * f
            cx = s.x + math.cos(s.turret) * dist
            cy = s.y + math.sin(s.turret) * dist
            n = max(1, int(cfg.rocket_count))
            spots = [(cx, cy)] + [
                (cx + cfg.rocket_spread * math.cos(s.turret + 2.0 * math.pi * k / max(1, n - 1)),
                 cy + cfg.rocket_spread * math.sin(s.turret + 2.0 * math.pi * k / max(1, n - 1)))
                for k in range(n - 1)]
            for tx, ty in spots:
                self._charge_id += 1
                fl = math.hypot(tx - s.x, ty - s.y) / max(cfg.rocket_speed, 1e-6)
                self.charges.append(Charge(self._charge_id, a, "asw_rocket", tx, ty, fl,
                                           cfg.rocket_radius, cfg.rocket_damage, s.x, s.y))
                events.append({"type": "asw_rocket", "agent": a, "id": self._charge_id,
                               "x": round(s.x, 2), "y": round(s.y, 2),
                               "tx": round(tx, 2), "ty": round(ty, 2)})

    def _step_charges(self, dt: float, events: List[dict], dealt: Dict[str, float],
                      taken: Dict[str, float], newly_dead: Set[str]) -> None:
        """Depth charges / ASW rockets count down and go off; only SUBMERGED
        submarines within the radius are hurt (a surfaced ship is not)."""
        keep: List[Charge] = []
        for c in self.charges:
            c.t_left -= dt
            if c.t_left > 1e-9:
                keep.append(c)
                continue
            hit = []
            if c.kind == "bomb":          # 攻击机 bombs: surface ships, first hull only
                for t_a, ts in self.ships.items():
                    if ts.dead or ts.submerged:
                        continue
                    if not self.cfg.friendly_fire and ts.team == self.ships[c.owner].team:
                        continue
                    if _hull_dist(ts, c.x, c.y, self.cfg) <= ts.hull_beam + c.radius:
                        hit.append(t_a)
                        self._apply_hit(t_a, c.owner, c.damage * ts.heavy_armor,
                                        self.cfg.plane_bomb_effect, c.x, c.y, events, dealt,
                                        taken, newly_dead, det_cap=self.cfg.missile_det_cap,
                                        extra={"weapon": "bomb"})
                        break
                events.append({"type": "bomb_burst", "agent": c.owner, "id": c.id,
                               "x": round(c.x, 2), "y": round(c.y, 2), "hit": hit})
                continue
            for t_a, ts in self.ships.items():
                if ts.dead or not ts.submerged:
                    continue
                if not self.cfg.friendly_fire and ts.team == self.ships[c.owner].team:
                    continue
                if _hull_dist(ts, c.x, c.y, self.cfg) <= c.radius:
                    hit.append(t_a)
                    self._apply_hit(t_a, c.owner, c.damage, 0.5, ts.x, ts.y, events,
                                    dealt, taken, newly_dead, extra={"weapon": c.kind})
            events.append({"type": c.kind + "_burst", "agent": c.owner, "id": c.id,
                           "x": round(c.x, 2), "y": round(c.y, 2), "radius": c.radius,
                           "hit": hit})
        self.charges = keep

    def nuke_threat(self, a: str):
        """(alert, x, y) of the nuclear threat to ``a``: an enemy nuke being
        prepared (at its launcher) or in flight (map-wide warning), else None."""
        s = self.ships[a]
        for m in self.missiles:
            if m.kind == "nuke" and self.ships[m.owner].team != s.team:
                return m.x, m.y
        for b, o in self.ships.items():
            if o.team != s.team and not o.dead and o.nuke_prep_t > 0.0:
                return o.x, o.y
        return None

    def _detonate_nuke(self, m: "Missile", x: float, y: float, how: str, events: List[dict],
                       dealt: Dict[str, float], taken: Dict[str, float],
                       newly_dead: Set[str]) -> None:
        """核爆: every live ship within ``nuke_radius`` (friend, foe and the
        launcher) is hit. "pct" mode (default, wpd option A): 100 % of its max
        HP inside ``nuke_kill_radius``, then linearly down to 0 % at
        ``nuke_radius``. "abs" mode (v1): ``nuke_damage`` x (1 - d / radius).
        Submerged ships take ``nuke_sub_factor`` of it."""
        cfg = self.cfg
        events.append({"type": "nuke_detonation", "agent": m.owner, "id": m.id, "how": how,
                       "x": round(x, 2), "y": round(y, 2), "radius": cfg.nuke_radius,
                       "kill_radius": (cfg.nuke_kill_radius if cfg.nuke_mode == "pct"
                                       else 0.0)})
        for t_a, ts in self.ships.items():
            if ts.dead:
                continue
            d = math.hypot(ts.x - x, ts.y - y)
            if d >= cfg.nuke_radius:
                continue
            if cfg.nuke_mode == "pct":
                k = cfg.nuke_kill_radius
                frac = 1.0 if d <= k else 1.0 - (d - k) / max(1e-9, cfg.nuke_radius - k)
                dmg = ts.max_hp * frac
            else:
                dmg = cfg.nuke_damage * (1.0 - d / cfg.nuke_radius)
            if ts.submerged:
                dmg *= cfg.nuke_sub_factor
            before = dealt[m.owner]
            self._apply_hit(t_a, m.owner, dmg, cfg.missile_effect, ts.x, ts.y, events,
                            dealt, taken, newly_dead, det_cap=cfg.missile_det_cap,
                            extra={"weapon": "nuke"})
            if t_a == m.owner:
                dealt[m.owner] = before    # hurting yourself is not damage dealt

    def can_see(self, a: str, t: str) -> bool:
        """Whether ship ``a`` detects ship ``t`` now: within its sight, or
        -- for a submerged submarine -- only within ``a``'s sonar range."""
        s, ts = self.ships[a], self.ships[t]
        if ts.dead or s.dead:
            return False
        d = math.hypot(ts.x - s.x, ts.y - s.y)
        if s.alert_t > 0.0 and s.alert_by == t:
            return True                    # heard its active sonar ping
        if ts.submerged:
            if self.air_spot and self.air_spot.get(s.team, {}).get(t, -1.0) >= self.t:
                return True                # an anti-sub plane of its side holds the contact
            return d <= self.sonar_reach(s, ts) or (s.ping_t > 0.0 and d <= self.cfg.ping_range)
        return d <= s.sight(self.cfg) and not self.smoked(s, ts)

    def sonar_reach(self, s: "Ship", ts: "Ship") -> float:
        """How far ``s``'s (passive) sonar hears submerged ``ts``: its sonar
        range, x cfg.quiet_sonar_mult while ``ts`` runs quiet (refit 猫猫号)."""
        return s.sonar_range * (self.cfg.quiet_sonar_mult if ts.quiet else 1.0)

    def smoked(self, s: "Ship", ts: "Ship") -> bool:
        """A smoke screen lies on the sight line s -> ts (radar and eyes)."""
        for sm in self.smokes:
            if _seg_hits_circle(s.x, s.y, ts.x, ts.y, sm.x, sm.y, sm.radius):
                return True
        return False

    def _fire_salvo(self, a: str, s: "Ship", mounts, barrels: int, gap: float,
                    ax: float, ay: float, aim: float, spread: float, range_frac: float,
                    speed: float, damage: float, effect: float, calibre: float,
                    battery: str, level: int, events: List[dict]) -> None:
        """One shell per barrel of every mount ((along, across) px on the
        hull), each aimed from its own mount at (ax, ay) with its own spread."""
        cfg = self.cfg
        ch, sh_ = math.cos(s.heading), math.sin(s.heading)
        for along, across in mounts:
            for b in range(barrels):
                side = across + (b - (barrels - 1) / 2.0) * gap   # across the bow
                px = s.x + ch * along - sh_ * side
                py = s.y + sh_ * along + ch * side
                err = float(self.rng.normal(0.0, spread))
                derr = float(self.rng.normal(0.0, range_frac * aim))
                ang = math.atan2(ay - py, ax - px) + err
                dist = max(cfg.ship_radius * 1.5, math.hypot(ax - px, ay - py) + derr)
                tx = px + math.cos(ang) * dist
                ty = py + math.sin(ang) * dist
                flight = dist / speed
                self.shells.append(Shell(a, px, py, speed * math.cos(ang),
                                         speed * math.sin(ang), tx, ty, flight,
                                         damage=damage, effect=effect, calibre=calibre,
                                         battery=battery))
                ev = {"type": "fire", "agent": a, "level": level,
                      "x": px, "y": py, "tx": round(tx, 2), "ty": round(ty, 2),
                      "spread": round(spread, 5), "err": round(err, 5),
                      "derr": round(derr, 3)}
                if battery != "main":
                    ev["battery"] = battery
                events.append(ev)

    def _fire_broadside(self, a: str, s: "Ship", fire: bool, level: int, dt: float,
                        events: List[dict]) -> None:
        """舷炮: each side reloads on its own; with "fire" a loaded side whose
        beam lies within ``arc_deg`` of the turret (aim) bearing fires all its
        guns along that bearing at the chosen range level (guns spread along
        the hull on that side, each with its own large spread)."""
        g = s.bs
        for k in (0, 1):
            left = s.bs_left[k] - dt
            s.bs_left[k] = left if left > 1e-6 else 0.0
        if not fire:
            return
        arc = math.radians(g["arc_deg"])
        n = int(g["cannons"])
        for k, side in ((0, 1.0), (1, -1.0)):          # 0 = port (left), 1 = starboard
            if s.bs_left[k] > 0.0:
                continue
            beam = s.heading + side * math.pi / 2.0
            if abs(_wrap(s.turret - beam)) > arc + 1e-9:
                continue
            aim = s.shell_ranges[min(level, len(s.shell_ranges) - 1)]
            ax = s.x + math.cos(s.turret) * aim
            ay = s.y + math.sin(s.turret) * aim
            span = 0.75 * s.hull_half_len
            mounts = [(span * (2.0 * i / max(1, n - 1) - 1.0), side * s.hull_beam)
                      for i in range(n)]
            spread = g["base_spread"] + g["spread_per_px"] * aim
            self._fire_salvo(a, s, mounts, 1, 0.0, ax, ay, aim, spread,
                             g["range_spread_frac"], g["shell_speed"], g["shell_damage"],
                             g["effect_scale"], g["calibre_mm"], "broadside", level, events)
            s.bs_left[k] = g["reload_s"]
            events.append({"type": "broadside", "agent": a, "side": "port" if k == 0
                           else "starboard", "x": round(s.x, 2), "y": round(s.y, 2),
                           "bearing": round(s.turret, 4)})

    def threat_range(self, o: "Ship") -> float:
        """How far ship ``o`` can SEE and HIT a surfaced submarine (wpd):
        its sight (radar, else eyes / telescope; a satellite sees all) or
        its longest surface weapon (gun, secondaries, broadside), whichever
        is farther. A submerged sub sees only by sonar."""
        cfg = self.cfg
        if o.submarine and o.submerged:
            return o.sonar_range
        reach = o.sight(cfg)
        if o.gun_mounts:
            reach = max(reach, o.max_range)
        if o.sec is not None:
            reach = max(reach, float(o.sec["max_range"]))
        if o.bs is not None:
            reach = max(reach, float(o.bs["max_range"]))
        return reach

    def board_gap(self, s: "Ship", t: "Ship") -> float:
        """Hull gap for boarding: centre distance minus two ship radii."""
        return math.hypot(t.x - s.x, t.y - s.y) - 2.0 * self.cfg.ship_radius

    def boardable(self, s: "Ship", t: "Ship") -> bool:
        """``s`` (a boarding ship) can board ``t`` right now: a live enemy on
        the surface below ``board_hp_frac`` of its max HP within ``board_gap``."""
        cfg = self.cfg
        return (s.boarding and not s.dead and not t.dead and t.team != s.team
                and not t.submerged and t.hp < cfg.board_hp_frac * t.max_hp
                and self.board_gap(s, t) <= cfg.board_gap + 1e-9)

    def _step_boarding(self, dt: float, events: List[dict], newly_dead: Set[str]) -> None:
        """登船: a boarding ship that stays alongside a crippled enemy for
        ``board_time`` s captures it — the prize is struck from its side
        (counted like a sinking: a "boarded" event plus a "sink" with
        weapon "boarding"); the timer resets whenever the conditions break."""
        cfg = self.cfg
        for a, s in self.ships.items():
            if not s.boarding:
                continue
            if s.dead:
                s.board_t.clear()
                continue
            for t_a in list(s.board_t):
                if not self.boardable(s, self.ships[t_a]):
                    del s.board_t[t_a]
            for t_a, ts in self.ships.items():
                if t_a == a or not self.boardable(s, ts):
                    continue
                s.board_t[t_a] = s.board_t.get(t_a, 0.0) + dt
                if s.board_t[t_a] >= cfg.board_time - 1e-9:
                    ts.hp = 0.0
                    ts.dead = True
                    newly_dead.add(t_a)
                    for o in self.ships.values():
                        o.board_t.pop(t_a, None)
                    events.append({"type": "boarded", "agent": t_a, "by": a,
                                   "x": round(ts.x, 2), "y": round(ts.y, 2)})
                    events.append({"type": "sink", "agent": t_a, "by": a,
                                   "x": ts.x, "y": ts.y, "weapon": "boarding"})

    def _fire_secondary(self, a: str, s: "Ship", events: List[dict]) -> None:
        """副炮: automatic fire control. When reloaded, the mounts on the side
        facing the nearest enemy in sight (within the battery's range) fire
        at its predicted position (lead = its velocity x flight time)."""
        g = s.sec
        s.sec_reload_t += self.cfg.dt
        if s.sec_reload_t < g["reload_s"] - 1e-9:
            return
        tgt = self.lock_target(a)
        if tgt is None:
            return
        ts = self.ships[tgt]
        d = math.hypot(ts.x - s.x, ts.y - s.y)
        if d > g["max_range"]:
            return
        t_f = d / g["shell_speed"]
        ax, ay = ts.x + ts.vx * t_f, ts.y + ts.vy * t_f
        aim = math.hypot(ax - s.x, ay - s.y)
        if aim > g["max_range"]:
            return
        # which beam faces the target: + = left of the bow
        cross = math.cos(s.heading) * (ay - s.y) - math.sin(s.heading) * (ax - s.x)
        side = 1.0 if cross >= 0.0 else -1.0
        mounts = [(al, ac) for al, ac in g["mounts"] if ac == 0.0 or ac * side > 0.0]
        if not mounts:
            return
        spread = g["base_spread"] + g["spread_per_px"] * aim
        self._fire_salvo(a, s, mounts, g["barrels"], g["barrel_gap"], ax, ay, aim, spread,
                         g["range_spread_frac"], g["shell_speed"], g["shell_damage"],
                         g["effect_scale"], g["calibre_mm"], "secondary", -1, events)
        s.sec_reload_t = 0.0

    def _fire_light_arms(self, a: str, s: "Ship", dt: float, events: List[dict]) -> None:
        """Skiff crew: an AK-47 burst every ``ak_reload`` s at the nearest
        enemy in sight within ``ak_range``, and an RPG (``rpg_stock`` per
        skiff, ``rpg_reload`` s) within ``rpg_range``. Both are shells
        (small calibre: armour halves them; CIWS can kill an RPG in flight)."""
        cfg = self.cfg
        s.ak_t += dt
        s.rpg_t += dt
        best, bd = None, max(cfg.ak_range, cfg.rpg_range)
        for t, ts in self.ships.items():
            if ts.dead or ts.team == s.team or ts.submerged:
                continue
            d = math.hypot(ts.x - s.x, ts.y - s.y)
            if d <= bd and self.can_see(a, t):
                best, bd = ts, d
        if best is None:
            return
        for kind, rng_, rel, spd, dmg, cal, spread in (
                ("ak", cfg.ak_range, cfg.ak_reload, cfg.ak_speed, cfg.ak_damage, 7.62, 0.06),
                ("rpg", cfg.rpg_range, cfg.rpg_reload, cfg.rpg_speed, cfg.rpg_damage,
                 cfg.rpg_calibre, 0.05)):
            if bd > rng_:
                continue
            if kind == "ak":
                if s.ak_t < rel - 1e-9:
                    continue
                s.ak_t = 0.0
            else:
                if s.rpg_t < rel - 1e-9 or s.rpg_left <= 0:
                    continue
                s.rpg_t = 0.0
                s.rpg_left -= 1
            t_f = bd / spd
            ax, ay = best.x + (best.vx - s.vx) * t_f, best.y + (best.vy - s.vy) * t_f
            aim = math.hypot(ax - s.x, ay - s.y)
            self._fire_salvo(a, s, ((0.0, 0.0),), 1, 0.0, ax, ay, aim, spread, 0.05,
                             spd, dmg, 0.05 if kind == "ak" else 0.3, cal, kind, -1, events)

    def _fire_mg(self, a: str, s: "Ship", dt: float, events: List[dict]) -> None:
        """Heavy machine guns (狗子号 v2): every ``mg_reload`` s the mounts
        on the beam facing the target fire one burst each at its predicted
        position. Target: the nearest skiff / boarding-capable enemy within
        ``mg_priority_range``, else the nearest surface enemy in sight
        within ``mg_range``."""
        cfg = self.cfg
        s.mg_t += dt
        if any(s.mg_down):   # shot-up mounts come back after a while
            s.mg_down = [max(0.0, t - dt) for t in s.mg_down]
        if s.mg_t < cfg.mg_reload * s.mg_reload_mult - 1e-9:
            return
        cands = []
        for t, ts in self.ships.items():
            if ts.dead or ts.team == s.team or ts.submerged:
                continue
            d = math.hypot(ts.x - s.x, ts.y - s.y)
            if d > cfg.mg_range * s.mg_range_mult or not self.can_see(a, t):
                continue
            pri = 0 if ((ts.ship_class == "skiff" or ts.boarding)
                        and d <= cfg.mg_priority_range) else 1
            cands.append((pri, d, t))
        cands.sort()
        best = None
        for _, d, t in cands:          # IFF: the best target with a clear line
            ts = self.ships[t]
            t_f = d / cfg.mg_speed
            ax, ay = ts.x + ts.vx * t_f, ts.y + ts.vy * t_f
            if not s.auto_iff or not self.iff_blocked(s, ax, ay):
                best = ts
                break
        if best is None:
            return
        cross = math.cos(s.heading) * (ay - s.y) - math.sin(s.heading) * (ax - s.x)
        side = 1.0 if cross >= 0.0 else -1.0
        mounts = [m for k, m in enumerate(s.mg_mounts)
                  if m[1] * side > 0.0 and s.mg_down[k] <= 0.0]
        if not mounts:
            return
        aim = math.hypot(ax - s.x, ay - s.y)
        self._fire_salvo(a, s, mounts, 1, 0.0, ax, ay, aim, 0.02 + 0.0001 * aim, 0.05,
                         cfg.mg_speed, (cfg.mg_damage if s.mg_dmg is None else s.mg_dmg), 0.05, cfg.mg_calibre, "mg", -1, events)
        s.mg_t = 0.0

    def _step_ciws(self, dt: float, events: List[dict], dealt=None, taken=None,
                   newly_dead=None) -> None:
        """CIWS 近防炮: every ready mount of a live ship engages one incoming
        enemy shell that comes within ``ciws_range`` of the ship during this
        tick's flight (and is aimed to land within ``ciws_guard`` of it),
        soonest-to-land first. Kill chance ``ciws_p`` (half for heavy shells),
        then the mount cools down. A shell is engaged at most once; a killed
        shell is removed before it can land. Missiles and torpedoes are
        ignored (interceptors handle missiles)."""
        cfg = self.cfg
        for a, s in self.ships.items():
            if not s.ciws_left:
                continue
            for k in range(len(s.ciws_left)):
                left = s.ciws_left[k] - dt
                s.ciws_left[k] = left if left > 1e-6 else 0.0
            if s.dead or s.emp:
                continue
            ready = [k for k, t in enumerate(s.ciws_left) if t <= 0.0]
            if not ready:
                continue
            cands = []
            for sh in self.shells:
                if sh.ciws_engaged or self.ships[sh.owner].team == s.team:
                    continue
                # aimed to land near this ship -- or near a live ally (fleet)
                if math.hypot(sh.tx - s.x, sh.ty - s.y) > cfg.ciws_guard and not any(
                        o is not s and not o.dead and o.team == s.team
                        and math.hypot(sh.tx - o.x, sh.ty - o.y) <= cfg.ciws_guard
                        for o in self.ships.values()):
                    continue
                # closest approach to the ship along this tick's flight segment
                if sh.age + dt >= sh.flight - 1e-9:
                    nx, ny = sh.tx, sh.ty
                else:
                    nx, ny = sh.x + sh.vx * dt, sh.y + sh.vy * dt
                hit = _seg_entry(s.x, s.y, cfg.ciws_range, sh.x, sh.y, nx, ny)
                if hit is not None:
                    cands.append((sh.t_left, len(cands), sh, hit[0], hit[1]))
            cands.sort(key=lambda c: (c[0], c[1]))
            killed = []
            for k, (_, _, sh, cx, cy) in zip(ready, cands):
                sh.ciws_engaged = True
                s.ciws_left[k] = cfg.ciws_cooldown
                # sx / sy: where the burst meets the shell (it enters CIWS range)
                events.append({"type": "ciws_fire", "agent": a, "owner": sh.owner,
                               "x": round(s.x, 2), "y": round(s.y, 2),
                               "sx": round(cx, 2), "sy": round(cy, 2)})
                p = min(1.0, cfg.ciws_p * s.ciws_p_mult) * (
                    0.5 if sh.calibre >= cfg.ciws_heavy_mm else 1.0)
                if self.rng.random() < p:
                    killed.append(sh)
                    events.append({"type": "ciws_kill", "agent": a, "owner": sh.owner,
                                   "x": round(cx, 2), "y": round(cy, 2)})
            if killed:
                gone = {id(sh) for sh in killed}
                self.shells = [sh for sh in self.shells if id(sh) not in gone]
            spare = ready[len(cands):]
            # Phalanx (狗子号 refit): spare mounts engage enemy missiles / nukes
            # within the surface range, each missile once per ship
            if spare and s.ciws_missile_p > 0.0 and not s.submerged:
                spare = self._ciws_missiles(a, s, spare, events, dealt, taken, newly_dead)
            # surface mode: mounts left over after the shells fire at a ship
            if spare and cfg.ciws_surface_range > 0.0:
                self._ciws_surface(a, s, spare, events)

    def _ciws_missiles(self, a: str, s: "Ship", mounts: List[int], events: List[dict],
                       dealt, taken, newly_dead) -> List[int]:
        """Phalanx vs missiles: one spare mount per enemy missile / nuke within
        the class's ``ciws_missile_range``, nearest first, each missile
        engaged at most once by this ship; kill chance ``ciws_missile_p``. A
        shot-down nuke still goes off where it is hit (as with interceptors).
        Returns the mounts still free."""
        cfg = self.cfg
        rng_ = s.ciws_missile_range
        cands = sorted(
            (math.hypot(m.x - s.x, m.y - s.y), m.id, m) for m in self.missiles
            if m.kind in ("missile", "nuke", "emp") and self.ships[m.owner].team != s.team
            and (a, m.id) not in self._ciws_tried)
        cands = [m for d, _, m in cands if d <= rng_]
        free = list(mounts)
        gone = set()
        for m in cands:
            if not free:
                break
            k = free.pop(0)
            s.ciws_left[k] = cfg.ciws_cooldown
            self._ciws_tried.add((a, m.id))
            events.append({"type": "ciws_fire", "agent": a, "owner": m.owner, "missile": m.id,
                           "x": round(s.x, 2), "y": round(s.y, 2),
                           "sx": round(m.x, 2), "sy": round(m.y, 2)})
            p = (self.cfg.emp_intercept_p if m.kind == "emp" and self.cfg.emp_intercept_p is not None
                 else s.ciws_missile_p)
            if self.rng.random() < p:
                gone.add(m.id)
                events.append({"type": "ciws_kill", "agent": a, "owner": m.owner,
                               "missile": m.id, "kind": m.kind,
                               "x": round(m.x, 2), "y": round(m.y, 2)})
                if m.kind == "nuke" and dealt is not None:   # it still goes off here
                    self._detonate_nuke(m, m.x, m.y, "intercepted", events, dealt, taken,
                                        newly_dead)
        if gone:
            self.missiles = [m for m in self.missiles if m.id not in gone]
        return free

    def iff_blocked(self, s: "Ship", ax: float, ay: float, corridor: float = IFF_CORRIDOR,
                    splash: Optional[float] = None, submerged: bool = False) -> bool:
        """IFF for automatic weapons: True if a live friendly hull lies within
        ``corridor`` px of the line from ``s`` to the aim point, or within
        ``splash`` (default cfg.splash_radius + IFF_MARGIN) of the aim point.
        ``submerged``: only submerged friends count (ASW weapons), else only
        surfaced ones (shells pass over a submerged sub)."""
        splash = self.cfg.splash_radius + IFF_MARGIN if splash is None else splash
        dx, dy = ax - s.x, ay - s.y
        L2 = dx * dx + dy * dy
        for o in self.ships.values():
            if o is s or o.dead or o.team != s.team or o.submerged != submerged:
                continue
            if _hull_dist(o, ax, ay, self.cfg) <= o.hull_beam + splash:
                return True
            u = 0.0 if L2 <= 1e-9 else max(0.0, min(1.0, ((o.x - s.x) * dx + (o.y - s.y) * dy) / L2))
            if _hull_dist(o, s.x + u * dx, s.y + u * dy, self.cfg) <= o.hull_beam + corridor:
                return True
        return False

    def torpedo_path_blocked(self, s: "Ship", x0: float, y0: float, heading: float) -> bool:
        """Torpedo IFF: a live friendly hull (any depth: torpedoes hit subs
        too) in the run cone (TORPEDO_IFF_DEG either side, plus the hull
        beam and TORPEDO_IFF_PAD) ahead of the tube, within the max run."""
        ch, sh = math.cos(heading), math.sin(heading)
        tan_c = math.tan(math.radians(TORPEDO_IFF_DEG))
        for o in self.ships.values():
            if o is s or o.dead or o.team != s.team:
                continue
            along = (o.x - x0) * ch + (o.y - y0) * sh
            if along < -o.hull_half_len or along > self.cfg.torpedo_max_run + o.hull_half_len:
                continue
            across = abs(-(o.x - x0) * sh + (o.y - y0) * ch)
            # the hull's extent across the run (its heading relative to the run)
            ext = abs(math.sin(o.heading - heading)) * o.hull_half_len + o.hull_beam
            if across <= ext + TORPEDO_IFF_PAD + max(0.0, along) * tan_c:
                return True
        return False

    def _ciws_surface(self, a: str, s: "Ship", mounts: List[int],
                      events: List[dict]) -> None:
        """近防炮打水面目标: each spare mount fires one 20 mm burst (a small
        fast shell, battery "ciws") at an enemy ship in sight within
        ``ciws_surface_range``, aimed at its predicted position. Mounts
        spread over the nearest targets (skiffs / boarders first), so a
        surrounded ship covers every side; cooldown ``ciws_surface_cooldown``."""
        cfg = self.cfg
        cands = []
        for t, ts in self.ships.items():
            if ts.dead or ts.team == s.team or ts.submerged:
                continue
            d = math.hypot(ts.x - s.x, ts.y - s.y)
            if d > cfg.ciws_surface_range * s.ciws_surface_mult or not self.can_see(a, t):
                continue
            pri = 0 if (ts.ship_class == "skiff" or ts.boarding) else 1
            cands.append((pri, d, t))
        if not cands:
            return
        cands.sort()
        aims = []
        for _, d, tgt in cands:
            ts = self.ships[tgt]
            t_f = d / cfg.ciws_surface_speed
            ax, ay = ts.x + ts.vx * t_f, ts.y + ts.vy * t_f
            if s.auto_iff and self.iff_blocked(s, ax, ay):
                continue                      # IFF: a friend in the way
            aims.append((tgt, ax, ay))
        if not aims:
            return
        for i, k in enumerate(mounts):
            tgt, ax, ay = aims[i % len(aims)]
            aim = math.hypot(ax - s.x, ay - s.y)
            s.ciws_left[k] = cfg.ciws_surface_cooldown
            events.append({"type": "ciws_fire", "agent": a, "owner": tgt, "surface": True,
                           "x": round(s.x, 2), "y": round(s.y, 2),
                           "sx": round(ax, 2), "sy": round(ay, 2)})
            self._fire_salvo(a, s, [(0.0, 0.0)], 1, 0.0, ax, ay, aim,
                             cfg.ciws_surface_spread, 0.02, cfg.ciws_surface_speed,
                             cfg.ciws_surface_damage * s.ciws_surface_dmg_mult, 0.05, 20.0,
                             "ciws", -1, events)

    def _step_shells(self, dt: float, events: List[dict], dealt: Dict[str, float],
                     taken: Dict[str, float], newly_dead: Set[str]) -> None:
        cfg = self.cfg
        keep: List[Shell] = []
        for sh in self.shells:
            sh.age += dt
            landed = sh.age >= sh.flight - 1e-9
            if landed:
                sh.x, sh.y = sh.tx, sh.ty
            else:
                sh.x += sh.vx * dt
                sh.y += sh.vy * dt
            blocked = False
            for ix, iy, ir in cfg.islands:
                if math.hypot(sh.x - ix, sh.y - iy) < ir + SHELL_RADIUS:
                    events.append({"type": "splash", "agent": sh.owner,
                                   "x": sh.x, "y": sh.y})
                    blocked = True
                    break
            if blocked:
                continue
            if not landed:
                keep.append(sh)
                continue
            if not (0.0 <= sh.x <= cfg.map_size and 0.0 <= sh.y <= cfg.map_size):
                events.append({"type": "miss", "agent": sh.owner, "x": sh.x, "y": sh.y})
                continue
            hit_any = False
            own_team = self.ships[sh.owner].team
            for t_a, ts in self.ships.items():
                if t_a == sh.owner or ts.dead or ts.submerged:   # shells pass over a sub
                    continue
                if not cfg.friendly_fire and ts.team == own_team:
                    continue
                if _hull_dist(ts, sh.x, sh.y, cfg) <= ts.hull_beam + cfg.splash_radius:
                    hit_any = True
                    dmg = sh.damage
                    if ts.armor and sh.calibre < cfg.armor_min_mm:
                        dmg *= cfg.armor_factor      # the belt stops small shells
                    dmg *= ts.shell_armor
                    self._apply_hit(t_a, sh.owner, dmg, sh.effect, sh.x, sh.y,
                                    events, dealt, taken, newly_dead,
                                    extra=None if sh.battery == "main"
                                    else {"battery": sh.battery})
            if not hit_any:
                near = [math.hypot(sh.x - ts.x, sh.y - ts.y)
                        for t_a, ts in self.ships.items()
                        if t_a != sh.owner and not ts.dead]
                ev = {"type": "miss", "agent": sh.owner, "x": sh.x, "y": sh.y,
                      "miss_dist": round(min(near), 2) if near else None}
                if sh.battery != "main":
                    ev["battery"] = sh.battery
                events.append(ev)
        self.shells = keep

    def _apply_hit(self, t_a: str, by: str, dmg: float, effect: float, x: float, y: float,
                   events: List[dict], dealt: Dict[str, float], taken: Dict[str, float],
                   newly_dead: Set[str], det_cap: Optional[float] = None,
                   extra: Optional[dict] = None) -> None:
        """``by`` deals ``dmg`` to ``t_a`` at (x, y), then rolls magazine
        detonation / fire / part damage scaled by ``effect`` (the detonation
        chance capped at ``det_cap``) and sinks it at 0 HP."""
        cfg = self.cfg
        ts = self.ships[t_a]
        dealt[by] += dmg
        taken[t_a] += dmg
        ts.hp -= dmg
        ev = {"type": "hit", "by": by, "on": t_a, "damage": dmg, "x": x, "y": y}
        if extra:
            ev.update(extra)
        events.append(ev)
        ts.last_hit_t = self.t
        det_p = cfg.detonation_chance * (cfg.dc_detonation_factor
                                         if ts.damage_control else 1.0)
        det_p *= effect * ts.detonation_mult
        if det_cap is not None:
            det_p = min(det_p, det_cap)
        if ts.hp > 0.0 and det_p > 0.0 and self.rng.random() < det_p:
            rest = ts.hp                  # the rest of its HP goes up at once
            dealt[by] += rest
            taken[t_a] += rest
            ts.hp = 0.0
            events.append({"type": "detonation", "agent": t_a,
                           "by": by, "damage": round(rest, 2),
                           "x": ts.x, "y": ts.y, **(extra or {})})
        elif ts.hp > 0.0 and cfg.fire_chance > 0.0 \
                and self.rng.random() < cfg.fire_chance * effect:
            if ts.burn_t <= 0.0:
                events.append({"type": "ignite", "agent": t_a,
                               "by": by, "x": ts.x, "y": ts.y})
            ts.burn_t = cfg.fire_duration * (cfg.dc_fire_factor
                                             if ts.damage_control else 1.0)
            ts.burn_by = by
        if ts.hp > 0.0 and cfg.part_damage:
            k = cfg.dc_fire_factor if ts.damage_control else 1.0
            for part in PARTS:
                if self.rng.random() < PART_CHANCE[part] * effect:
                    if part == "radar" and (ts.radar_range <= 0.0 or ts.satellite):
                        continue          # nothing to knock out / the satellite sees on
                    if ts.parts[part] <= 0.0:
                        events.append({"type": "part_damage", "agent": t_a,
                                       "part": part, "by": by,
                                       "x": ts.x, "y": ts.y})
                    ts.parts[part] = PART_DURATION[part] * k
                    if part == "flooding":
                        ts.flood_by = by
        if ts.hp <= 0.0:
            ts.hp = 0.0
            ts.dead = True
            newly_dead.add(t_a)
            events.append({"type": "sink", "agent": t_a,
                           "by": by, "x": ts.x, "y": ts.y, **(extra or {})})

    def _step_torpedoes(self, dt: float, events: List[dict], dealt: Dict[str, float],
                        taken: Dict[str, float], newly_dead: Set[str]) -> None:
        """Torpedoes run straight; the first hull they touch (any ship but
        the launcher, friend or foe) takes the warhead. Islands, the map edge
        and the end of the run stop them harmlessly."""
        cfg = self.cfg
        keep: List[Torpedo] = []
        for tp in self.torpedoes:
            if tp.homing:
                self._seek(tp, dt)
            max_run = cfg.torpedo_max_run if tp.max_run is None else tp.max_run
            step = min(tp.speed * dt, max_run - tp.run)
            tp.x += math.cos(tp.heading) * step
            tp.y += math.sin(tp.heading) * step
            tp.run += step
            target = None
            own_team = self.ships[tp.owner].team
            took = None
            for dc in self.decoys:
                if dc.team == own_team or dc.id in tp.tried:
                    continue
                if math.hypot(tp.x - dc.x, tp.y - dc.y) <= dc.radius:
                    tp.tried = tp.tried + (dc.id,)
                    if self.rng.random() < cfg.decoy_p:
                        took = dc
                        break
            if took is not None:
                events.append({"type": "torpedo_end", "agent": tp.owner, "id": tp.id,
                               "reason": "decoy", "x": round(tp.x, 2), "y": round(tp.y, 2)})
                continue
            for t_a, ts in self.ships.items():
                if t_a == tp.owner or ts.dead:
                    continue
                if not cfg.friendly_fire and ts.team == own_team:
                    continue
                if _hull_dist(ts, tp.x, tp.y, cfg) <= ts.hull_beam + cfg.torpedo_hit_pad:
                    target = t_a
                    break
            if target is not None:
                events.append({"type": "torpedo_hit", "agent": tp.owner, "on": target,
                               "id": tp.id, "x": round(tp.x, 2), "y": round(tp.y, 2)})
                self._apply_hit(target, tp.owner,
                                (cfg.torpedo_damage if tp.damage is None else tp.damage)
                                * self.ships[target].torpedo_armor,
                                cfg.torpedo_effect,
                                tp.x, tp.y, events, dealt, taken, newly_dead,
                                det_cap=cfg.torpedo_det_cap,
                                extra={"weapon": ("air_torpedo" if tp.src == "plane" else
                                                  "helo_torpedo" if tp.src == "helo"
                                                  else "torpedo")})
                ts = self.ships[target]
                if tp.flood > 0.0 and not ts.dead:     # torpedo bomber: a hole below the belt
                    if ts.parts["flooding"] <= 0.0:
                        events.append({"type": "part_damage", "agent": target,
                                       "part": "flooding", "by": tp.owner,
                                       "x": ts.x, "y": ts.y})
                    k = cfg.dc_fire_factor if ts.damage_control else 1.0
                    ts.parts["flooding"] = max(ts.parts["flooding"], tp.flood * k)
                    ts.flood_by = tp.owner
                    ts.flood_rate = cfg.plane_torp_flood_dps
                continue
            reason = None
            if any(math.hypot(tp.x - ix, tp.y - iy) < ir for ix, iy, ir in cfg.islands):
                reason = "island"
            elif not (0.0 <= tp.x <= cfg.map_size and 0.0 <= tp.y <= cfg.map_size):
                reason = "edge"
            elif tp.run >= max_run - 1e-9:
                reason = "spent"
            if reason:
                events.append({"type": "torpedo_end", "agent": tp.owner, "id": tp.id,
                               "reason": reason, "x": round(tp.x, 2), "y": round(tp.y, 2)})
                continue
            keep.append(tp)
        self.torpedoes = keep

    def _seek(self, tp: "Torpedo", dt: float) -> None:
        """Homing torpedo seeker: turn (at most cfg.torpedo_seek_turn rad/s)
        towards the nearest enemy hull or enemy decoy (not yet passed) within
        cfg.torpedo_seek_range and +-cfg.torpedo_seek_cone_deg of the heading."""
        cfg = self.cfg
        o = self.ships.get(tp.owner)
        team = o.team if o is not None else None
        cone = math.radians(cfg.torpedo_seek_cone_deg)
        best, bd = None, cfg.torpedo_seek_range
        cands = [(ts.x, ts.y) for k, ts in self.ships.items()
                 if k != tp.owner and not ts.dead and ts.team != team]
        cands += [(dc.x, dc.y) for dc in self.decoys
                  if dc.team != team and dc.id not in tp.tried]
        for x, y in cands:
            d = math.hypot(x - tp.x, y - tp.y)
            if d > bd or d < 1e-6:
                continue
            want = math.atan2(y - tp.y, x - tp.x)
            if abs(_wrap(want - tp.heading)) <= cone:
                best, bd = want, d
        if best is not None:
            lim = cfg.torpedo_seek_turn * dt
            tp.heading = _wrap(tp.heading + max(-lim, min(lim, _wrap(best - tp.heading))))

    def _split_target(self, a: str, s: "Ship") -> Optional[str]:
        """Split fire (fleet mode, director ships with >= 4 mounts): a second
        locked enemy in gun range, other than the one the turret points at,
        for the aft mounts. None in 1v1 (there is no second enemy)."""
        if not s.rangefinder:
            return None
        cands = []
        for t_a, ts in self.ships.items():
            if not self._lockable(a, t_a):
                continue
            d = math.hypot(ts.x - s.x, ts.y - s.y)
            if d > s.max_range:
                continue
            off = abs(_wrap(math.atan2(ts.y - s.y, ts.x - s.x) - s.turret))
            cands.append((off, d, t_a))
        if len(cands) < 2:
            return None
        cands.sort()
        return min(cands[1:], key=lambda c: (c[1], c[2]))[2]   # nearest other one

    def _too_close(self, a: str, t: str) -> bool:
        """True if ship ``t`` is inside ``a``'s missile minimum range."""
        s, ts = self.ships[a], self.ships[t]
        return math.hypot(ts.x - s.x, ts.y - s.y) < self.cfg.missile_min_range

    def lock_target(self, a: str) -> Optional[str]:
        """The nearest live enemy ship in ``a``'s sight (a missile lock), or None
        (a scenario ``target_hint`` in sight comes first)."""
        s = self.ships[a]
        if self.target_hint is not None:
            h = self.target_hint(a)
            if h is not None:
                return h
        best, best_d = None, math.inf
        for t_a, ts in self.ships.items():
            if t_a == a or ts.dead or ts.team == s.team or ts.submerged:
                continue                   # no lock on a submerged submarine
            d = math.hypot(ts.x - s.x, ts.y - s.y)
            if d <= s.sight(self.cfg) and d < best_d:
                best, best_d = t_a, d
        return best

    def _step_missiles(self, dt: float, events: List[dict], dealt: Dict[str, float],
                       taken: Dict[str, float], newly_dead: Set[str]) -> None:
        """Automatic interceptor launches, then missiles and interceptors fly
        in small sub-steps (so a 19 px/tick missile cannot skip a 10 px
        half-beam): a missile hits its target's hull capsule, an interceptor
        that reaches its missile kills it with probability ``intercept_p``."""
        cfg = self.cfg
        self._step_sam(events)
        # 1) VLS ships fire an interceptor at the nearest enemy missile within
        #    range that nobody chases yet (one per intercept_cooldown)
        for a, s in self.ships.items():
            if (s.dead or not (s.has_vls or s.point_defense) or not s.interceptors
                    or s.intercept_left > 0.0 or s.submerged or s.emp):
                continue
            rng_ = min(cfg.intercept_range, s.sight(cfg))
            cands = sorted(
                ((math.hypot(m.x - s.x, m.y - s.y), m.id, m) for m in self.missiles
                 if m.kind in ("missile", "nuke", "emp") and not m.chased_by
                 and self.ships[m.owner].team != s.team),
                key=lambda p: (p[0], p[1]))
            cands = [m for d, _, m in cands if d <= rng_]
            for m in cands:    # one interceptor per incoming missile (or one per cooldown)
                if cfg.interceptor_stock > 0 or s.intercept_stock > 0:
                    if s.interceptors_left <= 0:
                        break  # magazine of interceptors is empty
                    s.interceptors_left -= 1
                self._missile_id += 1
                it = Missile(self._missile_id, a, "interceptor", s.x, s.y,
                             math.atan2(m.y - s.y, m.x - s.x), cfg.interceptor_speed,
                             cfg.interceptor_turn_rate, cfg.interceptor_max_flight,
                             target_id=m.id)
                m.chased_by = it.id
                self.missiles.append(it)
                events.append({"type": "intercept_launch", "agent": a, "id": it.id,
                               "missile": m.id, "x": round(s.x, 2), "y": round(s.y, 2)})
                if cfg.intercept_cooldown > 0.0:
                    s.intercept_left = cfg.intercept_cooldown
                    break
            # SAM mode: no missile to stop -> an interceptor at the nearest
            # enemy aircraft in range that nobody chases yet
            if self.planes and s.intercept_left <= 0.0 and not (
                    (cfg.interceptor_stock > 0 or s.intercept_stock > 0)
                    and s.interceptors_left <= 0):
                prng = min(cfg.plane_sam_range, s.sight(cfg))
                best, bd = None, prng
                for p in self.planes:
                    if p.chased_by or self.ships[p.owner].team == s.team:
                        continue
                    d = math.hypot(p.x - s.x, p.y - s.y)
                    if d <= bd:
                        best, bd = p, d
                if best is not None:
                    if cfg.interceptor_stock > 0 or s.intercept_stock > 0:
                        s.interceptors_left -= 1
                    self._missile_id += 1
                    it = Missile(self._missile_id, a, "sam", s.x, s.y,
                                 math.atan2(best.y - s.y, best.x - s.x), cfg.interceptor_speed,
                                 cfg.interceptor_turn_rate, cfg.interceptor_max_flight,
                                 target_id=best.id)
                    best.chased_by = it.id
                    self.missiles.append(it)
                    events.append({"type": "sam_launch", "agent": a, "id": it.id,
                                   "plane": best.id, "x": round(s.x, 2), "y": round(s.y, 2)})
                    if cfg.intercept_cooldown > 0.0:
                        s.intercept_left = cfg.intercept_cooldown
        if not self.missiles:
            return
        # 2) fly everything in sub-steps of <= 4 px
        fastest = max(m.speed for m in self.missiles)
        n = max(1, int(math.ceil(fastest * dt / 4.0)))
        h = dt / n
        gone: Set[int] = set()
        by_id = {m.id: m for m in self.missiles}
        planes_by_id = {p.id: p for p in self.planes}
        planes_down: Set[int] = set()
        for _ in range(n):
            for m in self.missiles:
                if m.id in gone:
                    continue
                if m.kind == "emp":
                    ts = self.ships.get(m.target)
                    reason = None
                    if ts is None or ts.dead:
                        reason = "target_lost"
                    else:
                        m.steer(ts.x, ts.y, h)   # like the nuke: homes on a diving sub too
                        if _hull_dist(ts, m.x, m.y, cfg) <= ts.hull_beam + cfg.missile_hit_pad:
                            reason = "hit"
                    if reason is None and any(math.hypot(m.x - ix, m.y - iy) < ir
                                              for ix, iy, ir in cfg.islands):
                        reason = "island"
                    if reason is None and m.age >= m.max_flight - 1e-9:
                        reason = "spent"
                    if reason:                  # it pulses wherever it ends ...
                        gone.add(m.id)          # ... unless shot down (no pulse)
                        self._detonate_emp(m, m.x, m.y, reason, events)
                    continue
                if m.kind == "nuke":
                    ts = self.ships.get(m.target)
                    reason = None
                    if ts is None or ts.dead:
                        reason = "target_lost"
                    else:
                        m.steer(ts.x, ts.y, h)   # homes even on a submerged sub
                        if _hull_dist(ts, m.x, m.y, cfg) <= ts.hull_beam + cfg.missile_hit_pad:
                            reason = "hit"
                    if reason is None and any(math.hypot(m.x - ix, m.y - iy) < ir
                                              for ix, iy, ir in cfg.islands):
                        reason = "island"
                    if reason is None and m.age >= m.max_flight - 1e-9:
                        reason = "spent"
                    if reason:                  # a nuke always goes off where it ends
                        gone.add(m.id)
                        self._detonate_nuke(m, m.x, m.y, reason, events, dealt, taken,
                                            newly_dead)
                    continue
                if m.kind == "ssam":     # refit2 ship SAM (aircraft first, else a missile)
                    if m.vs == "plane":
                        tp = planes_by_id.get(m.target_id)
                        if tp is None or tp.id in planes_down:
                            gone.add(m.id)
                            continue
                        m.steer(tp.x, tp.y, h)
                        if math.hypot(tp.x - m.x, tp.y - m.y) <= cfg.sam_radius:
                            gone.add(m.id)
                            kill = self.rng.random() < m.p
                            events.append({"type": "aa_fire", "agent": m.owner, "weapon": m.wpn,
                                           "plane": tp.id, "x": round(m.x, 1),
                                           "y": round(m.y, 1), "sx": round(tp.x, 1),
                                           "sy": round(tp.y, 1), "kill": kill, "ssam": m.id})
                            if kill:
                                planes_down.add(tp.id)
                                self._plane_lost(tp, "shot", m.owner, m.wpn, events)
                            else:
                                tp.chased_by = 0
                        elif m.age >= m.max_flight - 1e-9:
                            gone.add(m.id)
                            tp.chased_by = 0
                    else:
                        tm = by_id.get(m.target_id)
                        if tm is None or tm.id in gone:
                            gone.add(m.id)
                            continue
                        m.steer(tm.x, tm.y, h)
                        if math.hypot(tm.x - m.x, tm.y - m.y) <= cfg.sam_radius:
                            gone.add(m.id)
                            ev = {"agent": m.owner, "id": m.id, "missile": tm.id,
                                  "missile_owner": tm.owner, "weapon": m.wpn,
                                  "x": round(tm.x, 2), "y": round(tm.y, 2)}
                            if self.rng.random() < m.p:
                                gone.add(tm.id)
                                events.append({"type": "intercept_kill", **ev})
                            else:
                                tm.chased_by = 0
                                events.append({"type": "intercept_miss", "reason": "miss", **ev})
                        elif m.age >= m.max_flight - 1e-9:
                            gone.add(m.id)
                            tm.chased_by = 0
                    continue
                if m.kind == "sam":      # interceptor against an aircraft
                    tp = planes_by_id.get(m.target_id)
                    if tp is None or tp.id in planes_down:
                        gone.add(m.id)
                        continue
                    m.steer(tp.x, tp.y, h)
                    if math.hypot(tp.x - m.x, tp.y - m.y) <= cfg.intercept_radius + 4.0:
                        gone.add(m.id)
                        kill = self.rng.random() < cfg.intercept_p
                        events.append({"type": "aa_fire", "agent": m.owner, "weapon": "sam",
                                       "plane": tp.id, "x": round(m.x, 1), "y": round(m.y, 1),
                                       "sx": round(tp.x, 1), "sy": round(tp.y, 1),
                                       "kill": kill})
                        if kill:
                            planes_down.add(tp.id)
                            self._plane_lost(tp, "shot", m.owner, "sam", events)
                        else:
                            tp.chased_by = 0
                    elif m.age >= m.max_flight - 1e-9:
                        gone.add(m.id)
                        tp.chased_by = 0
                    continue
                if m.kind == "missile":
                    ts = self.ships.get(m.target)
                    if ts is None or ts.dead or ts.submerged:
                        gone.add(m.id)          # (a submerged sub breaks the lock)
                        self._missile_end(m, "target_lost", events)
                        continue
                    m.steer(ts.x, ts.y, h)
                    if _hull_dist(ts, m.x, m.y, cfg) <= ts.hull_beam + cfg.missile_hit_pad:
                        gone.add(m.id)
                        events.append({"type": "missile_hit", "agent": m.owner,
                                       "on": m.target, "id": m.id,
                                       "x": round(m.x, 2), "y": round(m.y, 2)})
                        self._apply_hit(m.target, m.owner,
                                        m.damage * self.ships[m.target].heavy_armor,
                                        cfg.missile_effect, m.x, m.y, events, dealt, taken,
                                        newly_dead, det_cap=cfg.missile_det_cap,
                                        extra={"weapon": ("air_missile" if m.src == "plane"
                                                          else "missile")})
                        continue
                    reason = None
                    if any(math.hypot(m.x - ix, m.y - iy) < ir
                           for ix, iy, ir in cfg.islands):
                        reason = "island"
                    elif m.age >= m.max_flight - 1e-9:
                        reason = "spent"
                    if reason:
                        gone.add(m.id)
                        self._missile_end(m, reason, events)
                else:   # interceptor
                    tm = by_id.get(m.target_id)
                    if tm is None or tm.id in gone:
                        gone.add(m.id)
                        events.append({"type": "intercept_miss", "agent": m.owner,
                                       "id": m.id, "missile": m.target_id,
                                       "reason": "lost", "x": round(m.x, 2),
                                       "y": round(m.y, 2)})
                        continue
                    m.steer(tm.x, tm.y, h)
                    if math.hypot(tm.x - m.x, tm.y - m.y) <= cfg.intercept_radius:
                        gone.add(m.id)
                        ev = {"agent": m.owner, "id": m.id, "missile": tm.id,
                              "missile_owner": tm.owner,
                              "x": round(tm.x, 2), "y": round(tm.y, 2)}
                        p = (cfg.emp_intercept_p if tm.kind == "emp" and cfg.emp_intercept_p is not None
                             else cfg.intercept_p)
                        if self.rng.random() < p:
                            gone.add(tm.id)
                            events.append({"type": "intercept_kill", **ev})
                            if tm.kind == "nuke":   # shot down: it still goes off here
                                self._detonate_nuke(tm, tm.x, tm.y, "intercepted", events,
                                                    dealt, taken, newly_dead)
                        else:
                            tm.chased_by = 0          # free for the next interceptor
                            events.append({"type": "intercept_miss", "reason": "miss", **ev})
                    elif m.age >= m.max_flight - 1e-9:
                        gone.add(m.id)
                        tm.chased_by = 0
                        events.append({"type": "intercept_miss", "agent": m.owner,
                                       "id": m.id, "missile": tm.id, "reason": "spent",
                                       "x": round(m.x, 2), "y": round(m.y, 2)})
        # a missile whose interceptor is gone without a result is free again
        live = {m.id for m in self.missiles if m.id not in gone}
        for m in self.missiles:
            if m.chased_by and m.chased_by not in live:
                m.chased_by = 0
        for p in self.planes:
            if p.chased_by and p.chased_by not in live:
                p.chased_by = 0
        if planes_down:
            self.planes = [p for p in self.planes if p.id not in planes_down]
        self.missiles = [m for m in self.missiles if m.id not in gone]

    def _air_threat(self, s: "Ship", p: "Plane", d: float) -> bool:
        """Self-defence SAM rule: an aircraft is a threat to ``s`` if it is
        sent against it, flies at it (+-30 deg), is within cfg.sam_self_r,
        or is an AEW plane (always worth a SAM)."""
        if p.kind == "aew" or p.target == s.agent or d <= self.cfg.sam_self_r:
            return True
        return abs(_wrap(math.atan2(s.y - p.y, s.x - p.x) - p.heading)) <= 0.52

    def _step_sam(self, events: List[dict]) -> None:
        """Refit2 ship SAMs: launcher cooldowns, then every ready launcher
        fires at the most urgent unchased enemy aircraft in range (armed
        strike planes, then other planes / helicopters, then AEW; nearest
        first); with no aircraft to shoot, at an enemy anti-ship missile aimed
        at the ship (area SAM: at any ally within its range)."""
        cfg = self.cfg
        dt = cfg.dt
        for a, s in self.ships.items():
            if not s.sam_cd:
                continue
            for k in range(len(s.sam_cd)):
                left = s.sam_cd[k] - dt
                s.sam_cd[k] = left if left > 1e-6 else 0.0
            if s.dead or s.emp or s.submerged or s.sam_left <= 0:
                continue
            ready = [k for k, t in enumerate(s.sam_cd) if t <= 0.0]
            if not ready:
                continue
            reach = s.sam_range
            if s.parts["radar"] > 0.0:          # no radar: eyes only
                reach = min(reach, max(cfg.visual_range, s.telescope))
            air = []
            for p in self.planes:
                if p.chased_by or self.ships[p.owner].team == s.team:
                    continue
                d = math.hypot(p.x - s.x, p.y - s.y)
                if d > reach or (not s.sam_area and not self._air_threat(s, p, d)):
                    continue
                armed = p.kind == "strike" and p.loadout != "fighter" and (p.missiles > 0
                                                                          or p.gun > 0)
                pri = 0 if armed else (1 if p.kind in ("strike", "helo") else 2)
                air.append((pri, d, p.id, p))
            air.sort(key=lambda q: q[:3])
            queue = [("plane", q[3]) for q in air]
            if not queue:
                msl = []
                for m in self.missiles:
                    if (m.kind != "missile" or m.chased_by
                            or self.ships[m.owner].team == s.team):
                        continue
                    tgt = self.ships.get(m.target)
                    if tgt is None or tgt.team != s.team:
                        continue
                    if m.target != a and not (
                            s.sam_area and math.hypot(tgt.x - s.x, tgt.y - s.y) <= s.sam_range):
                        continue
                    d = math.hypot(m.x - s.x, m.y - s.y)
                    if d <= reach:
                        msl.append((d, m.id, m))
                msl.sort(key=lambda q: q[:2])
                queue = [("missile", q[2]) for q in msl]
            for k, (vs, tgt) in zip(ready, queue):
                if s.sam_left <= 0:
                    break
                s.sam_left -= 1
                s.sam_cd[k] = cfg.sam_cooldown
                self._missile_id += 1
                it = Missile(self._missile_id, a, "ssam", s.x, s.y,
                             math.atan2(tgt.y - s.y, tgt.x - s.x), cfg.sam_speed,
                             cfg.sam_turn_rate, s.sam_range / cfg.sam_speed + 1.5,
                             target_id=tgt.id, vs=vs,
                             p=cfg.sam_p_air if vs == "plane" else cfg.sam_p_missile,
                             wpn=s.sam_name)
                tgt.chased_by = it.id
                self.missiles.append(it)
                events.append({"type": "sam_launch", "agent": a, "id": it.id, "weapon": s.sam_name,
                               vs: tgt.id, "x": round(s.x, 2), "y": round(s.y, 2),
                               "left": s.sam_left})

    @staticmethod
    def _missile_end(m: "Missile", reason: str, events: List[dict]) -> None:
        events.append({"type": "missile_end", "agent": m.owner, "id": m.id,
                       "reason": reason, "x": round(m.x, 2), "y": round(m.y, 2)})

    def _step_fires(self, dt: float, events: List[dict], dealt: Dict[str, float],
                    taken: Dict[str, float], newly_dead: Set[str]) -> None:
        """Burning ships lose ``fire_dps`` HP per second, credited to the
        shooter who set the fire; a fire can sink a ship on its own."""
        cfg = self.cfg
        for a, s in self.ships.items():
            if s.dead or s.burn_t <= 0.0:
                continue
            dmg = min(cfg.fire_dps * min(dt, s.burn_t), s.hp)
            s.hp -= dmg
            taken[a] += dmg
            if s.burn_by in dealt:
                dealt[s.burn_by] += dmg
            s.burn_t = max(0.0, s.burn_t - dt)
            if s.hp <= 1e-9:
                s.hp = 0.0
                s.dead = True
                s.burn_t = 0.0
                newly_dead.add(a)
                events.append({"type": "sink", "agent": a, "by": s.burn_by,
                               "cause": "fire", "x": s.x, "y": s.y})
            elif s.burn_t <= 0.0:
                events.append({"type": "extinguish", "agent": a, "x": s.x, "y": s.y})

    def _step_parts(self, dt: float, events: List[dict], dealt: Dict[str, float],
                    taken: Dict[str, float], newly_dead: Set[str]) -> None:
        """Flooding drains HP (credited to the shooter); every damaged part
        counts down and is fixed when its timer runs out."""
        cfg = self.cfg
        for a, s in self.ships.items():
            if s.dead:
                continue
            if s.parts["flooding"] > 0.0:
                rate = s.flood_rate if s.flood_rate > 0.0 else cfg.flood_dps
                dmg = min(rate * min(dt, s.parts["flooding"]), s.hp)
                s.hp -= dmg
                taken[a] += dmg
                if s.flood_by in dealt:
                    dealt[s.flood_by] += dmg
                if s.hp <= 1e-9:
                    s.hp = 0.0
                    s.dead = True
                    newly_dead.add(a)
                    events.append({"type": "sink", "agent": a, "by": s.flood_by,
                                   "cause": "flooding", "x": s.x, "y": s.y})
                    continue
            for part in PARTS:
                if s.parts[part] > 0.0:
                    s.parts[part] = max(0.0, s.parts[part] - dt)
                    if part == "flooding" and s.parts[part] == 0.0:
                        s.flood_rate = 0.0
                    if s.parts[part] == 0.0:
                        events.append({"type": "part_fixed", "agent": a, "part": part,
                                       "x": s.x, "y": s.y})

    def _step_repairs(self, dt: float, events: List[dict]) -> None:
        """Damage control: after ``dc_repair_delay`` s without a hit and with
        no fire, repair ``dc_repair_rate`` HP/s up to ``dc_repair_cap``."""
        cfg = self.cfg
        for a, s in self.ships.items():
            was = s.repairing
            cap = cfg.dc_repair_cap * s.max_hp
            s.repairing = (s.damage_control and not s.dead and s.burn_t <= 0.0
                           and s.parts["flooding"] <= 0.0
                           and self.t - s.last_hit_t >= cfg.dc_repair_delay
                           and s.hp < cap)
            if s.repairing:
                s.hp = min(cap, s.hp + cfg.dc_repair_rate * dt)
            if s.repairing != was:
                events.append({"type": "repair_start" if s.repairing else "repair_stop",
                               "agent": a, "x": s.x, "y": s.y})

    def _step_heal(self, dt: float) -> None:
        """Support ships heal every other live same-team ship within
        ``heal_radius`` by ``heal_rate`` HP/s (never themselves, never above
        max HP), paid from their cargo; an emptier hold makes them faster."""
        for s in self.ships.values():
            s.healed = 0.0
            if s.dead or s.heal_rate <= 0.0 or s.cargo <= 0.0:
                continue
            for o in self.ships.values():
                if (o is s or o.dead or o.team != s.team or o.hp >= o.max_hp
                        or math.hypot(o.x - s.x, o.y - s.y) > s.heal_radius):
                    continue
                amount = min(s.heal_rate * dt, o.max_hp - o.hp, s.cargo)
                o.hp += amount
                s.cargo -= amount
                s.healed += amount
                if s.cargo <= 0.0:
                    s.cargo = 0.0
                    break
            s.update_cargo_speed()

    def _step_ships(self, dt: float) -> None:
        cfg = self.cfg
        for s in self.ships.values():
            if s.dead:
                continue
            thrust = s.thrust_now()
            if s.sail:              # sails: the wind sets the speed (backing sails: 1/3)
                thrust *= sail_factor(cfg, s.heading, self.wind)
            if s.throttle_in == 2:
                force = thrust
            elif s.throttle_in == 0:
                force = -thrust * (0.33 if s.sail else 1.0)
            else:
                force = 0.0
            s.vx += (force * math.cos(s.heading) - cfg.drag * s.vx) * dt
            s.vy += (force * math.sin(s.heading) - cfg.drag * s.vy) * dt
            s.x += s.vx * dt
            s.y += s.vy * dt
            r = cfg.ship_radius
            # rectangular bounds
            if s.x < r:
                s.x = r
                if s.vx < 0.0:
                    s.vx = 0.0
            if s.x > cfg.map_size - r:
                s.x = cfg.map_size - r
                if s.vx > 0.0:
                    s.vx = 0.0
            if s.y < r:
                s.y = r
                if s.vy < 0.0:
                    s.vy = 0.0
            if s.y > cfg.map_size - r:
                s.y = cfg.map_size - r
                if s.vy > 0.0:
                    s.vy = 0.0
            # circular islands
            for ix, iy, ir in cfg.islands:
                dx, dy = s.x - ix, s.y - iy
                d = math.hypot(dx, dy)
                min_d = ir + r
                if 0.0 < d < min_d:
                    nx, ny = dx / d, dy / d
                    s.x = ix + nx * min_d
                    s.y = iy + ny * min_d
                    vn = s.vx * nx + s.vy * ny
                    if vn < 0.0:
                        s.vx -= vn * nx
                        s.vy -= vn * ny
        self._collide_ships()

    def _collide_ships(self) -> None:
        """Hulls can't overlap: push apart equally and cancel the closing speed
        (equal-mass inelastic contact, no damage). A submerged submarine is
        below the keel: no contact (a destroyer can run right over it)."""
        cfg = self.cfg
        live = [s for s in self.ships.values() if not s.dead]
        for i in range(len(live)):
            for j in range(i + 1, len(live)):
                a, b = live[i], live[j]
                if a.submerged or b.submerged:
                    continue           # a submerged sub passes under a surface ship
                dx, dy = b.x - a.x, b.y - a.y
                d = math.hypot(dx, dy)
                min_d = 2.0 * cfg.ship_radius
                if d >= min_d:
                    continue
                if d < 1e-9:   # exactly stacked: separate along x deterministically
                    nx, ny, d = 1.0, 0.0, 0.0
                else:
                    nx, ny = dx / d, dy / d
                push = (min_d - d) / 2.0
                a.x -= nx * push
                a.y -= ny * push
                b.x += nx * push
                b.y += ny * push
                for s_ in (a, b):
                    s_.x = min(max(s_.x, cfg.ship_radius), cfg.map_size - cfg.ship_radius)
                    s_.y = min(max(s_.y, cfg.ship_radius), cfg.map_size - cfg.ship_radius)
                closing = (a.vx - b.vx) * nx + (a.vy - b.vy) * ny
                if closing > 0.0:
                    a.vx -= closing / 2.0 * nx
                    a.vy -= closing / 2.0 * ny
                    b.vx += closing / 2.0 * nx
                    b.vy += closing / 2.0 * ny


def _hull_dist(s: "Ship", x: float, y: float, cfg: MatchConfig) -> float:
    """Distance from (x, y) to the ship's centre line (bow-stern segment)."""
    ch, sh = math.cos(s.heading), math.sin(s.heading)
    t = (x - s.x) * ch + (y - s.y) * sh
    t = min(max(t, -s.hull_half_len), s.hull_half_len)
    return math.hypot(x - (s.x + ch * t), y - (s.y + sh * t))


def _seg_entry(px: float, py: float, r: float, ax: float, ay: float, bx: float, by: float
               ) -> Optional[Tuple[float, float]]:
    """The first point of segment (ax, ay)-(bx, by) within ``r`` of (px, py)
    (``a`` itself if it is already inside), or None if it never comes that close."""
    fx, fy = ax - px, ay - py
    if fx * fx + fy * fy <= r * r:
        return ax, ay
    dx, dy = bx - ax, by - ay
    A = dx * dx + dy * dy
    if A <= 1e-12:
        return None
    B = 2.0 * (fx * dx + fy * dy)
    C = fx * fx + fy * fy - r * r
    disc = B * B - 4.0 * A * C
    if disc < 0.0:
        return None
    t = (-B - math.sqrt(disc)) / (2.0 * A)
    if not 0.0 <= t <= 1.0:
        return None
    return ax + t * dx, ay + t * dy


def _norm_action(act) -> Tuple[int, int, int, int, int, int, int]:
    """Coerce a raw action (array-like of 7 ints; older 5- / 6-int actions
    mean "no torpedo" / "no missile") into the legal 7-tuple."""
    if act is None:
        return HOLD_ACTION
    v = [int(x) for x in act]
    launch = v[5] if len(v) > 5 else 0
    msl = v[6] if len(v) > 6 else 0
    return (min(max(v[0], 0), 2), min(max(v[1], 0), 2), min(max(v[2], 0), 2),
            min(max(v[3], 0), RANGE_LEVELS - 1), min(max(v[4], 0), 1),
            min(max(launch, 0), 1), min(max(msl, 0), len(SALVO_OPTIONS)))
