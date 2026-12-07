"""PettingZoo parallel (multi-agent) environment: 1v1 top-down naval combat.

- One ``reset(seed=...)`` = one match; the fixed seed drives the single RNG
  used for loadout draws and every shell-spread draw, so an identical
  seed + identical action stream reproduces the match exactly.
- Partially observable: enemy ships enter the observation only while
  inside sight (radar range, or the visual range for ships without radar).
- Ship classes (``naval/ships.py``): ``reset(options={"classes": {...}})``
  picks each agent's hull; default = the patrol boat for both.
- Every match (with ``record_replays=True``) is saved as a JSON replay,
  playable in ``viewer/replay_viewer.py``.

Action layout — ``MultiDiscrete([3, 3, 3, 5, 2, 2, 2])``::

    0  throttle    0=decel/brake, 1=hold, 2=accelerate (force along bow)
    1  turn        0=turn left (CCW), 1=hold, 2=turn right (CW) (bow)
    2  turret      0=turn left (CCW), 1=hold, 2=turn right (CW) (turret at loadout rate)
    3  range_level 0..4  aimed impact distance = factor[level] x ship max range
    4  fire        0=hold, 1=fire (fires if reload cooldown is complete)
    5  launch      0=hold, 1=launch one torpedo along the turret bearing from
                   the closest loaded tube within +-35 deg (classes without
                   tubes ignore it; old 5-int actions mean "no launch")
    6  missile     0=hold, 1=launch one anti-ship missile from the VLS at the
                   nearest enemy in sight (needs a lock and a ready VLS;
                   classes without VLS ignore it; old 6-int actions = hold)

猫猫号 (submarine, no gun) reuses two inputs: ``fire`` = 1 means "be
submerged" (dive / surface takes cfg.dive_time) and ``range_level`` = 4 is the
nuclear key (surfaced + locked: starts the 15 s launch preparation). The turret
is its periscope / torpedo bearing; ``missile`` options 1..7 fire 1, 2, 4, 8,
16, 32 or 40 small missiles (capped at its 40 cells), only while surfaced.

柯基号 (destroyer, anti-submarine) has no VLS; its ``missile`` input drives the
ASW kit instead: 1 = active sonar ping, 2 = drop a depth charge off the
stern, 3 = fire an ASW rocket pattern along the turret bearing to
rocket_range x the range-level factor; 4..7 hold.

World coordinates are y-up (the viewer flips to screen y-down), so a
positive heading change is counter-clockwise = a left turn.

Observation layout — ``Box(shape=(140,), dtype=float32)``, see ``OBS_DOC``.
New fields are only ever appended at the end, so ``train_ppo.py --init`` can
pad an older checkpoint's first layer with zero weights.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from gymnasium.spaces import Box, MultiDiscrete

try:  # pettingzoo >= 1.26 renamed the parallel base class
    from pettingzoo import ParallelEnv
except ImportError:  # older pettingzoo (1.2.x)
    from pettingzoo import AParallelEnv as ParallelEnv

from .config import (FLIGHT_NORM, MAX_ENEMY_MISSILES, MAX_ENEMY_TORPS, MAX_OWN_MISSILES,
                     MAX_OWN_TORPS, MAX_SHELL_SLOTS, PART_DURATION, PARTS, RANGE_LEVELS,
                     MatchConfig, VEL_NORM, SALVO_OPTIONS, TORPEDO_OBS_NORM)
from .loadout import Loadout
from .ships import get_class
from .world import HOLD_ACTION, World

# --------------------------------------------------------------------------
# action / observation layout
# --------------------------------------------------------------------------
ACTION_SHAPE: Tuple[int, ...] = (3, 3, 3, RANGE_LEVELS, 2, 2, 1 + len(SALVO_OPTIONS))

_DIM_SELF = 8
_DIM_TURRET = 4
_DIM_ENEMY = 11
_DIM_SHELL = 5
_DIM_PARTS = len(PARTS)
_DIM_TORP_OWN = 3
_DIM_ETORP = 4
_DIM_OTORP = 2
_DIM_VLS = 2
_DIM_EMSL = 4
_DIM_OMSL = 2
OBS_DIM_V1 = (_DIM_SELF + _DIM_TURRET + _DIM_ENEMY
              + 2 * MAX_SHELL_SLOTS * _DIM_SHELL + _DIM_PARTS)  # = 88 (before torpedoes)
OBS_DIM_V2 = (OBS_DIM_V1 + _DIM_TORP_OWN + MAX_ENEMY_TORPS * _DIM_ETORP
              + MAX_OWN_TORPS * _DIM_OTORP)  # = 107 (before missiles)
OBS_DIM_V3 = (OBS_DIM_V2 + _DIM_VLS + MAX_ENEMY_MISSILES * _DIM_EMSL
              + MAX_OWN_MISSILES * _DIM_OMSL)  # = 125 (before submarines)
_DIM_SUB = 8
OBS_DIM_V4 = OBS_DIM_V3 + _DIM_SUB   # = 133 (before anti-submarine warfare)
_DIM_ASW = 7
OBS_DIM = OBS_DIM_V4 + _DIM_ASW   # = 140

OBS_DOC = """\
index  dim  meaning (normalized, float32)
 0:1    self position (x, y) / map_size                          [0, 1]
 2:3    self velocity (vx, vy) / VEL_NORM
 4:5    sin / cos of own bow heading
 6      hull HP fraction (0..1)
 7      reload-ready fraction (0..1)
 8:9    sin / cos of (turret heading - bow heading)
10      selected range level / (RANGE_LEVELS - 1)                 [0, 1]
11      own (class gun) max range / radar_range
12      enemy detected flag (in own sight: radar or visual)       [0, 1]
13:14   enemy relative position (dx, dy) / radar_range (0 if undetected;
        a satellite ship sees the whole map, so up to ~2.2)
15:16   enemy relative velocity (enemy v - own v) / VEL_NORM
17:18   sin / cos of enemy bow heading
19:20   sin / cos of (enemy bearing - turret heading)   aim helper: 0 / 1 = on target
21      enemy distance / radar_range                     (> 1 only with a satellite)
22      (enemy distance - selected aim distance) / radar_range   aim helper: 0 = on range
23:52   up to MAX_SHELL_SLOTS OWN shells in flight, 5 dims each
53:82   up to MAX_SHELL_SLOTS ENEMY shells currently within radar, 5 dims each
        shell slot: current position (dx, dy) / radar_range,
                    impact point (dx, dy) / radar_range,
                    time to impact / FLIGHT_NORM            (slots zero-padded,
                    nearest-to-impact first)
83:87   own damaged parts: engine, rudder, turret, radar, flooding,
        time until fixed / full repair time                       [0, 1]
88      fraction of own torpedo tubes loaded (0 without tubes)    [0, 1]
89      cos(angle between turret bearing and the closest LOADED tube)
        (-1 if none is loaded, 0 without tubes); launch works at >= cos 35 deg
90      seconds until the next tube is loaded / torpedo_reload_s  [0, 1]
91:102  up to MAX_ENEMY_TORPS (3) detected enemy torpedoes: within
        max(TORPEDO_DETECT (100 px, eyes), own sonar_range (cruiser 300 px)),
        nearest first, 4 dims each: (dx, dy) / TORPEDO_OBS_NORM (300 px),
        relative velocity (torpedo v - own v) / torpedo_speed     (zero-padded)
103:106 up to MAX_OWN_TORPS (2) own torpedoes in the water (newest first),
        (dx, dy) / radar_range                                    (zero-padded)
107     seconds until the VLS can launch again / (8 x vls_per_missile), clipped to 1
        (0 = ready; 1 without a VLS)                              [0, 1]
108     missile lock available: has a VLS and an enemy is in sight [0, 1]
109:120 up to MAX_ENEMY_MISSILES (3) enemy missiles within own sight (radar /
        visual / satellite; interceptors not included), nearest first,
        4 dims each: (dx, dy) / radar_range, velocity (vx, vy) / missile_speed
                                                                  (zero-padded)
121:124 up to MAX_OWN_MISSILES (2) own missiles in flight (newest first),
        (dx, dy) / radar_range                                    (zero-padded)
125     own submarine submerged (1 = under water; 0 surfaced or switching)
126     own dive / surface switch time left / dive_time            [0, 1]
127     detected enemy is a submerged submarine (seen by sonar)    [0, 1]
128     nuclear alert: an enemy nuke is being prepared or in flight (map-wide) [0, 1]
129:130 that threat's position (dx, dy) / radar_range: the launcher while it
        prepares, the nuke once it flies                           (0 without one)
131     own nuclear missiles left (0 / 1)                          [0, 1]
132     own nuke launch preparation time left / nuke_prep          [0, 1]
133     own ASW ping cooldown left / ping_cooldown (0 = ready; 1 for
        classes without the ASW kit)                               [0, 1]
134     own active ping still revealing submarines (ping time left / reveal) [0, 1]
135     own depth-charge cooldown left / dc_cooldown (1 without the kit) [0, 1]
136     own ASW rocket cooldown left / rocket_cooldown (1 without the kit) [0, 1]
137     ping alert: an enemy's active sonar ping was heard (time left / reveal) [0, 1]
138:139 that pinger's position at the ping (dx, dy) / radar_range (0 without one)
"""

OBS_LOW = np.full(OBS_DIM, -3.0, dtype=np.float32)
OBS_HIGH = np.full(OBS_DIM, 3.0, dtype=np.float32)
OBS_LOW[0:2] = 0.0
OBS_HIGH[0:2] = 1.0
OBS_LOW[6:8] = 0.0
OBS_HIGH[6:8] = 1.0
OBS_LOW[8:10] = -1.0
OBS_HIGH[8:10] = 1.0
OBS_LOW[10] = 0.0
OBS_HIGH[10] = 1.0
OBS_LOW[11] = 0.0
OBS_LOW[12] = 0.0
OBS_HIGH[12] = 1.0
OBS_LOW[13:15] = -3.0          # a satellite ship sees farther than radar_range
OBS_HIGH[13:15] = 3.0
OBS_LOW[17:21] = -1.0
OBS_HIGH[17:21] = 1.0
OBS_LOW[21] = 0.0
OBS_HIGH[21] = 3.5
_SHELL_BASE = _DIM_SELF + _DIM_TURRET + _DIM_ENEMY
for _k in range(2 * MAX_SHELL_SLOTS):
    _b = _SHELL_BASE + _DIM_SHELL * _k
    OBS_LOW[_b + 4] = 0.0
    OBS_HIGH[_b + 4] = 1.0
_PARTS_BASE = _SHELL_BASE + 2 * MAX_SHELL_SLOTS * _DIM_SHELL
OBS_LOW[_PARTS_BASE:_PARTS_BASE + _DIM_PARTS] = 0.0
OBS_HIGH[_PARTS_BASE:_PARTS_BASE + _DIM_PARTS] = 1.0
_TORP_BASE = OBS_DIM_V1                                    # 88: own tube state
_ETORP_BASE = _TORP_BASE + _DIM_TORP_OWN                   # 91: enemy torpedoes
_OTORP_BASE = _ETORP_BASE + MAX_ENEMY_TORPS * _DIM_ETORP   # 103: own torpedoes
OBS_LOW[_TORP_BASE] = 0.0
OBS_HIGH[_TORP_BASE] = 1.0
OBS_LOW[_TORP_BASE + 1] = -1.0
OBS_HIGH[_TORP_BASE + 1] = 1.0
OBS_LOW[_TORP_BASE + 2] = 0.0
OBS_HIGH[_TORP_BASE + 2] = 1.0
OBS_LOW[_ETORP_BASE:_OTORP_BASE] = -3.0
OBS_HIGH[_ETORP_BASE:_OTORP_BASE] = 3.0
_VLS_BASE = OBS_DIM_V2                                     # 107: own VLS state
_EMSL_BASE = _VLS_BASE + _DIM_VLS                          # 109: enemy missiles
_OMSL_BASE = _EMSL_BASE + MAX_ENEMY_MISSILES * _DIM_EMSL   # 121: own missiles
OBS_LOW[_VLS_BASE:_EMSL_BASE] = 0.0
OBS_HIGH[_VLS_BASE:_EMSL_BASE] = 1.0
_SUB_BASE = OBS_DIM_V3                                     # 125: submarine / nuke
OBS_LOW[_SUB_BASE:_SUB_BASE + 4] = 0.0
OBS_HIGH[_SUB_BASE:_SUB_BASE + 4] = 1.0
OBS_LOW[_SUB_BASE + 6:_SUB_BASE + 8] = 0.0
OBS_HIGH[_SUB_BASE + 6:_SUB_BASE + 8] = 1.0
_ASW_BASE = OBS_DIM_V4                                     # 133: anti-submarine
OBS_LOW[_ASW_BASE:_ASW_BASE + 5] = 0.0
OBS_HIGH[_ASW_BASE:_ASW_BASE + 5] = 1.0


def _mirror_obs(o: np.ndarray) -> np.ndarray:
    """Reflect an observation across the vertical map axis (x -> -x)."""
    o = o.copy()
    o[0] = 1.0 - o[0]                 # x position
    for i in (2, 5, 8, 13, 15, 18, 19):
        o[i] = -o[i]                  # vx, cos(heading), sin(turret rel), enemy dx,
                                      # enemy rel vx, cos(enemy heading), sin(aim)
    for k in range(2 * MAX_SHELL_SLOTS):
        b = _SHELL_BASE + _DIM_SHELL * k
        o[b] = -o[b]                  # shell dx
        o[b + 2] = -o[b + 2]          # impact dx
    for k in range(MAX_ENEMY_TORPS):
        b = _ETORP_BASE + _DIM_ETORP * k
        o[b] = -o[b]                  # enemy torpedo dx
        o[b + 2] = -o[b + 2]          # enemy torpedo relative vx
    for k in range(MAX_OWN_TORPS):
        b = _OTORP_BASE + _DIM_OTORP * k
        o[b] = -o[b]                  # own torpedo dx
    for k in range(MAX_ENEMY_MISSILES):
        b = _EMSL_BASE + _DIM_EMSL * k
        o[b] = -o[b]                  # enemy missile dx
        o[b + 2] = -o[b + 2]          # enemy missile vx
    for k in range(MAX_OWN_MISSILES):
        b = _OMSL_BASE + _DIM_OMSL * k
        o[b] = -o[b]                  # own missile dx
    o[_SUB_BASE + 4] = -o[_SUB_BASE + 4]   # nuclear threat dx
    o[_ASW_BASE + 5] = -o[_ASW_BASE + 5]   # heard ping dx
    return o


class NavalParallelEnv(ParallelEnv):
    """1v1 naval combat with loadouts, turrets, radar and JSON replays."""

    metadata = {"name": "naval_1v1", "is_parallel": True}

    def __init__(self, cfg: Optional[MatchConfig] = None,
                 record_replays: bool = True,
                 replays_dir: str = "replays"):
        super().__init__()
        self.cfg = cfg or MatchConfig()
        self._record = record_replays
        self._replays_dir = Path(replays_dir)
        # PettingZoo parallel API attributes
        self.possible_agents = ["ship_0", "ship_1"]
        self.agents: List[str] = []
        self.observation_spaces = {
            a: Box(OBS_LOW, OBS_HIGH, dtype=np.float32)
            for a in self.possible_agents
        }
        self.action_spaces = {
            a: MultiDiscrete(ACTION_SHAPE) for a in self.possible_agents
        }
        self.rng: Optional[np.random.Generator] = None
        self._world: Optional[World] = None
        self._loadouts: Dict[str, Optional[Loadout]] = {}
        self._classes: Dict[str, str] = {}
        self._teams: Dict[str, int] = {}
        self._obs_cache: Dict[str, np.ndarray] = {}
        self._mirror: Dict[str, bool] = {}
        self._replay: Optional[dict] = None
        self._last_replay_path: Optional[str] = None
        self._match_seed: int = 0
        self._step_count: int = 0

    # ------------------------- PettingZoo parallel API ----------------------
    def observation_space(self, agent: str) -> Box:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> MultiDiscrete:
        return self.action_spaces[agent]

    def state_space(self) -> Box:
        """Global-state space (both agents' observations concatenated)."""
        return Box(np.concatenate([OBS_LOW, OBS_LOW]),
                   np.concatenate([OBS_HIGH, OBS_HIGH]),
                   dtype=np.float32)

    def state(self) -> np.ndarray:
        if not self._obs_cache:
            raise RuntimeError("call reset() before state()")
        return np.concatenate([self._obs_cache[a] for a in self.possible_agents])

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None,
              return_options=None):
        """Start a match. ``options``:

        * ``'loadouts': {agent: {5 points...}}`` pins patrol-boat loadouts;
          otherwise random valid loadouts are drawn from the match RNG;
        * ``'classes': {agent: 'patrol' | 'supply' | ...}`` (default patrol);
          classes without a loadout ignore (and draw no) loadout;
        * ``'teams': {agent: int}`` (default ship_0 -> 0, ship_1 -> 1);
        * ``'names': {agent: str}`` display names for the replay;
        * ``'swap_sides': True`` spawns ship_0 in the east and ship_1 in the
          west (training alternates this so one policy learns both sides);
        * ``'submerged': {agent: bool}`` starts those submarines submerged
          (default: ``cfg.sub_start_submerged`` for every submarine)."""
        if seed is None:
            seed = int(np.random.default_rng().integers(0, 2**31))
        self._match_seed = int(seed)
        self.rng = np.random.default_rng(self._match_seed)
        cfg = self.cfg
        options = options or {}
        spec = options.get("loadouts") or {}
        cls_spec = options.get("classes") or {}
        self._classes = {a: get_class(cls_spec.get(a)).name for a in self.possible_agents}
        team_spec = options.get("teams") or {}
        self._teams = {a: int(team_spec.get(a, i))
                       for i, a in enumerate(self.possible_agents)}
        self._loadouts = {}
        for a in self.possible_agents:
            if not get_class(self._classes[a]).uses_loadout:
                self._loadouts[a] = None
            elif a in spec:
                self._loadouts[a] = Loadout.validate(**spec[a])
            else:
                self._loadouts[a] = Loadout.random(self.rng)
        self._names = dict(options.get("names") or {})
        sp = cfg.spawns()
        if options.get("swap_sides"):
            sp = {"ship_0": sp["ship_1"], "ship_1": sp["ship_0"]}
        self._spawns = sp
        # a ship that starts on the east side sees a left-right mirrored world
        # (and its turn / turret inputs are mirrored back), so both sides look
        # like "start west, enemy to the east" to the policy
        self._mirror = {a: sp[a][0][0] > cfg.map_size / 2.0 for a in self.possible_agents}
        self._world = World(cfg, self._loadouts, self.rng, sp,
                            classes=self._classes, teams=self._teams)
        sub_spec = options.get("submerged") or {}
        for a, s in self._world.ships.items():
            if s.submarine and bool(sub_spec.get(a, cfg.sub_start_submerged)):
                s.submerged = True
        self._step_count = 0
        self._last_replay_path = None
        self.agents = list(self.possible_agents)
        self._obs_cache = {a: self._observe(a) for a in self.possible_agents}
        info = {a: self._info_base(a) for a in self.possible_agents}
        self._replay = self._new_replay() if self._record else None
        return self._obs_cache, info

    def step(self, actions: Dict[str, np.ndarray]):
        """Apply ``actions`` for ``cfg.action_repeat`` ticks (default 1) and
        return the summed rewards; stops early when the match ends.
        ``actions``: agent -> 7-int action (missing agents hold position).
        Firing is attempted on every repeated tick (only fires when loaded)."""
        total = {a: 0.0 for a in self.possible_agents}
        for _ in range(max(1, int(self.cfg.action_repeat))):
            obs, rew, terms, truns, info = self._tick(actions)
            for a in total:
                total[a] += rew[a]
            if terms[self.possible_agents[0]]:
                break
        return obs, total, terms, truns, info

    def _tick(self, actions: Dict[str, np.ndarray]):
        """Advance exactly one simulation tick."""
        if self._world is None:
            raise RuntimeError("call reset() before step()")
        hold = np.array(HOLD_ACTION, dtype=np.int64)
        acts = {
            a: (np.asarray(actions.get(a), dtype=np.int64)
                if actions.get(a) is not None else hold)
            for a in self.possible_agents
        }
        pot_before = {a: self._approach_potential(a) for a in self.possible_agents}
        seen_before = {a: self._enemy_in_sight(a) for a in self.possible_agents}
        for a in self.possible_agents:
            if self._mirror.get(a):
                m = acts[a].copy()
                m[1] = 2 - m[1]     # turn left <-> right
                m[2] = 2 - m[2]     # turret left <-> right
                acts[a] = m
        res = self._world.step(acts)
        cfg = self.cfg
        rewards: Dict[str, float] = {}
        for a in self.possible_agents:
            if cfg.shaping:
                if cfg.shaping_norm == "hp":
                    me = self._world.ships[a]
                    foes = [s for k, s in self._world.ships.items()
                            if k != a and s.team != me.team]
                    foe_hp = max(1.0, max((s.max_hp for s in foes), default=1.0))
                    rewards[a] = cfg.shaping_hp_scale * (
                        res["damage_dealt"][a] / foe_hp
                        - res["damage_taken"][a] / max(1.0, me.max_hp))
                else:
                    rewards[a] = cfg.hit_reward_per_damage * (
                        res["damage_dealt"][a] - res["damage_taken"][a]
                    )
                for ev in res["events"]:
                    md = ev.get("miss_dist")
                    if (ev["type"] == "miss" and ev["agent"] == a and md is not None
                            and md < cfg.near_miss_radius
                            and "battery" not in ev):    # not the automatic 副炮
                        rewards[a] += cfg.near_miss_reward * (1.0 - md / cfg.near_miss_radius)
                if cfg.aim_reward:
                    rewards[a] += cfg.aim_reward * self._aim_quality(a)
                if cfg.blind_fire_penalty and not seen_before[a]:
                    evs = res["events"]
                    if any(ev["type"] == "fire" and ev["agent"] == a
                           and "battery" not in ev for ev in evs):
                        rewards[a] -= cfg.blind_fire_penalty   # one per salvo ...
                    rewards[a] -= cfg.blind_fire_penalty * sum(   # ... and per torpedo
                        ev["type"] in ("torpedo_launch", "missile_launch")   # / missile
                        and ev["agent"] == a for ev in evs)
                if cfg.torpedo_cost or cfg.missile_cost:   # per-launch cost: no spamming
                    for ev in res["events"]:
                        if ev.get("agent") != a:
                            continue
                        if ev["type"] == "torpedo_launch":
                            rewards[a] -= cfg.torpedo_cost
                        elif ev["type"] == "missile_launch":
                            rewards[a] -= cfg.missile_cost
                if cfg.approach_reward:
                    rewards[a] += cfg.approach_reward * (
                        self._approach_potential(a) - pot_before[a])
            else:
                rewards[a] = 0.0
        self._step_count += 1
        timed_out = self._world.t >= cfg.timeout_s - 1e-9
        ended = bool(res["newly_dead"]) or timed_out
        if ended:
            winner, reason = self._decide_winner()
            self._result = {
                "winner": winner,
                "reason": reason,
                "steps": self._step_count,
                "final_hp": {a: float(self._world.ships[a].hp)
                             for a in self.possible_agents},
            }
            for a in self.possible_agents:
                if winner is None:
                    if reason == "draw_timeout" and cfg.shaping:
                        rewards[a] -= cfg.draw_penalty   # both lose a bit on a timeout
                    continue
                rewards[a] += cfg.reward_win if a == winner else cfg.reward_lose
        obs = {a: self._observe(a) for a in self.possible_agents}
        self._obs_cache = obs
        info = {a: self._info_base(a) for a in self.possible_agents}
        self._record_tick(res["events"])
        if ended:
            self._result["rewards"] = {a: float(rewards[a]) for a in rewards}
            for a in self.possible_agents:
                info[a]["winner"] = self._result["winner"]
                info[a]["reason"] = self._result["reason"]
                info[a]["steps"] = self._step_count
                info[a]["terminal_reward"] = float(rewards[a])
            if self._record:
                self._save_replay()
            self.agents = []
        terms = {a: ended for a in self.possible_agents}
        truns = {a: False for a in self.possible_agents}
        return obs, rewards, terms, truns, info

    @property
    def last_replay_path(self) -> Optional[str]:
        return self._last_replay_path

    # ------------------------- internals ------------------------------------
    def _decide_winner(self):
        """Single rule: a sink wins; on timeout it is a draw (or, with
        ``timeout_hp_win``, the higher remaining-HP ratio wins)."""
        ships = self._world.ships
        dead = {a for a, s in ships.items() if s.dead}
        if len(dead) == len(ships):
            return None, "draw_sunk"
        if len(dead) == 1:
            return next(a for a in ships if a not in dead), "sink"
        if not self.cfg.timeout_hp_win:
            return None, "draw_timeout"   # only a sink wins
        ratios = {a: ships[a].hp / ships[a].max_hp for a in ships}
        best, worst = max(ratios, key=ratios.get), min(ratios, key=ratios.get)
        if ratios[best] - ratios[worst] < 1e-9:
            return None, "draw_timeout"
        return best, "timeout"

    def _enemy_in_sight(self, a: str) -> bool:
        w = self._world
        enemy = next(k for k in w.ships if k != a)
        return w.can_see(a, enemy)

    def _approach_potential(self, a: str) -> float:
        """Potential for approach shaping: -(px beyond engage_dist) / 100.
        Flat inside ``engage_dist``, so it rewards finding / closing in on the
        enemy (even outside radar) but not ramming. Being a potential
        difference, it sums to (final - initial) and cannot be farmed."""
        w = self._world
        s = w.ships[a]
        e = next(t for k, t in w.ships.items() if k != a)
        d = math.hypot(e.x - s.x, e.y - s.y)
        return -max(0.0, d - self.cfg.engage_dist) / 100.0

    def _aim_quality(self, a: str) -> float:
        """0..1: how well ``a``'s turret bearing and range level match the
        enemy right now (0 if the enemy is dead or outside radar)."""
        w = self._world
        s = w.ships[a]
        e = next(t for k, t in w.ships.items() if k != a)
        if s.dead or e.dead:
            return 0.0
        d = math.hypot(e.x - s.x, e.y - s.y)
        if not w.can_see(a, next(k for k in w.ships if k != a)):
            return 0.0
        bearing = math.atan2(e.y - s.y, e.x - s.x)
        c = max(0.0, math.cos(bearing - s.turret)) ** 8      # sharp: ~0.5 at 24 deg
        r = max(0.0, 1.0 - abs(d - s.shell_ranges[s.range_level]) / 150.0)
        return c * r

    def _observe(self, a: str) -> np.ndarray:
        w = self._world
        s = w.ships[a]
        cfg = self.cfg
        o = np.zeros(OBS_DIM, dtype=np.float32)
        o[0] = s.x / cfg.map_size
        o[1] = s.y / cfg.map_size
        o[2] = s.vx / VEL_NORM
        o[3] = s.vy / VEL_NORM
        o[4] = math.sin(s.heading)
        o[5] = math.cos(s.heading)
        o[6] = max(s.hp, 0.0) / s.max_hp
        o[7] = 0.0 if s.dead else min(1.0, s.reload_t / s.reload_time)
        o[8] = math.sin(s.turret - s.heading)
        o[9] = math.cos(s.turret - s.heading)
        o[10] = s.range_level / (len(s.shell_ranges) - 1)
        o[11] = s.max_range / cfg.radar_range
        enemy = next(b for b in w.ships if b != a)
        e = w.ships[enemy]
        d = math.hypot(e.x - s.x, e.y - s.y)
        detected = w.can_see(a, enemy)
        o[12] = 1.0 if detected else 0.0
        if detected:
            o[13] = (e.x - s.x) / cfg.radar_range
            o[14] = (e.y - s.y) / cfg.radar_range
            o[15] = (e.vx - s.vx) / VEL_NORM
            o[16] = (e.vy - s.vy) / VEL_NORM
            o[17] = math.sin(e.heading)
            o[18] = math.cos(e.heading)
            bearing = math.atan2(e.y - s.y, e.x - s.x)
            o[19] = math.sin(bearing - s.turret)
            o[20] = math.cos(bearing - s.turret)
            o[21] = d / cfg.radar_range
            o[22] = (d - s.shell_ranges[s.range_level]) / cfg.radar_range
        R = cfg.radar_range
        mine = sorted((sh for sh in w.shells if sh.owner == a), key=lambda sh: sh.t_left)
        theirs = sorted((sh for sh in w.shells if sh.owner != a
                         and math.hypot(sh.x - s.x, sh.y - s.y) <= s.sight(cfg)),
                        key=lambda sh: sh.t_left)
        for k, group in enumerate((mine, theirs)):
            for i, sh in enumerate(group[:MAX_SHELL_SLOTS]):
                b = _SHELL_BASE + _DIM_SHELL * (k * MAX_SHELL_SLOTS + i)
                o[b] = (sh.x - s.x) / R
                o[b + 1] = (sh.y - s.y) / R
                o[b + 2] = (sh.tx - s.x) / R
                o[b + 3] = (sh.ty - s.y) / R
                o[b + 4] = min(1.0, sh.t_left / FLIGHT_NORM)
        for k, part in enumerate(PARTS):
            o[_PARTS_BASE + k] = s.parts[part] / PART_DURATION[part]
        # torpedoes: own tubes, enemy torpedoes close by, own torpedoes running
        if s.torpedo_tubes:
            n = len(s.tube_left)
            o[_TORP_BASE] = sum(t <= 0.0 for t in s.tube_left) / n
            k, off = s.best_tube(cfg)
            o[_TORP_BASE + 1] = math.cos(off) if k >= 0 else -1.0
            o[_TORP_BASE + 2] = min(s.tube_left) / cfg.torpedo_reload_s
        tsp = max(cfg.torpedo_speed, 1e-6)
        near = sorted(((math.hypot(tp.x - s.x, tp.y - s.y), tp) for tp in w.torpedoes
                       if tp.owner != a), key=lambda p: (p[0], p[1].id))
        detect = s.torpedo_detect(cfg)          # eyes or sonar
        near = [tp for d_, tp in near if d_ <= detect][:MAX_ENEMY_TORPS]
        for i, tp in enumerate(near):
            b = _ETORP_BASE + _DIM_ETORP * i
            o[b] = (tp.x - s.x) / TORPEDO_OBS_NORM
            o[b + 1] = (tp.y - s.y) / TORPEDO_OBS_NORM
            o[b + 2] = (tp.vx - s.vx) / tsp
            o[b + 3] = (tp.vy - s.vy) / tsp
        own = sorted((tp for tp in w.torpedoes if tp.owner == a), key=lambda tp: -tp.id)
        for i, tp in enumerate(own[:MAX_OWN_TORPS]):
            b = _OTORP_BASE + _DIM_OTORP * i
            o[b] = (tp.x - s.x) / R
            o[b + 1] = (tp.y - s.y) / R
        # missiles: own VLS, enemy missiles in sight (seen like ships), own missiles
        if s.has_vls:
            o[_VLS_BASE] = min(1.0, s.vls_left / max(8.0 * cfg.vls_per_missile, 1e-6))
            lk = None if s.dead else w.lock_target(a)
            o[_VLS_BASE + 1] = 1.0 if (lk is not None and not w._too_close(a, lk)) else 0.0
        else:
            o[_VLS_BASE] = 1.0
        msp = max(cfg.missile_speed, 1e-6)
        sight = s.sight(cfg)
        seen = sorted(((math.hypot(m.x - s.x, m.y - s.y), m.id, m) for m in w.missiles
                       if m.kind == "missile" and m.owner != a), key=lambda p: (p[0], p[1]))
        seen = [m for d_, _, m in seen if d_ <= sight][:MAX_ENEMY_MISSILES]
        for i, m in enumerate(seen):
            b = _EMSL_BASE + _DIM_EMSL * i
            o[b] = (m.x - s.x) / R
            o[b + 1] = (m.y - s.y) / R
            o[b + 2] = m.vx / msp
            o[b + 3] = m.vy / msp
        own_m = sorted((m for m in w.missiles if m.kind == "missile" and m.owner == a),
                       key=lambda m: -m.id)
        for i, m in enumerate(own_m[:MAX_OWN_MISSILES]):
            b = _OMSL_BASE + _DIM_OMSL * i
            o[b] = (m.x - s.x) / R
            o[b + 1] = (m.y - s.y) / R
        # submarines and the nuclear missile
        o[_SUB_BASE] = 1.0 if s.submerged else 0.0
        o[_SUB_BASE + 1] = s.dive_t / max(cfg.dive_time, 1e-6)
        o[_SUB_BASE + 2] = 1.0 if (detected and e.submerged) else 0.0
        threat = w.nuke_threat(a)
        if threat is not None:
            o[_SUB_BASE + 3] = 1.0
            o[_SUB_BASE + 4] = (threat[0] - s.x) / R
            o[_SUB_BASE + 5] = (threat[1] - s.y) / R
        o[_SUB_BASE + 6] = min(1.0, float(s.nukes_left))
        o[_SUB_BASE + 7] = s.nuke_prep_t / max(cfg.nuke_prep, 1e-6)
        # anti-submarine warfare (柯基号's kit / a submarine hearing a ping)
        if s.asw:
            o[_ASW_BASE] = s.ping_cd / max(cfg.ping_cooldown, 1e-6)
            o[_ASW_BASE + 1] = s.ping_t / max(cfg.ping_reveal, 1e-6)
            o[_ASW_BASE + 2] = s.dc_cd / max(cfg.dc_cooldown, 1e-6)
            o[_ASW_BASE + 3] = s.rocket_cd / max(cfg.rocket_cooldown, 1e-6)
        else:
            o[_ASW_BASE] = o[_ASW_BASE + 2] = o[_ASW_BASE + 3] = 1.0
        if s.alert_t > 0.0:
            o[_ASW_BASE + 4] = s.alert_t / max(cfg.ping_reveal, 1e-6)
            o[_ASW_BASE + 5] = (s.alert_xy[0] - s.x) / R
            o[_ASW_BASE + 6] = (s.alert_xy[1] - s.y) / R
        if self._mirror.get(a):
            o = _mirror_obs(o)
        return np.clip(o, OBS_LOW, OBS_HIGH)

    def _info_base(self, a: str) -> dict:
        lo = self._loadouts[a]
        return {
            "agent": a,
            "step": self._step_count,
            "seed": self._match_seed,
            "ship_class": self._classes[a],
            "loadout": lo.as_dict() if lo is not None else None,
            "hp": float(self._world.ships[a].hp),
        }

    # ------------------------- replay recording -----------------------------
    def _new_replay(self) -> dict:
        cfg = self.cfg
        agents = {}
        for a in self.possible_agents:
            sc = get_class(self._classes[a])
            lo = self._loadouts[a]
            st = sc.stats(cfg, lo)
            (sx, sy), sh = self._spawns[a]
            agents[a] = {
                "name": self._names.get(a),
                "class": sc.name,
                "class_name": sc.display_name,
                "class_en": sc.en_name,
                "team": self._teams[a],
                "loadout": lo.as_dict() if lo is not None else None,
                "stats": {k: (list(v) if isinstance(v, tuple) else v)
                          for k, v in st.items()},
                "spawn": [sx, sy, sh],
            }
        return {
            "version": 2,
            "seed": self._match_seed,
            "config": asdict(cfg),
            "agents": agents,
            "ticks": [self._tick_payload([], i=0)],
            "result": None,
        }

    def _tick_payload(self, events, i: int) -> dict:
        w = self._world
        ships = []
        for a in self.possible_agents:
            s = w.ships[a]
            ships.append({
                "agent": a,
                "x": round(s.x, 3), "y": round(s.y, 3),
                "vx": round(s.vx, 3), "vy": round(s.vy, 3),
                "heading": round(s.heading, 4), "turret": round(s.turret, 4),
                "hp": round(s.hp, 3), "dead": s.dead,
                "burning": s.burn_t > 0.0, "repairing": s.repairing,
                "reload_left": round(max(0.0, s.reload_time - s.reload_t), 2),
                "parts": {p: round(t, 1) for p, t in s.parts.items() if t > 0.0},
                "throttle": s.throttle_in, "turn": s.turn_in,
                "turret_in": s.turret_in, "level": s.range_level,
            })
            if s.cargo_max > 0.0:   # support ships: cargo left + HP handed out this tick
                ships[-1]["cargo"] = round(s.cargo, 2)
                ships[-1]["healed"] = round(s.healed, 3)
            if s.torpedo_tubes:     # seconds until each tube is loaded (0 = ready)
                ships[-1]["tubes"] = [round(t, 1) for t in s.tube_left]
            if s.has_vls:           # seconds until the next missile / interceptor
                ships[-1]["vls"] = round(s.vls_left, 2)
                ships[-1]["intercept"] = round(s.intercept_left, 2)
            if s.submarine:         # under water / switching / nuke preparation
                ships[-1]["submerged"] = s.submerged
                ships[-1]["dive"] = round(s.dive_t, 2)
                ships[-1]["dive_dir"] = s.dive_dir
                ships[-1]["nuke_prep"] = round(s.nuke_prep_t, 2)
                ships[-1]["nukes"] = s.nukes_left
            if s.asw:               # ASW kit cooldowns + active-ping reveal time
                ships[-1]["ping_cd"] = round(s.ping_cd, 2)
                ships[-1]["ping_t"] = round(s.ping_t, 2)
                ships[-1]["dc_cd"] = round(s.dc_cd, 2)
                ships[-1]["rocket_cd"] = round(s.rocket_cd, 2)
        shells = [
            {"owner": sh.owner, "x": round(sh.x, 2), "y": round(sh.y, 2),
             "vx": round(sh.vx, 2), "vy": round(sh.vy, 2),
             "tx": round(sh.tx, 2), "ty": round(sh.ty, 2)}
            for sh in w.shells
        ]
        torpedoes = [
            {"id": tp.id, "owner": tp.owner, "x": round(tp.x, 2), "y": round(tp.y, 2),
             "heading": round(tp.heading, 4)}
            for tp in w.torpedoes
        ]
        missiles = [
            {"id": m.id, "owner": m.owner, "kind": m.kind, "x": round(m.x, 2),
             "y": round(m.y, 2), "heading": round(m.heading, 4)}
            for m in w.missiles
        ]
        return {"i": i, "t": round(w.t, 3), "ships": ships, "shells": shells,
                "torpedoes": torpedoes, "missiles": missiles, "events": events,
                "charges": [{"id": c.id, "owner": c.owner, "kind": c.kind,
                             "x": round(c.x, 2), "y": round(c.y, 2),
                             "sx": round(c.sx, 2), "sy": round(c.sy, 2),
                             "t_left": round(c.t_left, 2)} for c in w.charges]}

    def _record_tick(self, events) -> None:
        if self._record and self._replay is not None:
            self._replay["ticks"].append(self._tick_payload(events, self._step_count))

    def _save_replay(self) -> Path:
        self._replay["result"] = self._result
        self._replays_dir.mkdir(parents=True, exist_ok=True)
        path = self._replays_dir / f"naval_{self._match_seed}.json"
        path.write_text(json.dumps(self._replay))
        self._last_replay_path = str(path)
        return path
