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
OBS_DIM_V5 = OBS_DIM_V4 + _DIM_ASW   # = 140 (before fleets)
FLEET_SLOTS = 4          # other ships besides the primary enemy (allies + enemies)
_DIM_FLEET = 7
OBS_DIM_V6 = OBS_DIM_V5 + FLEET_SLOTS * _DIM_FLEET   # = 168 (before enemy profiles)
# v7: who is who + search memory (appended; older checkpoints get zero weights)
PROFILE_CLASSES = ("patrol", "supply", "cruiser", "battleship", "destroyer",
                   "steam", "submarine", "target")
_N_CLS = len(PROFILE_CLASSES)
_DIM_PROFILE = (_N_CLS                      # own class one-hot
                + _N_CLS + 2                # primary enemy: class one-hot, identified, submerged
                + 4                         # last known enemy: have, dx, dy, age
                + 3                         # search: nearest unvisited cell dx, dy, explored share
                + FLEET_SLOTS * (_N_CLS + 1))   # fleet slots: class one-hot + submerged
OBS_DIM_V7 = OBS_DIM_V6 + _DIM_PROFILE   # = 229
# v8 (wpd: surfacing depends on what can SEE and HIT a surfaced sub):
# primary enemy's threat range (sight or weapon reach) / radar_range, the
# margin (distance - threat range) / radar_range, radar + missile ship flag
_DIM_THREAT = 3
OBS_DIM_V8 = OBS_DIM_V7 + _DIM_THREAT  # = 232
# v9 (狗子号 v2 万金油): big launchers loaded, smoke left, inside smoke
_DIM_V2 = 3
OBS_DIM_V9 = OBS_DIM_V8 + _DIM_V2      # = 235
# v10 (缉私 mode, 2026-12-12): the protected zone + the most urgent smuggling
# mothership (zeros outside smuggle mode; older checkpoints get zero weights)
_DIM_SMUGGLE = 10
OBS_DIM_V10 = OBS_DIM_V9 + _DIM_SMUGGLE   # = 245 (before the 猫猫号 refit EMP)
# v11 (猫猫号 refit 2026-12-13): own EMP missiles left, own EMP disable time
# left (appended; older checkpoints get zero weights via load_compatible,
# fixed-245 wrappers pass ``obs[:OBS_DIM_V10]``)
_DIM_EMP = 2
OBS_DIM_V11 = OBS_DIM_V10 + _DIM_EMP  # = 247 (before the aircraft carrier)
# v12 (鹈鹕号 carrier 2026-12-13): own air wing as fractions (so 240 planes
# do not blow up the obs) + enemy aircraft near (appended; zeros for every
# other class; older checkpoints get zero weights via load_compatible)
_DIM_AIR = 12
OBS_DIM_V12 = OBS_DIM_V11 + _DIM_AIR  # = 259 (before modernization round 2)
# v13 (refit2 2026-12-13): own SAMs left, ASW helicopter state, the carrier's
# torpedo-bomber / attack-plane loadouts (appended; zeros when absent; older
# checkpoints get zero weights via load_compatible)
_DIM_REFIT2 = 6
OBS_DIM = OBS_DIM_V12 + _DIM_REFIT2   # = 265
SEARCH_GRID = 8                       # map split into SEARCH_GRID^2 cells for search memory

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
132     own nuke launch preparation time left / own nuke_prep (class; refit 8 s) [0, 1]
133     own ASW ping cooldown left / ping_cooldown (0 = ready; 1 for
        classes without the ASW kit)                               [0, 1]
134     own active ping still revealing submarines (ping time left / reveal) [0, 1]
135     own depth-charge cooldown left / dc_cooldown (1 without the kit) [0, 1]
136     own ASW rocket cooldown left / rocket_cooldown (1 without the kit) [0, 1]
137     ping alert: an enemy's active sonar ping was heard (time left / reveal) [0, 1]
138:139 that pinger's position at the ping (dx, dy) / radar_range (0 without one)
140:167 fleet mode: up to FLEET_SLOTS (4) OTHER ships besides the primary enemy
        (block 12..22 = nearest live enemy, preferring one in sight), nearest
        first: live allies (always known, data link) and enemies in sight,
        7 dims each: present, is ally, (dx, dy) / radar_range,
        relative velocity / VEL_NORM, HP fraction        (all 0 in a 1v1)
168:175 own ship class one-hot (PROFILE_CLASSES: patrol, supply, cruiser,
        battleship, destroyer, steam, submarine, target)
176:183 primary enemy class one-hot (known once it has been seen this match)
184     primary enemy identified (seen at least once)               [0, 1]
185     primary enemy is submerged right now (and detected)          [0, 1]
186     last known enemy position available                          [0, 1]
187:188 last known enemy position (dx, dy) / radar_range (0 without one)
189     age of that sighting / 60 s, clipped to 1
190:191 search: nearest cell not yet visited (dx, dy) / map_size (0 when all
        visited); the map is a SEARCH_GRID x SEARCH_GRID grid
192     share of cells visited so far                                [0, 1]
193:228 fleet slots 140..167 again: class one-hot (8) + submerged flag per slot
229     primary enemy threat range (how far it can see / hit a surfaced
        sub: sight or weapon reach) / radar_range (0 until identified)
230     (distance - that threat range) / radar_range (0 until identified)
231     primary enemy is a radar + missile ship (VLS)                [0, 1]
232     v9 (狗子号 v2): share of big-missile launchers loaded          [0, 1]
233     smoke screens left / 3                                       [0, 1]
234     own ship inside a smoke screen                               [0, 1]
235     v10 (缉私): smuggle mode on                                    [0, 1]
236:237 protected zone centre (dx, dy) / 1000
238     zone radius / 1000
239     a mothership (arrived, not sunk / leaked) is in own sight    [0, 1]
240:241 most urgent such mothership (nearest the zone): (dx, dy) / 1000
242     its distance to the zone edge / 1000
243     its hull HP fraction
244     leaks so far / max leaks
245     v11 (猫猫号 refit): own EMP missiles left (0 / 1)               [0, 1]
246     own EMP disable time left / emp_time (any class; 0 = not EMP'd) [0, 1]
247     v12 (鹈鹕号 carrier): own ship carries an air wing             [0, 1]
248     strike planes on deck and ready / air wing                   [0, 1]
249     strike planes on deck rearming / air wing                    [0, 1]
250     strike planes airborne / air wing                            [0, 1]
251     strike planes lost / air wing                                [0, 1]
252     own AEW plane airborne (full-map surface sight)              [0, 1]
253     s until the next launch / plane_launch_s (0 = can launch)    [0, 1]
254     enemy aircraft within own sight / 20 (any class)             [0, 1]
255     nearest such aircraft: 1 - distance / 1000 (0 = none / far) [0, 1]
256:258 own selected loadout one-hot: anti-ship, anti-sub, fighter (carrier) [0, 1]
259     v13 (refit2): own ship-to-air missiles left / stock (0 = none) [0, 1]
260     own ASW helicopter airborne                                  [0, 1]
261     own ASW helicopter on deck: 1 = ready, else rearm progress   [0, 1]
262     own ASW helicopter lost                                      [0, 1]
263:264 own selected loadout: torpedo bomber, attack plane (carrier) [0, 1]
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
_FLEET_BASE = OBS_DIM_V5                                   # 140: fleet mode
_PROF_BASE = OBS_DIM_V6                                    # 168: profiles + search
_PROF_OWN = _PROF_BASE
_PROF_ENEMY = _PROF_OWN + _N_CLS                           # 176
_PROF_LAST = _PROF_ENEMY + _N_CLS + 2                      # 186
_PROF_SEARCH = _PROF_LAST + 4                              # 190
_PROF_SLOTS = _PROF_SEARCH + 3                             # 193
OBS_LOW[_PROF_BASE:OBS_DIM] = 0.0
OBS_HIGH[_PROF_BASE:OBS_DIM] = 1.0
OBS_LOW[_PROF_LAST + 1:_PROF_LAST + 3] = -3.0
OBS_HIGH[_PROF_LAST + 1:_PROF_LAST + 3] = 3.0
OBS_LOW[_PROF_SEARCH:_PROF_SEARCH + 2] = -1.0
_THREAT_BASE = OBS_DIM_V7                                  # 229: threat range
OBS_LOW[_THREAT_BASE:_THREAT_BASE + 2] = -3.0
OBS_HIGH[_THREAT_BASE:_THREAT_BASE + 2] = 3.0
OBS_LOW[_THREAT_BASE + 2] = 0.0
OBS_HIGH[_THREAT_BASE + 2] = 1.0
_V2_BASE = OBS_DIM_V8                                      # 232: 狗子号 v2 kit
OBS_LOW[_V2_BASE:_V2_BASE + 3] = 0.0
OBS_HIGH[_V2_BASE:_V2_BASE + 3] = 1.0
_SMG_BASE = OBS_DIM_V9                                     # 235: 缉私 zone + mothership
OBS_LOW[_SMG_BASE:OBS_DIM_V10] = 0.0                       # flags, radius, HP, leaks: [0, 1]
OBS_HIGH[_SMG_BASE:OBS_DIM_V10] = 1.0
for _i in (1, 2, 5, 6):                                    # dx, dy / 1000
    OBS_LOW[_SMG_BASE + _i] = -3.0
    OBS_HIGH[_SMG_BASE + _i] = 3.0
OBS_HIGH[_SMG_BASE + 7] = 3.0                              # distance to the zone edge
OBS_HIGH[_SMG_BASE + 9] = 3.0                              # leaks / max (can pass 1)
_EMP_BASE = OBS_DIM_V10                                    # 245: EMP (refit sub)
OBS_LOW[_EMP_BASE:OBS_DIM] = 0.0
OBS_HIGH[_EMP_BASE:OBS_DIM] = 1.0
_AIR_BASE = OBS_DIM_V11                                    # 247: carrier air wing
_R2_BASE = OBS_DIM_V12                                     # 259: refit2 SAM / helo
for _k in range(FLEET_SLOTS):
    _b = _FLEET_BASE + _DIM_FLEET * _k
    OBS_LOW[_b:_b + 2] = 0.0
    OBS_HIGH[_b:_b + 2] = 1.0
    OBS_LOW[_b + 6] = 0.0
    OBS_HIGH[_b + 6] = 1.0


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
    for k in range(FLEET_SLOTS):
        b = _FLEET_BASE + _DIM_FLEET * k
        o[b + 2] = -o[b + 2]          # other ship dx
        o[b + 4] = -o[b + 4]          # other ship relative vx
    o[_PROF_LAST + 1] = -o[_PROF_LAST + 1]     # last known enemy dx
    o[_PROF_SEARCH] = -o[_PROF_SEARCH]         # nearest unvisited cell dx
    o[_SMG_BASE + 1] = -o[_SMG_BASE + 1]       # zone dx
    o[_SMG_BASE + 5] = -o[_SMG_BASE + 5]       # urgent mothership dx
    return o


SMUGGLE_EVENTS = ("smuggler_arrive", "leak", "skiff_launch")
SMUGGLE_SKIFF_GUARD = 200.0   # px (缉私 target hint: closer skiffs come first)


def _class_index(name: str) -> int:
    try:
        return PROFILE_CLASSES.index(name)
    except ValueError:
        return -1


def fleet_spawns(cfg: MatchConfig, agents: List[str], teams: Dict[str, int],
                 swap: bool = False) -> Dict[str, Tuple[Tuple[float, float], float]]:
    """Default fleet formation: the lowest team id in a column on the west
    edge (facing east), every other team on the east edge (facing west),
    ships of a side spread evenly along y."""
    m = cfg.map_size
    first = min(teams.values())
    sides: Dict[bool, List[str]] = {False: [], True: []}
    for a in agents:
        sides[(teams[a] != first) != swap].append(a)
    out = {}
    for east, group in sides.items():
        x = m - cfg.spawn_margin if east else cfg.spawn_margin
        for i, a in enumerate(group):
            y = m * (i + 1) / (len(group) + 1)
            out[a] = ((x, y), math.pi if east else 0.0)
    return out


class NavalParallelEnv(ParallelEnv):
    """1v1 naval combat with loadouts, turrets, radar and JSON replays."""

    metadata = {"name": "naval_1v1", "is_parallel": True}

    def __init__(self, cfg: Optional[MatchConfig] = None,
                 record_replays: bool = True,
                 replays_dir: str = "replays",
                 agents: Optional[List[str]] = None):
        """``agents``: ship slots (default the 1v1 pair ``ship_0`` / ``ship_1``).
        More than two = fleet mode: give teams / classes in ``reset`` options."""
        super().__init__()
        self.cfg = cfg or MatchConfig()
        self._record = record_replays
        self._replays_dir = Path(replays_dir)
        # PettingZoo parallel API attributes
        self.possible_agents = list(agents) if agents else ["ship_0", "ship_1"]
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
        self._waves: Optional[dict] = None      # wave mode state (see reset)
        self._escort: Optional[dict] = None     # escort mode state (see reset)
        self._metrics: Optional[dict] = None    # fleet / wave efficiency metrics
        self._smuggle: Optional[dict] = None    # 缉私 mode state (see reset)

    # ------------------------- PettingZoo parallel API ----------------------
    def observation_space(self, agent: str) -> Box:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> MultiDiscrete:
        return self.action_spaces[agent]

    def state_space(self) -> Box:
        """Global-state space (all agents' observations concatenated)."""
        n = len(self.possible_agents)
        return Box(np.concatenate([OBS_LOW] * n),
                   np.concatenate([OBS_HIGH] * n),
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
          (default: ``cfg.sub_start_submerged`` for every submarine);
        * ``'spawns': {agent: ((x, y), heading)}`` explicit positions (fleet
          mode default: ``fleet_spawns`` columns on the west / east edges);
        * ``'waves': {...}`` wave mode (see ``_setup_waves``): the ships of
          one team are wave slots that respawn until ``count`` waves of
          ``size`` ships (or ``total`` ships in ``'rolling'`` mode) are sunk;
        * ``'smuggle': {...}`` 缉私 mode (see ``_setup_smuggle``): smuggling
          motherships arrive on a schedule, launch skiffs and try to reach
          the fleet's protected zone; each one that gets in is a leak."""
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
        if options.get("spawns"):
            sp = {a: tuple(options["spawns"][a]) for a in self.possible_agents}
        elif self.possible_agents == ["ship_0", "ship_1"]:
            sp = cfg.spawns()
            if options.get("gap"):        # per-match spawn gap (training mixes 400 / 800)
                m = (cfg.map_size - float(options["gap"])) / 2.0
                sp = {"ship_0": ((m, cfg.map_size / 2.0), 0.0),
                      "ship_1": ((cfg.map_size - m, cfg.map_size / 2.0), math.pi)}
            if options.get("swap_sides"):
                sp = {"ship_0": sp["ship_1"], "ship_1": sp["ship_0"]}
        else:
            sp = fleet_spawns(cfg, self.possible_agents, self._teams,
                              swap=bool(options.get("swap_sides")))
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
        # wind (sailing ships): pinned by the option ``wind`` (rad, the
        # direction it blows toward) or cfg.wind_dir, else drawn from its own
        # RNG stream (so it never shifts the match RNG), optionally inside
        # ``wind_cone`` = (centre, half-width) rad
        wrng = np.random.default_rng((self._match_seed ^ 0x57494E44) & 0xFFFFFFFF)
        if options.get("wind") is not None:
            wind = float(options["wind"])
        elif cfg.wind_dir is not None:
            wind = float(cfg.wind_dir)
        elif options.get("wind_cone") is not None:
            c, hw = options["wind_cone"]
            wind = float(c) + float(wrng.uniform(-float(hw), float(hw)))
        else:
            wind = float(wrng.uniform(-math.pi, math.pi))
        self._world.wind = math.atan2(math.sin(wind), math.cos(wind))
        # escort mode: a freighter that wins by reaching the port zone
        self._escort = None
        esc = options.get("escort")
        if esc:
            fa = esc["freighter"]
            (fx, fy), _ = sp[fa]
            m = cfg.map_size
            if esc.get("port") is not None:
                port = tuple(float(v) for v in esc["port"])
            elif fx < m / 2.0:      # default: a berth in the middle of the far edge
                port = (m - 70.0, m / 2.0 - 200.0, m, m / 2.0 + 200.0)
            else:
                port = (0.0, m / 2.0 - 200.0, 70.0, m / 2.0 + 200.0)
            self._escort = {"freighter": fa, "port": port, "arrived_t": None,
                            "lost_how": None}
        self._step_count = 0
        self._last_replay_path = None
        # who-is-who + search memory (obs v7)
        self._identified = {a: set() for a in self.possible_agents}
        self._last_seen = {a: None for a in self.possible_agents}
        self._visited = {a: np.zeros((SEARCH_GRID, SEARCH_GRID), dtype=bool)
                         for a in self.possible_agents}
        self._update_memory()
        self._world.invalidate()   # tests / callers may edit ships right after reset
        self._setup_waves(options.get("waves"))
        self._setup_smuggle(options.get("smuggle"))
        self._metrics = self._new_metrics() if self._fleet_mode() else None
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
        rep = max(1, int(self.cfg.action_repeat))
        for r in range(rep):
            # observations are only needed where the policy decides (the last
            # repeated tick, or the tick the match ends on)
            obs, rew, terms, truns, info = self._tick(actions, observe=(r == rep - 1))
            for a in total:
                total[a] += rew[a]
            if terms[self.possible_agents[0]]:
                break
        return obs, total, terms, truns, info

    def _tick(self, actions: Dict[str, np.ndarray], observe: bool = True):
        """Advance exactly one simulation tick (observations and infos are
        built only if ``observe`` or the match ended)."""
        if self._world is None:
            raise RuntimeError("call reset() before step()")
        hold = np.array(HOLD_ACTION, dtype=np.int64)
        acts = {
            a: (np.asarray(actions.get(a), dtype=np.int64)
                if actions.get(a) is not None else hold)
            for a in self.possible_agents
        }
        shaping = self.cfg.shaping      # (shaping-only bookkeeping is skipped otherwise)
        pot_before = ({a: self._approach_potential(a) for a in self.possible_agents}
                      if shaping and self.cfg.approach_reward else {})
        seen_before = ({a: self._enemy_in_sight(a) for a in self.possible_agents}
                       if shaping and self.cfg.blind_fire_penalty else {})
        for a in self.possible_agents:
            if self._mirror.get(a):
                m = acts[a].copy()
                m[1] = 2 - m[1]     # turn left <-> right
                m[2] = 2 - m[2]     # turret left <-> right
                acts[a] = m
        res = self._world.step(acts)
        cfg = self.cfg
        new_cells = self._update_memory()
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
                if (cfg.search_reward or cfg.idle_penalty) \
                        and not self._enemy_in_sight(a):
                    me = self._world.ships[a]
                    rewards[a] += cfg.search_reward * new_cells.get(a, 0)
                    if not me.dead and math.hypot(me.vx, me.vy) < 2.0:
                        rewards[a] -= cfg.idle_penalty
            else:
                rewards[a] = 0.0
        self._step_count += 1
        if self._smuggle is not None:
            self._step_smuggle(res)
        if self._metrics is not None:
            self._update_metrics(res)
        if self._waves is not None:
            self._step_waves(res)
        timed_out = self._world.t >= cfg.timeout_s - 1e-9
        ended = self._match_over() or timed_out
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
                won = (a == winner) or (winner == f"team_{self._teams[a]}")
                rewards[a] += cfg.reward_win if won else cfg.reward_lose
            if self._metrics is not None:
                self._result["metrics"] = self.metrics()
        if observe or ended:
            obs = {a: self._observe(a) for a in self.possible_agents}
            self._obs_cache = obs
            info = {a: self._info_base(a) for a in self.possible_agents}
        else:
            obs = self._obs_cache
            info = {a: {} for a in self.possible_agents}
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
    def _fleet_mode(self) -> bool:
        """More than two ships, allies sharing a team, or wave mode."""
        return (len(self.possible_agents) > 2 or len(set(self._teams.values())) < 2
                or self._waves is not None or bool(self._escort)
                or self._smuggle is not None)

    def _teams_alive(self) -> set:
        return {s.team for s in self._world.ships.values() if not s.dead}

    def in_port(self, a: str) -> bool:
        """Escort mode: ship ``a`` is inside the port zone."""
        if not self._escort:
            return False
        s = self._world.ships[a]
        x0, y0, x1, y1 = self._escort["port"]
        return x0 <= s.x <= x1 and y0 <= s.y <= y1

    def _match_over(self) -> bool:
        """1v1: any sink. Fleet: at most one team left with live ships (wave
        mode: only once the attackers have no ships left to send). Escort
        mode also ends when the freighter reaches port or is lost."""
        if self._smuggle is not None:
            sm = self._smuggle
            fleet_alive = any(not s.dead for s in self._world.ships.values()
                              if s.team != sm["team"])
            if sm["raid"] is not None:
                return (not fleet_alive) or self.raid_over()
            return (not fleet_alive) or all(a in sm["resolved"] for a in sm["ships"])
        if self._escort:
            # escort mode ends only on port arrival or the freighter's loss
            # (cleared waves: it sails on unopposed; else the timeout)
            f = self._escort["freighter"]
            return self._world.ships[f].dead or self.in_port(f)
        alive = self._teams_alive()
        if self._waves is not None and self._waves["team"] not in alive \
                and self._waves["spawned"] < self._waves["total"]:
            return False
        if not self._fleet_mode():
            return any(s.dead for s in self._world.ships.values())
        return len(alive) <= 1

    def _decide_winner(self):
        """Single rule: a sink wins; on timeout it is a draw (or, with
        ``timeout_hp_win``, the higher remaining-HP ratio wins). Fleet mode:
        the last team with live ships wins (winner = ``'team_<id>'``)."""
        ships = self._world.ships
        if self._smuggle is not None:
            sm = self._smuggle
            fleet = self._fleet_team()
            fleet_alive = any(not s.dead for s in ships.values() if s.team == fleet)
            if sm["raid"] is not None:
                if self.raid_over():
                    return f"team_{fleet}", "lair_destroyed"
                return f"team_{sm['team']}", ("fleet_sunk" if not fleet_alive
                                              else "raid_timeout")
            if sm["duel"] and not fleet_alive and all(a in sm["resolved"] for a in sm["ships"]):
                return None, "mutual_kill"          # duel: both sides sunk = draw
            if len(sm["leaks"]) > sm["max_leaks"] or not fleet_alive:
                return f"team_{sm['team']}", ("smuggled" if fleet_alive else "fleet_sunk")
            if all(a in sm["resolved"] for a in sm["ships"]):
                return f"team_{fleet}", "intercepted"
            return None, "smuggle_timeout"
        if self._escort:
            f = self._escort["freighter"]
            ft = self._teams[f]
            if ships[f].dead:
                foes = sorted({t for t in self._teams.values() if t != ft})
                win = (self._waves["team"] if self._waves is not None
                       else (foes[0] if foes else None))
                how = self._escort["lost_how"] or "freighter_sunk"
                return (f"team_{win}" if win is not None else None), how
            if self.in_port(f):
                return f"team_{ft}", "port"
            return None, "escort_timeout"     # still at sea when time ran out
        if self._fleet_mode():
            alive = self._teams_alive()
            if not alive:
                return None, "draw_sunk"
            if len(alive) == 1:
                return f"team_{next(iter(alive))}", "sink"
            return None, "draw_timeout"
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

    def _enemy_of(self, a: str) -> str:
        """The primary enemy of ``a`` (observation block 12..22): the nearest
        live enemy, preferring one in sight; in a 1v1 simply the other ship."""
        e = self._world.nearest_enemy(a)
        return e if e is not None else next(k for k in self._world.ships if k != a)

    def _enemy_in_sight(self, a: str) -> bool:
        return self._world.nearest_enemy(a, visible_only=True) is not None

    def _approach_potential(self, a: str) -> float:
        """Potential for approach shaping: -(px beyond engage_dist) / 100.
        Flat inside ``engage_dist``, so it rewards finding / closing in on the
        enemy (even outside radar) but not ramming. Being a potential
        difference, it sums to (final - initial) and cannot be farmed."""
        w = self._world
        s = w.ships[a]
        e = w.ships[self._enemy_of(a)]
        d = math.hypot(e.x - s.x, e.y - s.y)
        return -max(0.0, d - self.cfg.engage_dist) / 100.0

    def _aim_quality(self, a: str) -> float:
        """0..1: how well ``a``'s turret bearing and range level match the
        enemy right now (0 if the enemy is dead or outside radar)."""
        w = self._world
        s = w.ships[a]
        en = self._enemy_of(a)
        e = w.ships[en]
        if s.dead or e.dead:
            return 0.0
        d = math.hypot(e.x - s.x, e.y - s.y)
        if not w.can_see(a, en):
            return 0.0
        bearing = math.atan2(e.y - s.y, e.x - s.x)
        c = max(0.0, math.cos(bearing - s.turret)) ** 8      # sharp: ~0.5 at 24 deg
        r = max(0.0, 1.0 - abs(d - s.shell_ranges[s.range_level]) / 150.0)
        return c * r

    def _update_memory(self) -> Dict[str, int]:
        """Per agent: mark the current search cell visited, remember the
        nearest enemy in sight (last known position) and every enemy ever
        seen (identified). Returns newly visited cells per agent."""
        w = self._world
        cell = self.cfg.map_size / SEARCH_GRID
        fresh = {}
        for a, s in w.ships.items():
            if s.dead:
                continue
            i = min(SEARCH_GRID - 1, max(0, int(s.x / cell)))
            j = min(SEARCH_GRID - 1, max(0, int(s.y / cell)))
            grid = self._visited[a]
            if not grid[i, j]:
                grid[i, j] = True
                fresh[a] = 1
            e = w.nearest_enemy(a, visible_only=True)
            if e is not None and not w.ships[e].dead and w.can_see(a, e):
                t = w.ships[e]
                self._last_seen[a] = (t.x, t.y, w.t)
                for k, o in w.ships.items():
                    if o.team != s.team and not o.dead and w.can_see(a, k):
                        self._identified[a].add(k)
        return fresh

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
        enemy = self._enemy_of(a)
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
        theirs = sorted((sh for sh in w.shells if w.ships[sh.owner].team != s.team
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
                       if m.kind in ("missile", "emp") and w.ships[m.owner].team != s.team),
                      key=lambda p: (p[0], p[1]))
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
        o[_SUB_BASE + 7] = s.nuke_prep_t / max(s.nuke_prep, 1e-6)
        o[_EMP_BASE] = min(1.0, float(s.emp_left))
        o[_EMP_BASE + 1] = s.emp_t / max(cfg.emp_time, 1e-6)
        # v12: carrier air wing (fractions) + enemy aircraft near (any class)
        if s.air_wing > 0:
            n = float(s.air_wing)
            up = sum(1 for p in w.planes if p.owner == a and p.kind == "strike")
            o[_AIR_BASE] = 1.0
            o[_AIR_BASE + 1] = s.deck_ready / n
            o[_AIR_BASE + 2] = len(s.rearm) / n
            o[_AIR_BASE + 3] = up / n
            o[_AIR_BASE + 4] = s.planes_lost / n
            o[_AIR_BASE + 6] = s.launch_t / max(cfg.plane_launch_s, 1e-6)
            if s.air_loadout in ("torpedo", "attack"):
                o[_R2_BASE + 4 + ("torpedo", "attack").index(s.air_loadout)] = 1.0
            else:
                o[_AIR_BASE + 9 + ("antiship", "asw", "fighter").index(s.air_loadout)] = 1.0
        # v13 (refit2): SAMs left, ASW helicopter
        if s.sam_stock > 0:
            o[_R2_BASE] = s.sam_left / float(s.sam_stock)
        if s.helo:
            o[_R2_BASE + 1] = 1.0 if s.helo_up else 0.0
            o[_R2_BASE + 3] = 1.0 if s.helo_lost else 0.0
            if not s.helo_up and not s.helo_lost:
                o[_R2_BASE + 2] = 1.0 - s.helo_t / max(cfg.helo_rearm_s, 1e-6)
        o[_AIR_BASE + 5] = 1.0 if s.aew_up else 0.0
        if w.planes:
            sight = s.sight(cfg)
            ds = [math.hypot(p.x - s.x, p.y - s.y) for p in w.planes
                  if w.ships[p.owner].team != s.team]
            ds = [d_ for d_ in ds if d_ <= sight]
            if ds:
                o[_AIR_BASE + 7] = min(1.0, len(ds) / 20.0)
                o[_AIR_BASE + 8] = max(0.0, 1.0 - min(ds) / 1000.0)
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
        # fleet mode: the nearest other ships (live allies, enemies in sight)
        if len(w.ships) > 2:
            others = []
            for k_, t in w.ships.items():
                if k_ == a or k_ == enemy or t.dead:
                    continue
                if t.team != s.team and not w.can_see(a, k_):
                    continue
                others.append((math.hypot(t.x - s.x, t.y - s.y), k_, t))
            others.sort(key=lambda p: (p[0], p[1]))
            for i, (_, _, t) in enumerate(others[:FLEET_SLOTS]):
                b = _FLEET_BASE + _DIM_FLEET * i
                o[b] = 1.0
                o[b + 1] = 1.0 if t.team == s.team else 0.0
                o[b + 2] = (t.x - s.x) / R
                o[b + 3] = (t.y - s.y) / R
                o[b + 4] = (t.vx - s.vx) / VEL_NORM
                o[b + 5] = (t.vy - s.vy) / VEL_NORM
                o[b + 6] = max(t.hp, 0.0) / t.max_hp
        # v7: who is who + search memory
        ci = _class_index(s.ship_class)
        if ci >= 0:
            o[_PROF_OWN + ci] = 1.0
        if enemy in self._identified[a]:
            ei = _class_index(e.ship_class)
            if ei >= 0:
                o[_PROF_ENEMY + ei] = 1.0
            o[_PROF_ENEMY + _N_CLS] = 1.0
        if detected and getattr(e, "submerged", False):
            o[_PROF_ENEMY + _N_CLS + 1] = 1.0
        ls = self._last_seen[a]
        if ls is not None:
            o[_PROF_LAST] = 1.0
            o[_PROF_LAST + 1] = (ls[0] - s.x) / R
            o[_PROF_LAST + 2] = (ls[1] - s.y) / R
            o[_PROF_LAST + 3] = min(1.0, (w.t - ls[2]) / 60.0)
        grid = self._visited[a]
        o[_PROF_SEARCH + 2] = float(grid.mean())
        if not grid.all():
            cell = cfg.map_size / SEARCH_GRID
            ii, jj = np.nonzero(~grid)
            cx = (ii + 0.5) * cell - s.x
            cy = (jj + 0.5) * cell - s.y
            k = int(np.argmin(cx * cx + cy * cy))
            o[_PROF_SEARCH] = cx[k] / cfg.map_size
            o[_PROF_SEARCH + 1] = cy[k] / cfg.map_size
        if len(w.ships) > 2:
            for i, (_, k_, t) in enumerate(others[:FLEET_SLOTS]):
                b = _PROF_SLOTS + (_N_CLS + 1) * i
                if t.team == s.team or k_ in self._identified[a]:
                    ti = _class_index(t.ship_class)
                    if ti >= 0:
                        o[b + ti] = 1.0
                if getattr(t, "submerged", False) and w.can_see(a, k_):
                    o[b + _N_CLS] = 1.0
        if enemy in self._identified[a] and not e.dead:   # v8: threat range
            tr = w.threat_range(e)
            o[_THREAT_BASE] = tr / R
            o[_THREAT_BASE + 1] = (math.hypot(e.x - s.x, e.y - s.y) - tr) / R
            o[_THREAT_BASE + 2] = 1.0 if (e.has_vls and not e.submarine) else 0.0
        if s.big_launchers > 0:                           # v9: 狗子号 v2 kit
            o[_V2_BASE] = sum(1 for v in s.big_left if v <= 0.0) / s.big_launchers
        if s.v2_head:
            o[_V2_BASE + 1] = min(1.0, s.smoke_left / 3.0)
        for sm in w.smokes:
            if math.hypot(s.x - sm.x, s.y - sm.y) <= sm.radius:
                o[_V2_BASE + 2] = 1.0
                break
        sm = self._smuggle
        if sm is not None and s.team != sm["team"]:       # v10: 缉私 zone + mothership
            cx, cy, zr = sm["zone"]
            o[_SMG_BASE] = 1.0
            o[_SMG_BASE + 1] = (cx - s.x) / 1000.0
            o[_SMG_BASE + 2] = (cy - s.y) / 1000.0
            o[_SMG_BASE + 3] = zr / 1000.0
            best, key = None, math.inf
            sight = s.sight(cfg)
            for b in sm["ships"]:
                t = w.ships[b]
                if t.dead or b not in sm["arrived"] or b in sm["resolved"]:
                    continue
                if math.hypot(t.x - s.x, t.y - s.y) > sight:
                    continue
                k = math.hypot(t.x - cx, t.y - cy)
                if k < key:
                    best, key = t, k
            if best is not None:
                o[_SMG_BASE + 4] = 1.0
                o[_SMG_BASE + 5] = (best.x - s.x) / 1000.0
                o[_SMG_BASE + 6] = (best.y - s.y) / 1000.0
                o[_SMG_BASE + 7] = max(0.0, key - zr) / 1000.0
                o[_SMG_BASE + 8] = max(best.hp, 0.0) / best.max_hp
            o[_SMG_BASE + 9] = len(sm["leaks"]) / max(1, sm["max_leaks"])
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

    # ------------------------- wave mode ------------------------------------
    def _setup_waves(self, spec: Optional[dict]) -> None:
        """``spec``: ``team`` (attacker team id, default 1), ``count`` waves of
        ``size`` ships (default: the number of that team's slots) or
        ``total`` ships; ``mode`` 'wave' (next wave when one is cleared) or
        'rolling' (each sunk slot respawns at once); ``cls`` / ``loadout``
        for respawned ships (default: the slot's own class / loadout).
        Generic: pirates or any other class can be the attacker."""
        if not spec:
            self._waves = None
            return
        team = int(spec.get("team", 1))
        slots = [a for a in self.possible_agents if self._teams[a] == team]
        if not slots:
            raise ValueError(f"wave team {team} has no ship slots")
        size = int(spec.get("size", len(slots)))
        if size > len(slots):
            raise ValueError(f"wave size {size} > {len(slots)} slots")
        total = int(spec.get("total", size * int(spec.get("count", 1))))
        mode = spec.get("mode", "wave")
        if mode not in ("wave", "rolling"):
            raise ValueError(f"unknown wave mode {mode!r}")
        for a in slots[size:]:          # slots beyond the first wave start out of play
            s = self._world.ships[a]
            s.dead, s.hp = True, 0.0
        self._waves = {"team": team, "slots": slots, "size": size, "total": total,
                       "mode": mode, "spawned": min(size, total), "killed": 0, "wave": 1,
                       "cls": spec.get("cls"), "loadout": spec.get("loadout")}

    def _respawn(self, a: str) -> None:
        """Bring wave slot ``a`` back at full strength on its spawn line."""
        wv = self._waves
        cls = wv["cls"] or self._classes[a]
        lo = None
        if get_class(cls).uses_loadout:
            spec = wv["loadout"]
            lo = Loadout.validate(**spec) if spec else (
                self._loadouts.get(a) or Loadout.random(self.rng))
        (x, y), h = self._spawns[a]
        if wv["mode"] == "rolling":     # rolling replacements arrive anywhere on the line
            y = float(self.rng.uniform(0.1, 0.9)) * self.cfg.map_size
        self._world.spawn_ship(a, cls, lo, x, y, h, wv["team"])
        self._classes[a] = get_class(cls).name
        wv["spawned"] += 1

    def _step_waves(self, res: dict) -> None:
        wv = self._waves
        w = self._world
        ev = res["events"]
        for a in res["newly_dead"]:
            if a in wv["slots"]:
                wv["killed"] += 1
        if wv["mode"] == "rolling":
            for a in wv["slots"]:
                n_live = sum(not w.ships[b].dead for b in wv["slots"])
                if w.ships[a].dead and wv["spawned"] < wv["total"] and n_live < wv["size"]:
                    self._respawn(a)
                    ev.append({"type": "respawn", "agent": a, "spawned": wv["spawned"],
                               "total": wv["total"]})
        elif all(w.ships[a].dead for a in wv["slots"]) and wv["spawned"] < wv["total"]:
            n = min(wv["size"], wv["total"] - wv["spawned"])
            wv["wave"] += 1
            for a in wv["slots"][:n]:
                self._respawn(a)
            ev.append({"type": "wave", "wave": wv["wave"], "ships": n,
                       "spawned": wv["spawned"], "total": wv["total"]})

    # ------------------------- 缉私 (smuggle) mode ---------------------------
    def _setup_smuggle(self, spec: Optional[dict]) -> None:
        """``spec``: ``team`` (smugglers' team, default 1); ``ships``: {agent:
        arrival time s} motherships (they wait off-map, dead, until their time,
        then appear at their spawn point); ``skiffs``: list of skiff slots
        (dead until launched); ``zone`` (cx, cy, r): a mothership whose centre
        gets inside is a leak (it unloads and leaves the map: removed, not
        sunk); ``max_leaks`` (default 3: a 4th leak loses); every
        ``launch_every`` s a live mothership launches ``launch_n`` skiffs
        (``launch_cap`` per mothership, only into free skiff slots).
        ``launch_on_detect`` (opt-in, wpd 2026-12-13 duels): a mothership's
        launch clock starts only once it detects an enemy ship (its own
        sight / radar), first launch at once."""
        if not spec:
            self._smuggle = None
            self._world.smuggle_zone = None
            return
        w = self._world
        team = int(spec.get("team", 1))
        ships = {a: float(t) for a, t in spec["ships"].items()}
        skiffs = list(spec.get("skiffs") or [])
        for a in list(ships) + skiffs:
            if a in ships and ships[a] <= 0.0:
                continue
            s = w.ships[a]
            s.dead, s.hp = True, 0.0
        cx, cy, r = (float(v) for v in spec["zone"])
        self._smuggle = {
            "team": team, "ships": ships, "skiffs": skiffs, "zone": (cx, cy, r),
            "max_leaks": int(spec.get("max_leaks", 3)),
            "launch_every": float(spec.get("launch_every", 30.0)),
            "launch_n": int(spec.get("launch_n", 3)),
            # skiffs in the first launch (default launch_n; wpd 2026-12-13: 20 at once)
            "launch_first": int(spec.get("launch_first") or spec.get("launch_n", 3)),
            "launch_cap": int(spec.get("launch_cap", 9)),
            "launch_on_detect": bool(spec.get("launch_on_detect", False)),
            # duel (opt-in): no zone rule; win = motherships sunk, loss = our
            # ships sunk, timeout = draw; the mothership hunts (scripted)
            "duel": bool(spec.get("duel", False)),
            "detect_t": {},
            "arrived": {a for a, t in ships.items() if t <= 0.0},
            "arrive_t": {a: 0.0 for a, t in ships.items() if t <= 0.0},
            "launched": {a: 0 for a in ships}, "resolved": set(), "leaks": [],
            "sunk": [], "skiffs_launched": 0, "skiffs_sunk": 0, "skiff_owner": {},
            "no_slot": 0}
        # raid (opt-in, wpd 2026-12-14 捅海盗老窝): the fleet attacks the
        # pirates' stationary lair instead of guarding a zone. No leaks; the
        # lair pours out ``launch_n`` skiffs every ``launch_every`` s (into
        # free skiff slots, ``total`` over the match) while it stands; the
        # fleet wins when the lair is destroyed (``win_steam``: and every
        # ship in ``steam`` sunk too), loses when wiped out or on timeout.
        rd = spec.get("raid")
        self._smuggle["raid"] = None if not rd else {
            "lair": rd["lair"], "steam": list(rd.get("steam") or ()),
            "every": float(rd.get("launch_every", 10.0)),
            "n": int(rd.get("launch_n", 20)), "total": int(rd.get("total", 500)),
            "first": float(rd.get("first", 0.0)), "waves": 0, "launched": 0,
            "win_steam": bool(rd.get("win_steam", False)), "dead_t": None,
            # harbour exits: ``exits`` mouths spread over +-``arc_deg`` deg
            # around the lair's bow (1 = the old single west face)
            "exits": int(rd.get("exits", 1)), "arc": math.radians(float(rd.get("arc_deg", 0.0))),
            "pos": (w.ships[rd["lair"]].x, w.ships[rd["lair"]].y)}
        # optional target priority (wpd's fleet models were trained to fight
        # the nearest ship, which here is a swarm of skiffs): fleet ships put
        # their guns / missiles on the most urgent mothership they can see
        # (closest to the zone); MGs, CIWS and secondaries still pick skiffs
        w.target_hint = self._smuggle_hint if spec.get("priority") else None
        # carrier planes: swarm-aware targeting + bomb IFF (no effect without planes)
        w.smuggle_zone = None if self._smuggle["duel"] else (cx, cy, r)
        if self._smuggle["raid"]:
            self._raid_zone()

    def _raid_zone(self) -> None:
        """Raid: the planes' "most urgent" point is the fleet's centroid
        (the enemy closest to our ships goes first)."""
        w, sm = self._world, self._smuggle
        own = [s for s in w.ships.values() if s.team != sm["team"] and not s.dead]
        if own:
            w.smuggle_zone = (sum(s.x for s in own) / len(own),
                              sum(s.y for s in own) / len(own), 0.0)

    def raid_over(self) -> bool:
        """Raid: the lair is down (and, with ``win_steam``, every steam BB)."""
        rd = self._smuggle["raid"]
        w = self._world
        return w.ships[rd["lair"]].dead and (
            not rd["win_steam"] or all(w.ships[a].dead for a in rd["steam"]))

    def _smuggle_hint(self, a: str) -> Optional[str]:
        sm, w = self._smuggle, self._world
        s = w.ships[a]
        if s.team == sm["team"]:
            return None
        # self-defence first: a skiff within SMUGGLE_SKIFF_GUARD px stays the target
        for k in sm["skiffs"]:
            t = w.ships[k]
            if not t.dead and math.hypot(t.x - s.x, t.y - s.y) < SMUGGLE_SKIFF_GUARD:
                return None
        if sm["raid"] is not None:
            # raid: steam battleships first, then motherships, then the lair
            # (nearest in sight within each kind); else the nearest enemy
            sight = s.sight(self.cfg)
            for kind in ("steam", "smuggler", "lair"):
                best, key = None, math.inf
                for b, t in w.ships.items():
                    if t.dead or t.team != sm["team"] or t.ship_class != kind:
                        continue
                    d = math.hypot(t.x - s.x, t.y - s.y)
                    if d <= sight and d < key:
                        best, key = b, d
                if best is not None:
                    return best
            return None
        cx, cy, _ = sm["zone"]
        best, key = None, math.inf
        for b in sm["ships"]:
            t = w.ships[b]
            if t.dead or b not in sm["arrived"] or b in sm["resolved"]:
                continue
            if math.hypot(t.x - s.x, t.y - s.y) > s.sight(self.cfg):
                continue
            k = math.hypot(t.x - cx, t.y - cy)
            if k < key:
                best, key = b, k
        return best

    def in_zone(self, a: str) -> bool:
        """缉私 mode: ship ``a``'s centre is inside the protected zone."""
        if self._smuggle is None:
            return False
        s = self._world.ships[a]
        cx, cy, r = self._smuggle["zone"]
        return math.hypot(s.x - cx, s.y - cy) <= r

    def _step_smuggle(self, res: dict) -> None:
        sm, w, cfg = self._smuggle, self._world, self.cfg
        ev = res["events"]
        n0 = len(ev)
        t = w.t
        for a in res["newly_dead"]:
            if a in sm["ships"] and a not in sm["resolved"]:
                sm["resolved"].add(a)
                sm["sunk"].append((a, round(t, 2)))
            elif a in sm["skiff_owner"]:
                sm["skiffs_sunk"] += 1
        # arrivals
        for a, at in sm["ships"].items():
            if a not in sm["arrived"] and t >= at - 1e-9:
                (x, y), h = self._spawns[a]
                w.spawn_ship(a, self._classes[a], self._loadouts.get(a), x, y, h, sm["team"])
                sm["arrived"].add(a)
                sm["arrive_t"][a] = t
                ev.append({"type": "smuggler_arrive", "agent": a, "x": round(x, 1),
                           "y": round(y, 1)})
        # leaks: a mothership inside the zone unloads and is gone
        for a in sm["ships"]:
            s = w.ships[a]
            if a in sm["arrived"] and a not in sm["resolved"] and not s.dead \
                    and not sm["duel"] and sm["raid"] is None and self.in_zone(a):
                sm["resolved"].add(a)
                sm["leaks"].append((a, round(t, 2)))
                ev.append({"type": "leak", "agent": a, "x": round(s.x, 1), "y": round(s.y, 1),
                           "leaks": len(sm["leaks"]), "max": sm["max_leaks"]})
                s.dead = True            # off the board, but not a kill
        # skiff launches
        for a in sm["ships"]:
            s = w.ships[a]
            if a not in sm["arrived"] or s.dead or sm["launched"][a] >= sm["launch_cap"]:
                continue
            t0 = sm["arrive_t"][a]
            if sm["launch_on_detect"]:
                if a not in sm["detect_t"]:
                    if not any(o.team != sm["team"] and w.can_see(a, b)
                               for b, o in w.ships.items()):
                        continue
                    sm["detect_t"][a] = t
                t0 = sm["detect_t"][a]
            k = int((t - t0) // sm["launch_every"]) + 1   # launches due
            due = min(sm["launch_cap"], sm["launch_first"] + (k - 1) * sm["launch_n"])
            while sm["launched"][a] < due:
                free = next((b for b in sm["skiffs"] if w.ships[b].dead), None)
                sm["launched"][a] += 1
                if free is None:
                    sm["no_slot"] += 1
                    continue
                n = sm["launched"][a]
                off = (n % 3 - 1) * 0.6 + math.pi / 2.0 * (1 if n % 2 else -1)
                # burst launches (launch_first > launch_n): rings further out so a
                # dozen skiffs do not start stacked on the same 6 spots
                rr = 30.0 + (10.0 * ((n - 1) // 6)
                             if sm["launch_first"] > sm["launch_n"] else 0.0)
                x = s.x + rr * math.cos(s.heading + off)
                y = s.y + rr * math.sin(s.heading + off)
                m = cfg.map_size
                x, y = min(max(x, 5.0), m - 5.0), min(max(y, 5.0), m - 5.0)
                w.spawn_ship(free, "skiff", None, x, y, s.heading, sm["team"])
                self._classes[free] = "skiff"
                sm["skiff_owner"][free] = a
                sm["skiffs_launched"] += 1
                ev.append({"type": "skiff_launch", "agent": free, "by": a,
                           "x": round(x, 1), "y": round(y, 1)})
        if sm["raid"] is not None:
            self._step_raid(ev)
        w.event_log.extend(e for e in ev[n0:] if e["type"] in SMUGGLE_EVENTS)
        w.invalidate()

    def _step_raid(self, ev: list) -> None:
        sm, w = self._smuggle, self._world
        rd = sm["raid"]
        lair = w.ships[rd["lair"]]
        self._raid_zone()
        if lair.dead:
            if rd["dead_t"] is None:
                rd["dead_t"] = round(w.t, 2)
            return
        lair.x, lair.y = rd["pos"]            # bolted down: collisions do not shove it
        lair.vx = lair.vy = 0.0
        due = rd["first"] + rd["waves"] * rd["every"]
        if w.t < due - 1e-9 or rd["launched"] >= rd["total"]:
            return
        rd["waves"] += 1
        n = 0
        want = min(rd["n"], rd["total"] - rd["launched"])
        for b in sm["skiffs"]:
            if n >= want:
                break
            if not w.ships[b].dead:
                continue
            j = rd["launched"]
            hd = lair.heading
            if rd["exits"] > 1:
                # several harbour mouths round the bow: skiff j leaves by exit j % exits
                e = j % rd["exits"]
                hd = lair.heading + rd["arc"] * (2.0 * e / (rd["exits"] - 1) - 1.0)
                r_ = lair.hull_half_len + 20.0 + 14.0 * ((j // rd["exits"]) % 3)
                side = ((j // (3 * rd["exits"])) % 3 - 1) * 14.0
                x = lair.x + r_ * math.cos(hd) - side * math.sin(hd)
                y = lair.y + r_ * math.sin(hd) + side * math.cos(hd)
            else:
                # out of the harbour mouth on the west face, fanned along it
                y = lair.y + ((j * 37) % 90 - 45.0) * lair.hull_beam / 45.0
                x = lair.x - lair.hull_half_len - 15.0 - 12.0 * (n % 3)
                hd = math.pi
            m = self.cfg.map_size
            x, y = min(max(x, 5.0), m - 5.0), min(max(y, 5.0), m - 5.0)
            w.spawn_ship(b, "skiff", None, x, y, hd, sm["team"])
            self._classes[b] = "skiff"
            sm["skiff_owner"][b] = rd["lair"]
            sm["skiffs_launched"] += 1
            rd["launched"] += 1
            n += 1
            ev.append({"type": "skiff_launch", "agent": b, "by": rd["lair"],
                       "x": round(x, 1), "y": round(y, 1)})
        sm["no_slot"] += want - n          # this wave's skiffs with no free slot

    # ------------------------- fleet metrics --------------------------------
    def _fleet_team(self) -> int:
        """The defending fleet's team (the non-wave team / the lowest id)."""
        if self._smuggle is not None:
            return next(t for t in sorted(set(self._teams.values()))
                        if t != self._smuggle["team"])
        if self._waves is not None:
            return next(t for t in sorted(set(self._teams.values()))
                        if t != self._waves["team"])
        return min(self._teams.values())

    @staticmethod
    def _new_metrics() -> dict:
        return {"kills": 0, "kill_times": [], "kills_by_weapon": {}, "shots": {},
                "fleet_hp_lost": 0.0, "fleet_healed": 0.0, "fleet_lost": 0,
                "damage_dealt": 0.0, "friendly_fire": 0.0, "boardings": 0}

    def _update_metrics(self, res: dict) -> None:
        mt, w = self._metrics, self._world
        fleet = self._fleet_team()
        for a, d in res["damage_taken"].items():
            if w.ships[a].team == fleet:
                mt["fleet_hp_lost"] += d
            else:
                mt["damage_dealt"] += d
        mt["fleet_healed"] += sum(s.healed for s in w.ships.values() if s.team == fleet)
        for ev in res["events"]:
            t = ev["type"]
            ag = ev.get("agent")
            if t == "boarded":
                if ag in w.ships and w.ships[ag].team == fleet:
                    mt["boardings"] += 1
                if self._escort and ag == self._escort["freighter"]:
                    self._escort["lost_how"] = "freighter_boarded"
                continue
            if t == "hit":
                by, on = ev.get("by"), ev.get("on")
                if (by in w.ships and on in w.ships and by != on
                        and w.ships[by].team == fleet and w.ships[on].team == fleet):
                    mt["friendly_fire"] += ev.get("damage", 0.0)
                continue
            if t == "sink":
                if w.ships[ag].team == fleet:
                    mt["fleet_lost"] += 1
                    continue
                mt["kills"] += 1
                mt["kill_times"].append(round(w.t, 2))
                k = ev.get("weapon") or ev.get("battery") or ev.get("cause") or "main"
                mt["kills_by_weapon"][k] = mt["kills_by_weapon"].get(k, 0) + 1
            elif ag in w.ships and w.ships[ag].team == fleet and t in (
                    "fire", "missile_launch", "torpedo_launch", "depth_charge", "asw_rocket"):
                k = (ev.get("battery") or "main") if t == "fire" else t.replace("_launch", "")
                mt["shots"][k] = mt["shots"].get(k, 0) + 1

    def metrics(self) -> Optional[dict]:
        """Fleet / wave efficiency so far: kills, seconds per kill, kills by
        weapon, shots fired per kind (one per shell / missile / torpedo /
        charge), shots per kill, fleet HP lost / healed, ships lost."""
        if self._metrics is None:
            return None
        mt = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v)
              for k, v in self._metrics.items()}
        k = mt["kills"]
        t = self._world.t
        mt["time_s"] = round(t, 2)
        mt["s_per_kill"] = round(t / k, 2) if k else None
        total_shots = sum(mt["shots"].values())
        mt["shots_total"] = total_shots
        mt["shots_per_kill"] = round(total_shots / k, 2) if k else None
        for key in ("fleet_hp_lost", "fleet_healed", "damage_dealt", "friendly_fire"):
            mt[key] = round(mt[key], 1)
        if self._escort:
            f = self._escort["freighter"]
            fs = self._world.ships[f]
            mt["escort"] = {"freighter_hp": round(fs.hp, 1), "freighter_max": fs.max_hp,
                            "arrived": (not fs.dead) and self.in_port(f),
                            "lost": fs.dead, "lost_how": (self._escort["lost_how"]
                                                          or ("freighter_sunk" if fs.dead
                                                              else None)),
                            "escort_time": round(t, 2)}
        if self._smuggle is not None:
            sm = self._smuggle
            mt["smuggle"] = {"leaks": len(sm["leaks"]), "max_leaks": sm["max_leaks"],
                             "intercepted": len(sm["sunk"]), "total": len(sm["ships"]),
                             "leak_list": list(sm["leaks"]), "sunk_list": list(sm["sunk"]),
                             "skiffs_launched": sm["skiffs_launched"],
                             "skiffs_sunk": sm["skiffs_sunk"], "no_slot": sm["no_slot"]}
            rd = sm["raid"]
            if rd is not None:
                ls = self._world.ships[rd["lair"]]
                mt["smuggle"]["raid"] = {
                    "lair_hp": round(max(0.0, ls.hp), 1), "lair_max": ls.max_hp,
                    "lair_dead_t": rd["dead_t"], "lair_skiffs": rd["launched"],
                    "steam_sunk": sum(self._world.ships[a].dead for a in rd["steam"]),
                    "steam_total": len(rd["steam"])}
        if self._waves is not None:
            wv = self._waves
            mt["waves"] = {"wave": wv["wave"], "spawned": wv["spawned"],
                           "total": wv["total"], "killed": wv["killed"],
                           "cleared": wv["killed"] >= wv["total"]}
        return mt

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
            "waves": ({k: v for k, v in self._waves.items() if k != "slots"}
                      if self._waves else None),
            "seed": self._match_seed,
            "wind": round(self._world.wind, 4),
            "escort": ({"freighter": self._escort["freighter"],
                        "port": list(self._escort["port"])} if self._escort else None),
            "smuggle": ({"zone": list(self._smuggle["zone"]),
                         "max_leaks": self._smuggle["max_leaks"],
                         "ships": dict(self._smuggle["ships"]),
                         "team": self._smuggle["team"],
                         "duel": self._smuggle["duel"],
                         "raid": ({"lair": self._smuggle["raid"]["lair"],
                                   "steam": self._smuggle["raid"]["steam"]}
                                  if self._smuggle["raid"] else None)}
                        if self._smuggle else None),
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
            if s.point_defense:     # point-defence interceptors left (柯基号)
                ships[-1]["int_left"] = s.interceptors_left
            if s.has_vls:           # seconds until the next missile / interceptor
                ships[-1]["vls"] = round(s.vls_left, 2)
                ships[-1]["intercept"] = round(s.intercept_left, 2)
            if s.submarine:         # under water / switching / nuke preparation
                ships[-1]["submerged"] = s.submerged
                ships[-1]["dive"] = round(s.dive_t, 2)
                ships[-1]["dive_dir"] = s.dive_dir
                ships[-1]["nuke_prep"] = round(s.nuke_prep_t, 2)
                ships[-1]["nukes"] = s.nukes_left
                if s.emp_left > 0:
                    ships[-1]["emps"] = s.emp_left
                if s.quiet:
                    ships[-1]["quiet"] = True
            if s.emp_t > 0.0:       # disabled by an EMP pulse: s left
                ships[-1]["emp"] = round(s.emp_t, 2)
            if s.air_wing or s.aew:  # carrier: deck ready / rearming, lost, AEW up
                ships[-1]["air"] = [s.deck_ready, len(s.rearm), s.planes_lost,
                                    int(s.aew_up), round(s.aew_t, 1), s.air_cmd,
                                    {"antiship": "A", "asw": "S", "fighter": "F",
                                     "torpedo": "T", "attack": "K"}[s.air_loadout]]
            if s.bs is not None:    # broadsides: s until port / starboard are loaded
                ships[-1]["bs"] = [round(t, 1) for t in s.bs_left]
            if s.boarding and s.board_t:   # boarding in progress: s alongside the prize
                ships[-1]["board"] = round(max(s.board_t.values()), 2)
            if s.light_arms:        # skiff: RPGs left
                ships[-1]["rpg"] = s.rpg_left
            if s.v2_head:           # 狗子号 v2: big launchers, smoke left
                ships[-1]["big"] = [round(t, 1) for t in s.big_left]
                ships[-1]["smoke"] = s.smoke_left
            if s.sam_stock:         # refit2: SAMs left
                ships[-1]["sam"] = s.sam_left
            if s.helo:              # refit2 helicopter: 1 up / 0 deck / -1 lost
                ships[-1]["helo"] = -1 if s.helo_lost else int(s.helo_up)
            if any(s.mg_down) or any(t > 30.0 for t in s.ciws_left):   # shot-up AA mounts
                ships[-1]["aa_out"] = [sum(1 for t in s.mg_down if t > 0.0),
                                       sum(1 for t in s.ciws_left if t > 30.0)]
            if s.asw:               # ASW kit cooldowns + active-ping reveal time
                ships[-1]["ping_cd"] = round(s.ping_cd, 2)
                ships[-1]["ping_t"] = round(s.ping_t, 2)
                ships[-1]["dc_cd"] = round(s.dc_cd, 2)
                ships[-1]["rocket_cd"] = round(s.rocket_cd, 2)
        shells = [
            {"owner": sh.owner, "x": round(sh.x, 2), "y": round(sh.y, 2),
             "vx": round(sh.vx, 2), "vy": round(sh.vy, 2),
             "tx": round(sh.tx, 2), "ty": round(sh.ty, 2),
             **({"b": sh.battery} if sh.battery in ("rpg", "ak", "mg") else {})}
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
        # aircraft: [id, owner, kind (s strike / a AEW / h helicopter), x, y, heading, state
        # (o out / h home / r orbit), ammo aboard, loadout (A anti-ship / S
        # anti-sub / F fighter / T torpedo bomber / K attack plane)]
        planes = [[p.id, p.owner, p.kind[0], round(p.x, 1), round(p.y, 1),
                   round(p.heading, 2), p.state[0] if p.state != "orbit" else "r", p.missiles,
                   {"antiship": "A", "asw": "S", "fighter": "F", "torpedo": "T",
                    "attack": "K"}.get(p.loadout, "A")]
                  for p in w.planes]
        return {"i": i, "t": round(w.t, 3), "ships": ships, "shells": shells,
                **({"planes": planes} if planes else {}),
                "torpedoes": torpedoes, "missiles": missiles, "events": events,
                "charges": [{"id": c.id, "owner": c.owner, "kind": c.kind,
                             "x": round(c.x, 2), "y": round(c.y, 2),
                             "sx": round(c.sx, 2), "sy": round(c.sy, 2),
                             "t_left": round(c.t_left, 2)} for c in w.charges],
                "decoys": [{"id": dc.id, "owner": dc.owner, "x": round(dc.x, 2),
                            "y": round(dc.y, 2), "r": dc.radius,
                            "t_left": round(dc.t_left, 2)} for dc in w.decoys],
                "atts": [{"id": at.id, "owner": at.owner, "x": round(at.x, 2),
                          "y": round(at.y, 2)} for at in w.atts],
                "smokes": [{"id": sm.id, "owner": sm.owner, "x": round(sm.x, 2),
                            "y": round(sm.y, 2), "r": sm.radius,
                            "t_left": round(sm.t_left, 2)} for sm in w.smokes]}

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
