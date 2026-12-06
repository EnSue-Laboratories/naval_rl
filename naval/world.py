"""Deterministic match simulation: ships, turrets, shells, islands, damage.

All randomness (shell spread) is drawn from a single ``numpy.random.Generator``
passed in at construction, so a fixed seed + fixed action stream fully
determines the match.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np

from .config import MatchConfig, SHELL_RADIUS
from .loadout import Loadout

#: (throttle, turn, turret, range_level, fire) — "hold everything"
HOLD_ACTION = (1, 1, 1, 0, 0)


@dataclass
class Shell:
    owner: str
    x: float
    y: float
    vx: float
    vy: float
    age: float = 0.0


class Ship:
    __slots__ = (
        "agent", "x", "y", "vx", "vy", "heading", "turret",
        "hp", "max_hp", "thrust", "turret_rate", "shell_speeds",
        "reload_time", "reload_t", "dead",
        "throttle_in", "turn_in", "turret_in", "range_level",
    )

    def __init__(self, agent: str, stats: Dict, x: float, y: float, heading: float):
        self.agent = agent
        self.x, self.y = x, y
        self.vx = self.vy = 0.0
        self.heading = heading
        self.turret = heading          # independent turret heading
        self.max_hp = stats["max_hp"]
        self.hp = stats["max_hp"]
        self.thrust = stats["thrust"]
        self.turret_rate = stats["turret_rate"]
        self.shell_speeds: Tuple[float, ...] = stats["shell_speeds"]
        self.reload_time = stats["reload_s"]
        self.reload_t = 0.0
        self.dead = False
        # per-tick action inputs (replayed + kept consistent within a tick)
        self.throttle_in = 1
        self.turn_in = 1
        self.turret_in = 1
        self.range_level = 0


class World:
    def __init__(self, cfg: MatchConfig, loadouts: Dict[str, Loadout],
                 rng: np.random.Generator, spawns: Dict[str, Tuple[Tuple[float, float], float]]):
        self.cfg = cfg
        self.rng = rng
        self.t = 0.0
        self.shells: List[Shell] = []
        self.event_log: List[dict] = []
        self.ships: Dict[str, Ship] = {}
        for a, lo in loadouts.items():
            (sx, sy), sh = spawns[a]
            self.ships[a] = Ship(a, lo.stats(cfg), sx, sy, sh)

    # ------------------------------------------------------------------
    def step(self, actions: Dict[str, np.ndarray]) -> Dict:
        """Advance one tick. Returns events / damage bookkeeping / new deaths."""
        cfg = self.cfg
        dt = cfg.dt
        events: List[dict] = []
        newly_dead: Set[str] = set()
        dealt = {a: 0.0 for a in self.ships}
        taken = {a: 0.0 for a in self.ships}

        # --- turret rotation, reload, firing (pre-move positions) ---
        for a, s in self.ships.items():
            if s.dead:
                continue
            act = _norm_action(actions.get(a))
            s.throttle_in, s.turn_in, s.turret_in, s.range_level, fire = act
            level = min(s.range_level, len(s.shell_speeds) - 1)
            s.range_level = level
            if s.turn_in == 0:
                s.heading += cfg.ship_turn_rate * dt
            elif s.turn_in == 2:
                s.heading -= cfg.ship_turn_rate * dt
            if s.turret_in == 0:
                s.turret += s.turret_rate * dt
            elif s.turret_in == 2:
                s.turret -= s.turret_rate * dt
            s.reload_t += dt
            if fire == 1 and s.reload_t >= s.reload_time:
                enemy = self._living_enemy(a)
                dist = (math.hypot(enemy.x - s.x, enemy.y - s.y)
                        if enemy is not None else cfg.radar_range)
                spread = (cfg.base_spread
                          + cfg.spread_per_px * dist
                          + (cfg.turn_spread_penalty if s.turret_in in (0, 2) else 0.0))
                err = float(self.rng.normal(0.0, spread))
                ang = s.turret + err
                sp = s.shell_speeds[level]
                off = cfg.ship_radius * 1.2
                mx = s.x + math.cos(ang) * off
                my = s.y + math.sin(ang) * off
                self.shells.append(Shell(a, mx, my, sp * math.cos(ang), sp * math.sin(ang)))
                s.reload_t = 0.0
                events.append({"type": "fire", "agent": a, "level": level,
                               "x": mx, "y": my, "spread": round(spread, 5),
                               "err": round(err, 5)})
        self._step_shells(dt, events, dealt, taken, newly_dead)
        self._step_ships(dt)
        self.t += dt
        self.event_log.extend(events)
        return {"events": events, "damage_dealt": dealt,
                "damage_taken": taken, "newly_dead": newly_dead}

    # ------------------------------------------------------------------
    def _living_enemy(self, a: str):
        for t, ts in self.ships.items():
            if t != a and not ts.dead:
                return ts
        return None

    def _step_shells(self, dt: float, events: List[dict], dealt: Dict[str, float],
                     taken: Dict[str, float], newly_dead: Set[str]) -> None:
        cfg = self.cfg
        keep: List[Shell] = []
        for sh in self.shells:
            sh.x += sh.vx * dt
            sh.y += sh.vy * dt
            sh.age += dt
            if not (0.0 <= sh.x <= cfg.map_size and 0.0 <= sh.y <= cfg.map_size):
                events.append({"type": "miss", "agent": sh.owner,
                               "x": sh.x, "y": sh.y})
                continue
            exploded = False
            for ix, iy, ir in cfg.islands:
                if math.hypot(sh.x - ix, sh.y - iy) < ir + SHELL_RADIUS:
                    events.append({"type": "splash", "agent": sh.owner,
                                   "x": sh.x, "y": sh.y})
                    exploded = True
                    break
            if not exploded:
                for t_a, ts in self.ships.items():
                    if t_a == sh.owner or ts.dead:
                        continue
                    if math.hypot(sh.x - ts.x, sh.y - ts.y) < cfg.ship_radius + SHELL_RADIUS:
                        dealt[sh.owner] += cfg.shell_damage
                        taken[t_a] += cfg.shell_damage
                        ts.hp -= cfg.shell_damage
                        events.append({"type": "hit", "by": sh.owner, "on": t_a,
                                       "damage": cfg.shell_damage, "x": sh.x, "y": sh.y})
                        if ts.hp <= 0.0:
                            ts.hp = 0.0
                            ts.dead = True
                            newly_dead.add(t_a)
                            events.append({"type": "sink", "agent": t_a,
                                           "by": sh.owner, "x": ts.x, "y": ts.y})
                        exploded = True
                        break
            if not exploded and sh.age < cfg.shell_max_flight_s:
                keep.append(sh)
        self.shells = keep

    def _step_ships(self, dt: float) -> None:
        cfg = self.cfg
        for s in self.ships.values():
            if s.dead:
                continue
            if s.throttle_in == 2:
                force = s.thrust
            elif s.throttle_in == 0:
                force = -s.thrust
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


def _norm_action(act) -> Tuple[int, int, int, int, int]:
    """Coerce a raw action (array-like of 5 ints) into the legal 5-tuple."""
    if act is None:
        return HOLD_ACTION
    v = [int(x) for x in act]
    return (min(v[0], 2), min(v[1], 2), min(v[2], 2), min(v[3], 3), min(v[4], 1))
