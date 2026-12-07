"""Scripted (non-learning) captains, usable as opponents in eval and training."""
from __future__ import annotations

import math

import numpy as np

from .env import ACTION_SHAPE


def steam_captain_env(env, me: str, memo: dict) -> np.ndarray:
    """``steam_captain`` for a ship inside ``env``: the env mirrors the turn /
    turret inputs of a ship that starts in the east (so policies always see
    "start west"), but the captain thinks in world coordinates, so pre-flip
    them and the env's mirroring flips them back."""
    a = steam_captain(env._world, me, memo)
    if env._mirror.get(me):
        a = a.copy()
        a[1] = 2 - a[1]
        a[2] = 2 - a[2]
    return a


def steam_captain(w, me: str, memo: dict) -> np.ndarray:
    """蒸汽战列舰's scripted captain: only what it can see (eyes, no radar).
    In sight: steer at the enemy, train the turrets on it, pick the range
    level nearest the distance and fire when on target. Out of sight: steam
    towards where it last saw the enemy, else the map centre."""
    s = w.ships[me]
    e = next(x for k, x in w.ships.items() if k != me)
    d = math.hypot(e.x - s.x, e.y - s.y)
    n = len(ACTION_SHAPE)
    if not e.dead and d <= s.sight(w.cfg):
        memo["seen"] = (e.x, e.y)
        tx, ty = e.x + e.vx * d / s.shell_speed, e.y + e.vy * d / s.shell_speed
    else:
        tx, ty = memo.get("seen", (w.cfg.map_size / 2.0, w.cfg.map_size / 2.0))
        if math.hypot(tx - s.x, ty - s.y) < 30.0:
            memo.pop("seen", None)
        want = math.atan2(ty - s.y, tx - s.x)
        dh = (want - s.heading + math.pi) % (2 * math.pi) - math.pi
        turn = 0 if dh > 0.05 else (2 if dh < -0.05 else 1)
        return np.array([2, turn, 1] + [0] * (n - 3), dtype=np.int64)
    want = math.atan2(ty - s.y, tx - s.x)
    dh = (want - s.heading + math.pi) % (2 * math.pi) - math.pi
    turn = 0 if dh > 0.05 else (2 if dh < -0.05 else 1)
    dt_ = (want - s.turret + math.pi) % (2 * math.pi) - math.pi
    tur = 0 if dt_ > 0.03 else (2 if dt_ < -0.03 else 1)
    aim = math.hypot(tx - s.x, ty - s.y)
    lv = int(np.argmin([abs(r - aim) for r in s.shell_ranges]))
    fire = 1 if (abs(dt_) < 0.08 and aim <= s.shell_ranges[-1] + 30.0) else 0
    return np.array([2, turn, tur, lv, fire] + [0] * (n - 5), dtype=np.int64)
