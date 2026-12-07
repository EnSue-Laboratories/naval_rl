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
    e = w.ships[w.nearest_enemy(me)]      # 1v1: the other ship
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


def torpedo_sub_env(env, me: str, memo: dict) -> np.ndarray:
    """``torpedo_sub`` inside ``env``, with the east-side input mirroring
    pre-applied (see ``steam_captain_env``)."""
    a = torpedo_sub(env._world, me, memo)
    if env._mirror.get(me):
        a = a.copy()
        a[1] = 2 - a[1]
        a[2] = 2 - a[2]
    return a


def torpedo_sub(w, me: str, memo: dict) -> np.ndarray:
    """猫猫号's scripted captain: stay submerged, close in on what the sonar
    hears and fire torpedoes. Uses only what the sub can see (sonar while
    submerged). In contact: steer and train the periscope (turret) on the
    enemy's lead point, full speed until ~160 px, launch a torpedo whenever
    the bearing is within 0.2 rad and the range under 330 px. Out of contact:
    head for where it last heard the enemy, else the map centre."""
    s = w.ships[me]
    en = w.nearest_enemy(me)              # 1v1: the other ship
    e = w.ships[en]
    n = len(ACTION_SHAPE)
    d = math.hypot(e.x - s.x, e.y - s.y)
    if not e.dead and w.can_see(me, en):
        memo["seen"] = (e.x, e.y)
        t = d / max(w.cfg.torpedo_speed, 1e-6)
        tx, ty = e.x + e.vx * t, e.y + e.vy * t
        contact = True
    else:
        tx, ty = memo.get("seen", (w.cfg.map_size / 2.0, w.cfg.map_size / 2.0))
        if math.hypot(tx - s.x, ty - s.y) < 30.0:
            memo.pop("seen", None)
        contact = False
    want = math.atan2(ty - s.y, tx - s.x)
    dh = (want - s.heading + math.pi) % (2 * math.pi) - math.pi
    dt_ = (want - s.turret + math.pi) % (2 * math.pi) - math.pi
    turn = 0 if dh > 0.05 else (2 if dh < -0.05 else 1)
    tur = 0 if dt_ > 0.03 else (2 if dt_ < -0.03 else 1)
    thr = 2 if (not contact or d > 160.0) else 1
    launch = 1 if (contact and d < 330.0 and abs(dt_) < 0.2) else 0
    a = [thr, turn, tur, 0, 1, launch] + [0] * (n - 6)     # fire=1: stay submerged
    return np.array(a, dtype=np.int64)


def asw_hunter_env(env, me: str, memo: dict) -> np.ndarray:
    """``asw_hunter`` inside ``env``, with the east-side input mirroring
    pre-applied (see ``steam_captain_env``)."""
    a = asw_hunter(env._world, me, memo)
    if env._mirror.get(me):
        a = a.copy()
        a[1] = 2 - a[1]
        a[2] = 2 - a[2]
    return a


def asw_hunter(w, me: str, memo: dict) -> np.ndarray:
    """柯基号's scripted ASW captain (uses only what it detects: passive sonar,
    its own pings, radar for surfaced ships, its sonar for torpedoes).
    No contact for 3 s: active ping. Steer for the last contact (else the
    map centre), zig-zagging while closing so the sub's torpedo leads miss;
    an incoming torpedo that would pass close: turn parallel to it (comb the
    track). In contact with a submerged sub: turret on it, ASW rockets at
    140..320 px, run over it and roll a depth charge when the stern passes,
    a torpedo whenever a beam tube bears on the lead point; the gun on a
    surfaced enemy."""
    s = w.ships[me]
    en = w.nearest_enemy(me)              # 1v1: the other ship
    e = w.ships[en]
    cfg = w.cfg
    n = len(ACTION_SHAPE)
    contact = (not e.dead) and w.can_see(me, en)
    if contact:
        memo["seen"] = (e.x, e.y)
        memo["seen_t"] = w.t
        tx, ty = e.x, e.y
    else:
        tx, ty = memo.get("seen", (cfg.map_size / 2.0, cfg.map_size / 2.0))
        if math.hypot(tx - s.x, ty - s.y) < 30.0:
            memo.pop("seen", None)
    d = math.hypot(tx - s.x, ty - s.y)
    bearing = math.atan2(ty - s.y, tx - s.x)

    def wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    # steering: zig-zag while searching / closing; in contact with a
    # submerged sub, circle it at ORBIT px with it on the beam (rockets reach,
    # a beam tube bears, and the sub's straight-line torpedo leads miss)
    ORBIT = 290.0
    side = memo.setdefault("side", 1.0 if (hash(me) + int(s.x)) % 2 else -1.0)
    if contact and e.submerged:
        k = max(-0.7, min(0.7, (d - ORBIT) / 120.0))
        want = bearing + side * (math.pi / 2 - k)
    else:
        want = bearing + 0.6 * (1.0 if math.sin(w.t * 0.9) >= 0.0 else -1.0)
    # torpedo evasion: comb the track of one that would pass within 40 px
    for tp in w.torpedoes:
        if tp.owner == me:
            continue
        rx, ry = s.x - tp.x, s.y - tp.y
        if math.hypot(rx, ry) > s.torpedo_detect(cfg):
            continue
        ux, uy = math.cos(tp.heading), math.sin(tp.heading)
        ahead = rx * ux + ry * uy
        if ahead > 0.0 and abs(rx * uy - ry * ux) < 40.0:
            alt = tp.heading if abs(wrap(tp.heading - s.heading)) < math.pi / 2 \
                else tp.heading + math.pi
            want = alt
            break
    dh = wrap(want - s.heading)
    turn = 0 if dh > 0.05 else (2 if dh < -0.05 else 1)
    # turret: on the target (lead point for torpedoes beyond 200 px)
    aimx, aimy = tx, ty
    if contact and d > 200.0:
        t = d / max(cfg.torpedo_speed, 1e-6)
        aimx, aimy = e.x + e.vx * t, e.y + e.vy * t
    aim_b = math.atan2(aimy - s.y, aimx - s.x)
    dt_ = wrap(aim_b - s.turret)
    tur = 0 if dt_ > 0.03 else (2 if dt_ < -0.03 else 1)
    thr = 2
    lv, fire, launch, cmd = 0, 0, 0, 0
    if contact and e.submerged:
        sx = s.x - math.cos(s.heading) * s.hull_half_len
        sy = s.y - math.sin(s.heading) * s.hull_half_len
        if math.hypot(e.x - sx, e.y - sy) < 50.0 and s.dc_cd <= 0.0:
            cmd = 2
        elif 140.0 < d < 320.0 and abs(wrap(bearing - s.turret)) < 0.12 and s.rocket_cd <= 0.0:
            cmd = 3
            lv = int(np.argmin([abs(cfg.rocket_range * f - d)
                                for f in cfg.range_level_factors]))
    elif contact:                       # surfaced enemy: the gun
        lv = int(np.argmin([abs(r - d) for r in s.shell_ranges]))
        fire = 1 if (abs(dt_) < 0.08 and d <= s.max_range + 30.0) else 0
    if contact and 80.0 < d < 600.0 and abs(dt_) < 0.15:
        k, off = s.best_tube(cfg)
        if k >= 0 and off <= math.radians(cfg.torpedo_arc_deg):
            launch = 1
    if cmd == 0 and s.ping_cd <= 0.0 and w.t - memo.get("seen_t", -1e9) > 3.0:
        cmd = 1                         # nothing heard lately: active ping
    a = [thr, turn, tur, lv, fire, launch, cmd] + [0] * (n - 7)
    return np.array(a[:n], dtype=np.int64)


SCRIPTED_BY_CLASS = {"steam": steam_captain_env, "submarine": torpedo_sub_env,
                     "destroyer": asw_hunter_env}


def scripted_env(env, me: str, memo: dict) -> np.ndarray:
    """The scripted captain for ``me``'s ship class (steam captain, torpedo
    sub, ASW hunter); other classes hold."""
    fn = SCRIPTED_BY_CLASS.get(env._world.ships[me].ship_class)
    if fn is None:
        return np.array([1, 1, 1] + [0] * (len(ACTION_SHAPE) - 3), dtype=np.int64)
    return fn(env, me, memo)
