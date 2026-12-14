"""Scripted (non-learning) captains, usable as opponents in eval and training."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .env import ACTION_SHAPE


def lane_clear(w, me: str, bearing: float, length: Optional[float] = None,
               pad: float = 40.0, target: Optional[str] = None) -> bool:
    """No friendly surface hull lies along a torpedo run on ``bearing`` (the
    whole run, cfg.torpedo_max_run, by default; friendly fire is on), and
    the target is not tangled with an ally (within 120 px of one):
    scripted captains hold fire rather than torpedo their own side."""
    s = w.ships[me]
    if length is None:
        length = w.cfg.torpedo_max_run
    if target is not None and target in w.ships:
        t = w.ships[target]
        for k, o in w.ships.items():
            if (k != me and not o.dead and o.team == s.team and not o.submerged
                    and math.hypot(o.x - t.x, o.y - t.y) < 120.0):
                return False
    c, sn = math.cos(bearing), math.sin(bearing)
    for k, o in w.ships.items():
        if k == me or o.dead or o.team != s.team or o.submerged:
            continue
        dx, dy = o.x - s.x, o.y - s.y
        along = dx * c + dy * sn
        if 0.0 < along < length and abs(-dx * sn + dy * c) < o.hull_half_len + pad:
            return False
    return True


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
        tx, ty = search_target(w, me, memo)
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
        t = d / max(w.cfg.torpedo_speed * s.torp_speed_mult, 1e-6)
        tx, ty = e.x + e.vx * t, e.y + e.vy * t
        contact = True
    else:
        tx, ty = search_target(w, me, memo)
        contact = False
    want = math.atan2(ty - s.y, tx - s.x)
    dh = (want - s.heading + math.pi) % (2 * math.pi) - math.pi
    dt_ = (want - s.turret + math.pi) % (2 * math.pi) - math.pi
    turn = 0 if dh > 0.05 else (2 if dh < -0.05 else 1)
    tur = 0 if dt_ > 0.03 else (2 if dt_ < -0.03 else 1)
    thr = 2 if (not contact or d > 160.0) else 1
    launch = 1 if (contact and d < 330.0 and abs(dt_) < 0.2
                   and lane_clear(w, me, s.turret, target=en)) else 0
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
    a torpedo whenever a beam tube bears on the lead point; the guns on a
    surfaced enemy, which it also attacks with torpedo runs (circling it
    beam-on at ~330 px so the quad launchers bear)."""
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
        tx, ty = search_target(w, me, memo)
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
    elif contact and d < 520.0:
        # surface strike (wpd option 2): a torpedo run — hold the target on
        # the beam at ~TORP_RUN px so a quad launcher bears, guns firing
        TORP_RUN = 330.0
        k = max(-0.7, min(0.7, (d - TORP_RUN) / 120.0))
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
        if k >= 0 and off <= math.radians(cfg.torpedo_arc_deg) \
                and lane_clear(w, me, s.turret, target=en):
            launch = 1
    if cmd == 0 and s.ping_cd <= 0.0 and w.t - memo.get("seen_t", -1e9) > 3.0:
        cmd = 1                         # nothing heard lately: active ping
    a = [thr, turn, tur, lv, fire, launch, cmd] + [0] * (n - 7)
    return np.array(a[:n], dtype=np.int64)


# ---------------------------------------------------------------------------
# search (wpd: 附近没敌人就去找): a memo-based sweep over unvisited cells
# ---------------------------------------------------------------------------
SEARCH_CELLS = 6


def search_target(w, me: str, memo: dict):
    """Where to go when nothing is in contact: the last place the enemy was
    seen (once), else the nearest map cell (SEARCH_CELLS^2 grid) this ship
    has not passed through yet, else the map centre."""
    s = w.ships[me]
    m = w.cfg.map_size
    cell = m / SEARCH_CELLS
    grid = memo.setdefault("visited", set())
    grid.add((min(SEARCH_CELLS - 1, int(s.x / cell)), min(SEARCH_CELLS - 1, int(s.y / cell))))
    if "seen" in memo:
        tx, ty = memo["seen"]
        if math.hypot(tx - s.x, ty - s.y) >= 40.0:
            return tx, ty
        memo.pop("seen", None)
    free = [(i, j) for i in range(SEARCH_CELLS) for j in range(SEARCH_CELLS)
            if (i, j) not in grid]
    if not free:
        grid.clear()
        return m / 2.0, m / 2.0
    i, j = min(free, key=lambda c: math.hypot((c[0] + 0.5) * cell - s.x,
                                              (c[1] + 0.5) * cell - s.y))
    return (i + 0.5) * cell, (j + 0.5) * cell


def _mirror_inputs(env, me, a):
    if env._mirror.get(me):
        a = a.copy()
        a[1] = 2 - a[1]
        a[2] = 2 - a[2]
    return a




def adaptive_sub_env(env, me: str, memo: dict) -> np.ndarray:
    """``adaptive_sub`` inside ``env``, east-side mirroring pre-applied."""
    return _mirror_inputs(env, me, adaptive_sub(env._world, me, memo))


def threat_range(w, o) -> float:
    """See ``World.threat_range``: how far ``o`` can see and hit a surfaced sub."""
    return w.threat_range(o)


def missile_ship(o) -> bool:
    """Radar + missile ships (battleship, cruiser, a surfaced enemy sub's
    VLS): a surfaced submarine is a dead submarine near them — stay down."""
    return o.has_vls and o.vls_cells > 0 and not o.submarine


SUB_MARGIN = 60.0              # px beyond an enemy's threat range to stand off
SUB_MIN_STANDOFF = 340.0       # px: outside the 300 px missile minimum range


def adaptive_sub(w, me: str, memo: dict) -> np.ndarray:
    """猫猫号 that picks its fight by what can see and hit her (wpd):
    against radar + missile ships (battleship, cruiser) she is the torpedo
    sub (stays submerged, torpedoes up close). Against everything else she
    SURFACES only where no known enemy can see or hit her — distance >
    its threat range (sight: radar / eyes / telescope, or its gun /
    broadside reach) + a margin — stands off there (e.g. ~660 px from a
    柯基号: her 700 radar sees it, its 600 radar doesn't see her; ~360 px
    from a pirate whose lookouts see 300) and fires missile salvos sized
    to the target's HP. Any such enemy closer than that: dive and
    torpedo. No contact: sweep the map (surfaced only if the last enemy
    she identified was not a missile ship)."""
    s = w.ships[me]
    en = w.nearest_enemy(me)
    e = w.ships[en]
    cfg = w.cfg
    n = len(ACTION_SHAPE)
    if s.torp_homing and "guess" not in memo:     # refit: start towards the far side
        memo["guess"] = True                      # (where a duel enemy spawns)
        memo.setdefault("seen", (cfg.map_size - s.x, s.y))
    contact = (not e.dead) and w.can_see(me, en)
    if contact:
        memo["cls"] = e.ship_class
        memo["missile_foe"] = missile_ship(e)
        memo["seen"] = (e.x, e.y)
    if not contact:
        if s.torp_homing and memo.get("combo") in ("up", "nuke"):
            return refit_hunter(w, me, memo)          # mid-combo: keep at it
        tx, ty = search_target(w, me, memo)
        thr, turn = _steer(s, tx, ty, stop_r=10.0)
        dive = 1 if memo.get("missile_foe", True) else 0
        # refit: search quietly under water (heard only within 300 px)
        thr = quiet_throttle(s, w.cfg.drag) if (s.torp_homing and dive) else 2
        return np.array([thr, turn, 1, 0, dive] + [0] * (n - 5), dtype=np.int64)
    known = [o for k, o in w.ships.items()
             if o.team != s.team and not o.dead and w.can_see(me, k)]
    if any(missile_ship(o) for o in known) and s.torp_homing:
        return refit_hunter(w, me, memo)          # 猫猫号 refit: quiet stalker + EMP / nuke
    if any(missile_ship(o) for o in known):
        a = torpedo_sub(w, me, memo)
        if a is not None:
            return a

    def margin(o):
        return math.hypot(o.x - s.x, o.y - s.y) - threat_range(w, o)

    danger = min(known, key=margin)
    if margin(danger) < SUB_MARGIN * 0.5 and not s.surfaced_steady:
        # someone could see / hit her on the surface: stay down, open the
        # range from the closest threat, torpedo whatever bears
        a = torpedo_sub(w, me, memo)
        away = math.atan2(s.y - danger.y, s.x - danger.x)
        tx, ty = s.x + 150.0 * math.cos(away), s.y + 150.0 * math.sin(away)
        m = cfg.map_size
        tx, ty = min(max(tx, 40.0), m - 40.0), min(max(ty, 40.0), m - 40.0)
        thr, turn = _steer(s, tx, ty, stop_r=10.0)
        if a is None:
            a = np.array([thr, turn, 1, 0, 1] + [0] * (n - 5), dtype=np.int64)
        else:
            a = a.copy()
            a[0], a[1], a[4] = thr, turn, 1
        return a
    # nobody can see / hit her up here: surface, stand off, missiles (+ torpedoes)
    stand = max(SUB_MIN_STANDOFF, threat_range(w, e) + SUB_MARGIN)
    stand = min(stand, s.radar_range - 30.0) if s.radar_range > 0 else stand
    d = math.hypot(e.x - s.x, e.y - s.y)
    away = math.atan2(s.y - danger.y, s.x - danger.x) if margin(danger) < SUB_MARGIN \
        else math.atan2(s.y - e.y, s.x - e.x)
    if margin(danger) < SUB_MARGIN or d < stand - 40.0:     # open the range
        tx, ty = s.x + 150.0 * math.cos(away), s.y + 150.0 * math.sin(away)
    elif d > stand + 80.0:                                   # close in
        tx, ty = e.x, e.y
    else:                                                    # circle at the standoff
        tx = e.x + stand * math.cos(away + 0.5)
        ty = e.y + stand * math.sin(away + 0.5)
    m = cfg.map_size
    tx, ty = min(max(tx, 40.0), m - 40.0), min(max(ty, 40.0), m - 40.0)
    thr, turn = _steer(s, tx, ty, stop_r=10.0)
    t = d / max(cfg.torpedo_speed, 1e-6)
    want = math.atan2(e.y + e.vy * t - s.y, e.x + e.vx * t - s.x)
    dt_ = (want - s.turret + math.pi) % (2 * math.pi) - math.pi
    tur = 0 if dt_ > 0.03 else (2 if dt_ < -0.03 else 1)
    msl = 0
    level = 0
    if s.surfaced_steady:
        need = max(1, int(math.ceil(max(e.hp, 1.0) / max(s.missile_damage, 1.0))) + 1)
        opts = list(cfg.salvo_options)
        k = next((i for i, o in enumerate(opts) if o >= need), len(opts) - 1)
        msl = k + 1
        # refit: EMP first at a target with point defence, the salvo once
        # its interceptors / Phalanx are down (or the EMP was shot down)
        guard = ((e.has_vls and e.interceptors) or e.point_defense
                 or e.ciws_missile_p > 0.0)
        if s.emp_left > 0 and guard and 320.0 <= d <= s.radar_range:
            level, msl = 3, 0
            memo["emp_t"] = w.t
        elif (memo.get("emp_t") is not None and e.emp_t <= 0.0
              and w.t - memo["emp_t"] < 6.0
              and any(m.kind == "emp" and m.owner == me for m in w.missiles)):
            msl = 0                                   # EMP still in the air: wait
    launch = 1 if (d < 600.0 and abs(dt_) < 0.2
                   and lane_clear(w, me, s.turret, target=en)) else 0
    return np.array([thr, turn, tur, level, 0, launch, msl] + [0] * (n - 7), dtype=np.int64)


def quiet_throttle(s, drag: float, hold: float = 0.5) -> int:
    """Hold the speed just under the quiet-running limit: ahead only if a
    ``hold`` s burst of full thrust stays under it, else coast (reverse if
    already over it)."""
    spd = math.hypot(s.vx, s.vy)
    if spd > 0.98 * s.quiet_speed:
        return 0
    top = s.thrust_now() / max(drag, 1e-6)
    nxt = top + (spd - top) * math.exp(-drag * hold)
    return 2 if nxt <= 0.95 * s.quiet_speed else 1


# refit 猫猫号 vs a radar + missile ship (狗子号 / 小狗子号): numbers in px
HUNT_NEAR = 330.0      # keep outside the enemy's quiet-running sonar reach (500 x 0.6)
HUNT_FAR = 430.0       # ... and inside her own 400 px sonar + a bit (re-acquire)
HUNT_LAUNCH = 480.0    # homing torpedoes from here in
# EMP + nuke combo window: the enemy's radar is knocked out (part damage),
# so it cannot see / lock her while she surfaces (5 s); outside the 300 px
# EMP pulse, inside her 700 px surfaced radar
COMBO_BAND = (320.0, 690.0)
# EMP fired from under water: outside its own 300 px pulse, inside sonar contact
EMP_UW_BAND = (320.0, 400.0)


def refit_hunter(w, me: str, memo: dict) -> np.ndarray:
    """Refit 猫猫号 against a radar + missile ship. Default: a QUIET stalker
    (submerged at <= 7.5 kn, heard only within 300 px by 狗子号's 500 px
    sonar): hold 330-430 px from the enemy (backing off quietly when it
    closes) and fire homing torpedoes from 480 px.
    Surfacing next to an alert 狗子号 is suicide (5 s switch: 152 mm
    secondaries out to 600 px and missiles sink her before the EMP is
    away), so the EMP-nuke combo waits for a blind enemy: once per match,
    when a torpedo has knocked out its radar (and it has no satellite) and
    it is 320-690 px away, she surfaces, fires the EMP (it shuts down the
    interceptors / Phalanx / guns / missiles and keeps the radar dark for
    15 s), starts the 8 s nuke countdown, launches, then dives. If the EMP
    is shot down she still finishes the nuke (a shot-down nuke goes off
    where it is hit, ~40-60 % of 狗子号's HP) unless she loses half her HP,
    then dives."""
    s = w.ships[me]
    cfg = w.cfg
    n = len(ACTION_SHAPE)
    en = w.nearest_enemy(me)
    e = w.ships[en]
    contact = (not e.dead) and w.can_see(me, en)
    if contact:
        memo["seen"] = (e.x, e.y)
    ex, ey = (e.x, e.y) if contact else memo.get("seen", (e.x, e.y))
    d = math.hypot(ex - s.x, ey - s.y)
    tsp = max(cfg.torpedo_speed * s.torp_speed_mult, 1e-6)
    lead = d / tsp
    lx, ly = (ex + e.vx * lead, ey + e.vy * lead) if contact else (ex, ey)
    want_t = math.atan2(ly - s.y, lx - s.x)
    dt_ = (want_t - s.turret + math.pi) % (2 * math.pi) - math.pi
    tur = 0 if dt_ > 0.03 else (2 if dt_ < -0.03 else 1)
    away = math.atan2(s.y - ey, s.x - ex)
    m = cfg.map_size
    combo = memo.get("combo")
    level, dive, thr = 0, 1, 1
    # ---- EMP + nuke combo -----------------------------------------------------
    blind = e.parts["radar"] > 2.0 * cfg.dive_time + 4.0 and not e.satellite
    dark = e.emp_t > 0.0          # our under-water EMP got through: 15 s of no
    #                               radar / guns / interceptors -> surface + nuke
    if (combo is None and contact and s.nukes_left > 0
            and ((s.emp_left > 0 and blind) or dark)
            and COMBO_BAND[0] <= d <= COMBO_BAND[1]):
        combo = memo["combo"] = "up"
        memo["combo_hp"] = s.hp
    if combo in ("up", "nuke"):
        dive = 0
        hp_drop = memo.get("combo_hp", s.hp) - s.hp
        if s.surfaced_steady and combo == "up":
            if s.emp_left > 0:
                level = 3                                     # EMP key
            elif s.nuke_prep_t <= 0.0 and s.nukes_left > 0:
                level = 4                                     # start the countdown
                if not memo.get("nuke_t"):
                    memo["nuke_t"] = w.t
                if w.t - memo["nuke_t"] > 0.3 and s.nuke_prep_t <= 0.0:
                    combo = memo["combo"] = "done"            # lost the lock / aborted
            if s.nuke_prep_t > 0.0:
                level = 4
                combo = memo["combo"] = "nuke"
        if combo == "nuke":
            level = 4 if s.nuke_prep_t > 0.0 else 0
            if s.nukes_left == 0 or s.nuke_prep_t <= 0.0:
                combo = memo["combo"] = "done"                # launched (or aborted)
        if hp_drop > 0.5 * s.max_hp and combo != "done":
            combo = memo["combo"] = "done"                    # too hot: dive
        emp_gone = (s.emp_left == 0 and e.emp_t <= 0.0
                    and not any(m.kind == "emp" and m.owner == me for m in w.missiles))
        left = s.nuke_prep_t if s.nuke_prep_t > 0.0 else s.nuke_prep
        if (combo in ("up", "nuke") and emp_gone
                and e.parts["radar"] < left + 1.0):
            combo = memo["combo"] = "done"    # EMP shot down and the radar is back
                                              # before the nuke flies: dive
        # keep the range: back off inside 640, else drift
        if d < 640.0:
            tx, ty = s.x + 150.0 * math.cos(away), s.y + 150.0 * math.sin(away)
        else:
            tx, ty = s.x, s.y
        tx, ty = min(max(tx, 40.0), m - 40.0), min(max(ty, 40.0), m - 40.0)
        thr, turn = _steer(s, tx, ty, stop_r=10.0)
        if combo in ("up", "nuke"):
            return np.array([thr, turn, tur, level, 0, 0, 0] + [0] * (n - 7), dtype=np.int64)
        dive = 1
    # ---- EMP from under water (wpd: 水下也能发) ----------------------------------
    # fire it from outside the 300 px pulse; once it lands the combo above
    # surfaces and nukes while the enemy is dark
    emp_lvl = 0
    if (contact and s.emp_left > 0 and s.submerged and s.dive_t <= 0.0
            and EMP_UW_BAND[0] <= d <= EMP_UW_BAND[1]):
        emp_lvl = 3
    # ---- quiet stalking ---------------------------------------------------------
    if d < HUNT_NEAR:                                         # open the range, quietly
        tx, ty = s.x + 150.0 * math.cos(away), s.y + 150.0 * math.sin(away)
    elif d > HUNT_FAR:
        tx, ty = ex, ey
    else:                                                     # circle at the band
        tx = ex + 380.0 * math.cos(away + 0.4)
        ty = ey + 380.0 * math.sin(away + 0.4)
    tx, ty = min(max(tx, 40.0), m - 40.0), min(max(ty, 40.0), m - 40.0)
    thr, turn = _steer(s, tx, ty, stop_r=10.0)
    thr = quiet_throttle(s, cfg.drag) if thr == 2 else min(thr, 1)
    launch = 1 if (contact and d < HUNT_LAUNCH and abs(dt_) < 0.2
                   and lane_clear(w, me, s.turret, target=en)) else 0
    return np.array([thr, turn, tur, emp_lvl, dive, launch, 0] + [0] * (n - 7),
                    dtype=np.int64)


def supply_captain_env(env, me: str, memo: dict) -> np.ndarray:
    """``supply_captain`` inside ``env``, east-side mirroring pre-applied.
    缉私 duel mode: it engages (see ``supply_captain``)."""
    sm = getattr(env, "_smuggle", None)
    if sm and sm.get("duel"):
        memo["engage"] = True
    a = supply_captain(env._world, me, memo)
    if env._mirror.get(me):
        a = a.copy()
        a[1] = 2 - a[1]
        a[2] = 2 - a[2]
    return a


def _steer(s, tx: float, ty: float, stop_r: float = 35.0):
    """(throttle, turn) to go to (tx, ty) and stop near it."""
    d = math.hypot(tx - s.x, ty - s.y)
    want = math.atan2(ty - s.y, tx - s.x)
    dh = (want - s.heading + math.pi) % (2 * math.pi) - math.pi
    turn = 0 if dh > 0.08 else (2 if dh < -0.08 else 1)
    spd = math.hypot(s.vx, s.vy)
    if d < stop_r:
        thr = 0 if spd > 2.0 else 1
    elif abs(dh) > 2.0 and d < 150.0:
        thr = 0                                  # turn on the spot-ish first
    else:
        thr = 2 if (d > 80.0 or spd < 6.0) else 1
    return thr, turn


SUPPLY_ENGAGE = 200.0          # px: duel mode stand-off (inside the 300 px Phalanx)


def supply_captain(w, me: str, memo: dict) -> np.ndarray:
    """狗粮袋子号's scripted captain (wpd: 补给船还乱跑): keep station ~100 px
    behind the fleet centroid on the side away from the enemies, go to the
    most-damaged ally (stopping ~70 px from it, on its far side) while it
    needs healing, never get closer than 250 px to an enemy, and use the
    30 mm only in self-defence (enemy within 220 px)."""
    s = w.ships[me]
    n = len(ACTION_SHAPE)
    allies = [o for k, o in w.ships.items() if k != me and not o.dead and o.team == s.team]
    # enemies the fleet can see (any ally's sight; submerged subs only by sonar)
    eyes = allies + [s]
    foes = []
    for o in w.ships.values():
        if o.dead or o.team == s.team:
            continue
        for e in eyes:
            r = e.sonar_range if o.submerged else e.sight(w.cfg)
            if math.hypot(o.x - e.x, o.y - e.y) <= r:
                foes.append(o)
                break
    if allies:
        cx = sum(o.x for o in allies) / len(allies)
        cy = sum(o.y for o in allies) / len(allies)
    else:
        cx, cy = s.x, s.y
    if foes:
        fx = sum(o.x for o in foes) / len(foes)
        fy = sum(o.y for o in foes) / len(foes)
        memo["foe_dir"] = (fx - cx, fy - cy)
    ux, uy = memo.get("foe_dir", (1.0 if s.x < w.cfg.map_size / 2 else -1.0, 0.0))
    norm = math.hypot(ux, uy) or 1.0
    ux, uy = ux / norm, uy / norm
    tx, ty = cx - 100.0 * ux, cy - 100.0 * uy           # station behind the fleet
    hurt = [o for o in allies if o.hp < 0.95 * o.max_hp
            and math.hypot(o.x - cx, o.y - cy) < 350.0]
    if hurt and s.cargo > 0.0:
        o = min(hurt, key=lambda o: o.hp / o.max_hp)
        tx, ty = o.x - 70.0 * ux, o.y - 70.0 * uy       # its far side, inside heal range
    near = min(foes, key=lambda o: math.hypot(o.x - s.x, o.y - s.y), default=None)
    dnear = math.hypot(near.x - s.x, near.y - s.y) if near is not None else math.inf
    if memo.get("engage"):
        # duel (wpd: 补给船甚至打都没打): close to SUPPLY_ENGAGE px of the
        # nearest enemy (or the last reported position) so the Phalanx bears
        tgt = (near.x, near.y) if near is not None else memo.get("seen")
        if tgt is not None:
            ax, ay = s.x - tgt[0], s.y - tgt[1]
            an = math.hypot(ax, ay) or 1.0
            tx, ty = tgt[0] + SUPPLY_ENGAGE * ax / an, tgt[1] + SUPPLY_ENGAGE * ay / an
    elif dnear < 250.0:                                 # too close: back off
        ax, ay = s.x - near.x, s.y - near.y
        an = math.hypot(ax, ay) or 1.0
        tx, ty = s.x + 150.0 * ax / an, s.y + 150.0 * ay / an
    m = w.cfg.map_size
    tx, ty = min(max(tx, 40.0), m - 40.0), min(max(ty, 40.0), m - 40.0)
    thr, turn = _steer(s, tx, ty)
    tur, lv, fire = 1, 0, 0
    if near is not None:
        want = math.atan2(near.y - s.y, near.x - s.x)
        dt_ = (want - s.turret + math.pi) % (2 * math.pi) - math.pi
        tur = 0 if dt_ > 0.03 else (2 if dt_ < -0.03 else 1)
        lv = int(np.argmin([abs(r - dnear) for r in s.shell_ranges]))
        fire = 1 if (dnear < 220.0 and abs(dt_) < 0.1 and not near.submerged) else 0
    a = [thr, turn, tur, lv, fire] + [0] * (n - 5)
    return np.array(a[:n], dtype=np.int64)


# ---------------------------------------------------------------------------
# pirates (骷髅狗号) + the gold freighter (金饭碗号)
# ---------------------------------------------------------------------------
PIRATE_STANDOFF = 170.0        # px: broadside range to hold while the prize still fights
PIRATE_TACK_HOLD = 12.0        # s on a tack before it may go about again


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def pirate_captain_env(env, me: str, memo: dict) -> np.ndarray:
    """``pirate_captain`` inside ``env``, east-side mirroring pre-applied."""
    return _mirror_inputs(env, me, pirate_captain(env._world, me, memo))


def _sail_course(w, s, want: float, memo: dict) -> float:
    """The heading to sail for a wanted course: straight there unless that is
    inside the no-go zone around the wind's eye — then the nearer
    close-hauled tack (held for PIRATE_TACK_HOLD s, so it doesn't dither)."""
    cfg = w.cfg
    off = math.degrees(abs(_wrap(want - w.wind)))
    if off <= cfg.sail_close_deg:
        memo.pop("tack", None)
        return want
    close = math.radians(cfg.sail_close_deg - 5.0)
    tacks = (w.wind + close, w.wind - close)
    tk = memo.get("tack")
    if tk is not None and w.t - tk[1] < PIRATE_TACK_HOLD:
        return tacks[tk[0]]
    i = 0 if abs(_wrap(tacks[0] - want)) <= abs(_wrap(tacks[1] - want)) else 1
    if tk is None or tk[0] != i:
        memo["tack"] = (i, w.t)
    return tacks[i]


def pirate_captain(w, me: str, memo: dict) -> np.ndarray:
    """骷髅狗号's scripted captain: go for the gold freighter first (pirates
    know where the gold is), else the weakest enemy in sight, else the
    nearest enemy afloat (submerged subs are out of reach). Use the wind
    (tack when the course lies in the no-go zone), close to broadside
    range, turn to bring a LOADED side to bear and fire it (aim with a
    lead); once the prize is below the boarding threshold, run straight
    alongside and grapple."""
    s = w.ships[me]
    cfg = w.cfg
    n = len(ACTION_SHAPE)
    foes = [o for k, o in w.ships.items()
            if o.team != s.team and not o.dead and not o.submerged]
    if not foes:
        tx, ty = search_target(w, me, memo)
        want = math.atan2(ty - s.y, tx - s.x)
        head = _sail_course(w, s, want, memo)
        dh = _wrap(head - s.heading)
        turn = 0 if dh > 0.06 else (2 if dh < -0.06 else 1)
        return np.array([2, turn, 1] + [0] * (n - 3), dtype=np.int64)

    def dist(o):
        return math.hypot(o.x - s.x, o.y - s.y)

    gold = [o for o in foes if o.ship_class == "freighter"]
    vis = [o for o in foes if dist(o) <= s.sight(cfg)]
    if gold:
        t = min(gold, key=dist)
    elif vis:
        t = min(vis, key=lambda o: (o.hp / o.max_hp, dist(o)))
    else:
        t = min(foes, key=dist)
    d = dist(t)
    brg = math.atan2(t.y - s.y, t.x - s.x)
    board = t.hp < cfg.board_hp_frac * t.max_hp
    if board or d > PIRATE_STANDOFF + 90.0:
        lead = min(4.0, d / 20.0)
        want = math.atan2(t.y + t.vy * lead - s.y, t.x + t.vx * lead - s.x)
    else:
        # port beam faces the prize at heading brg - 90, starboard at brg + 90
        opts = [(0, brg - math.pi / 2.0), (1, brg + math.pi / 2.0)]
        loaded = [o for o in opts if s.bs_left[o[0]] <= 0.0]
        pool = loaded or sorted(opts, key=lambda o: s.bs_left[o[0]])[:1]
        k, want = min(pool, key=lambda o: abs(_wrap(o[1] - s.heading)))
        if d < PIRATE_STANDOFF - 60.0:           # too close to a fighting ship: open out
            want = want + (0.35 if k == 0 else -0.35)
        elif d > PIRATE_STANDOFF + 30.0:         # edge in
            want = want - (0.35 if k == 0 else -0.35)
    head = _sail_course(w, s, want, memo)
    dh = _wrap(head - s.heading)
    turn = 0 if dh > 0.06 else (2 if dh < -0.06 else 1)
    # aim the broadside (turret = aim bearing) with a lead for slow round shot
    sp = s.bs["shell_speed"] if s.bs else 300.0
    tl = d / sp
    ax, ay = t.x + t.vx * tl, t.y + t.vy * tl
    aim_b = math.atan2(ay - s.y, ax - s.x)
    dt_ = _wrap(aim_b - s.turret)
    tur = 0 if dt_ > 0.03 else (2 if dt_ < -0.03 else 1)
    aim_d = math.hypot(ax - s.x, ay - s.y)
    lv = int(np.argmin([abs(r - aim_d) for r in s.shell_ranges]))
    fire = 0
    if s.bs and aim_d <= s.bs["max_range"] + 15.0 and abs(dt_) < 0.12:
        arc = math.radians(s.bs["arc_deg"])
        for k, side in ((0, 1.0), (1, -1.0)):
            if (s.bs_left[k] <= 0.0
                    and abs(_wrap(s.turret - (s.heading + side * math.pi / 2.0))) <= arc):
                fire = 1
    return np.array([2, turn, tur, lv, fire] + [0] * (n - 5), dtype=np.int64)


SKIFF_ORBIT = 110.0      # px: strafing circle around the prize (MG range 150)


def skiff_captain(w, me: str, memo: dict) -> np.ndarray:
    """海盗快艇's scripted captain: swarm 狗子号 (wpd), else the gold
    freighter, else the most damaged enemy in sight, else the nearest
    afloat (a crippled ship within 120 px always comes first); circle it at
    ``SKIFF_ORBIT`` px strafing with the machine gun (aim with a lead), and
    once it is below the boarding threshold run in alongside and hold
    there to grapple."""
    s = w.ships[me]
    cfg = w.cfg
    n = len(ACTION_SHAPE)
    foes = [o for k, o in w.ships.items()
            if o.team != s.team and not o.dead and not o.submerged]
    if not foes:
        tx, ty = search_target(w, me, memo)
        thr, turn = _steer(s, tx, ty)
        return np.array([thr, turn, 1] + [0] * (n - 3), dtype=np.int64)

    def dist(o):
        return math.hypot(o.x - s.x, o.y - s.y)

    via = memo.get("via")       # raid: a flank waypoint first (see skiff_captain_env)
    if via is not None:
        if math.hypot(via[0] - s.x, via[1] - s.y) < 120.0 or any(dist(o) < 250.0 for o in foes):
            memo["via"] = None
        else:
            thr, turn = _steer(s, via[0], via[1])
            return np.array([thr, turn, 1] + [0] * (n - 3), dtype=np.int64)
    # wpd: 狗子号 first, then the gold freighter / the most damaged in sight;
    # a crippled ship close by is always grabbed (boarding opportunity)
    prize = [o for o in foes if o.hp < cfg.board_hp_frac * o.max_hp and dist(o) < 120.0]
    bb = [o for o in foes if o.ship_class == "battleship"]
    gold = [o for o in foes if o.ship_class == "freighter"]
    vis = [o for o in foes if dist(o) <= s.sight(cfg)]
    prey = w.ships.get(memo.get("prey")) if memo.get("prey") else None
    if prize:
        t = min(prize, key=dist)
    elif prey is not None and not prey.dead and not prey.submerged:
        t = prey                 # raid: this skiff's own target
    elif bb:
        t = min(bb, key=dist)
    elif gold:
        t = min(gold, key=dist)
    elif vis:
        t = min(vis, key=lambda o: (o.hp / o.max_hp, dist(o)))
    else:
        t = min(foes, key=dist)
    d = dist(t)
    if t.hp < cfg.board_hp_frac * t.max_hp:          # grapple: come alongside
        lead = min(1.5, d / 60.0)
        tx, ty = t.x + t.vx * lead, t.y + t.vy * lead
        want = math.atan2(ty - s.y, tx - s.x)
        dh = _wrap(want - s.heading)
        turn = 0 if dh > 0.08 else (2 if dh < -0.08 else 1)
        spd, tsp = math.hypot(s.vx, s.vy), math.hypot(t.vx, t.vy)
        thr = 2 if (d > 50.0 or spd < tsp) else 1
    else:                                            # strafing circle (counter-clockwise)
        if d > SKIFF_ORBIT * 2.0:
            tx, ty = t.x + t.vx * 2.0, t.y + t.vy * 2.0
        else:
            a = math.atan2(s.y - t.y, s.x - t.x) + 0.7
            tx, ty = t.x + SKIFF_ORBIT * math.cos(a), t.y + SKIFF_ORBIT * math.sin(a)
        want = math.atan2(ty - s.y, tx - s.x)
        dh = _wrap(want - s.heading)
        turn = 0 if dh > 0.08 else (2 if dh < -0.08 else 1)
        thr = 2
    tl = d / max(s.shell_speed, 1e-6)
    ax, ay = t.x + (t.vx - s.vx) * tl, t.y + (t.vy - s.vy) * tl
    aim_b = math.atan2(ay - s.y, ax - s.x)
    dt_ = _wrap(aim_b - s.turret)
    tur = 0 if dt_ > 0.05 else (2 if dt_ < -0.05 else 1)
    aim_d = math.hypot(ax - s.x, ay - s.y)
    lv = int(np.argmin([abs(r - aim_d) for r in s.shell_ranges]))
    fire = 1 if (aim_d <= s.max_range + 10.0 and abs(dt_) < 0.15) else 0
    return np.array([thr, turn, tur, lv, fire] + [0] * (n - 5), dtype=np.int64)


def skiff_captain_env(env, me: str, memo: dict) -> np.ndarray:
    """``skiff_captain`` inside ``env``, east-side mirroring pre-applied.
    Raid mode (wpd round 2: 从各个方向来): each newly launched skiff draws
    its own target (any of our ships) and a flank waypoint 500-900 px from
    our fleet's centre at a bearing up to +-115 deg off its own approach,
    so the swarm comes from many directions instead of one blob."""
    sm = getattr(env, "_smuggle", None)
    if sm and sm.get("raid"):
        w = env._world
        s = w.ships[me]
        if memo.get("obj") is not s:          # a new boat in this slot
            memo.clear()
            memo["obj"] = s
            own = sorted(k for k, o in w.ships.items()
                         if o.team != s.team and not o.dead and not o.submerged)
            if own:
                rng = np.random.default_rng(sum(map(ord, me)) * 7919 + int(w.t * 10))
                memo["prey"] = own[int(rng.integers(len(own)))]
                cx = sum(w.ships[k].x for k in own) / len(own)
                cy = sum(w.ships[k].y for k in own) / len(own)
                th = math.atan2(s.y - cy, s.x - cx) + rng.uniform(-2.0, 2.0)
                r = rng.uniform(500.0, 900.0)
                m = w.cfg.map_size
                memo["via"] = (min(max(cx + r * math.cos(th), 40.0), m - 40.0),
                               min(max(cy + r * math.sin(th), 40.0), m - 40.0))
    return _mirror_inputs(env, me, skiff_captain(env._world, me, memo))


def freighter_captain_env(env, me: str, memo: dict) -> np.ndarray:
    """金饭碗号: steam for the port zone (escort mode), mirroring pre-applied."""
    esc = getattr(env, "_escort", None)
    if esc and esc.get("freighter") == me:
        x0, y0, x1, y1 = esc["port"]
        memo["port"] = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    return _mirror_inputs(env, me, freighter_captain(env._world, me, memo))


FREIGHTER_DANGER = 260.0       # px: an enemy this close sends the freighter to its escorts
FREIGHTER_LEAD = 60.0          # px: the most it runs ahead of the leading escort ...
FREIGHTER_WARY = 600.0         # ... while any enemy is within this (else: full ahead)


def freighter_captain(w, me: str, memo: dict) -> np.ndarray:
    """Full ahead for the port (default: the middle of the far edge) — but
    with an enemy in sight within FREIGHTER_DANGER px it runs for the
    nearest escort instead (under its guns) until the threat is gone."""
    s = w.ships[me]
    m = w.cfg.map_size
    tx, ty = memo.get("port", (m - 30.0 if s.x < m / 2.0 else 30.0, m / 2.0))
    sight = s.sight(w.cfg)
    threats = [o for o in w.ships.values()
               if o.team != s.team and not o.dead and not o.submerged
               and math.hypot(o.x - s.x, o.y - s.y) <= min(FREIGHTER_DANGER, sight)]
    allies = [o for k, o in w.ships.items()
              if k != me and o.team == s.team and not o.dead and not o.submerged]
    thr = 2
    if threats and allies:
        o = min(allies, key=lambda o: math.hypot(o.x - s.x, o.y - s.y))
        if math.hypot(o.x - s.x, o.y - s.y) > 60.0:
            tx, ty = o.x, o.y
    elif allies and any(o.team != s.team and not o.dead
                        and math.hypot(o.x - s.x, o.y - s.y) < FREIGHTER_WARY
                        for o in w.ships.values()):
        # convoy: while enemies are about, never get more than FREIGHTER_LEAD
        # px ahead of the leading escort (along the way to port)
        ux, uy = tx - s.x, ty - s.y
        un = math.hypot(ux, uy) or 1.0
        ux, uy = ux / un, uy / un
        lead = max((o.x - s.x) * ux + (o.y - s.y) * uy for o in allies)
        if lead < -FREIGHTER_LEAD:
            thr = 0 if math.hypot(s.vx, s.vy) > 1.0 else 1
    want = math.atan2(ty - s.y, tx - s.x)
    dh = _wrap(want - s.heading)
    turn = 0 if dh > 0.06 else (2 if dh < -0.06 else 1)
    return np.array([thr, turn, 1] + [0] * (len(ACTION_SHAPE) - 3), dtype=np.int64)


SMUGGLER_WEAVE = 0.45          # rad: amplitude of the zig-zag toward the zone
SMUGGLER_WEAVE_PERIOD = 40.0   # s per zig-zag cycle


def smuggler_captain_env(env, me: str, memo: dict) -> np.ndarray:
    """走私母船 inside ``env`` (缉私 mode: the zone comes from the env),
    mirroring pre-applied."""
    sm = getattr(env, "_smuggle", None)
    if sm:
        memo["zone"] = sm["zone"]
        if sm.get("duel"):         # duel: hunt the nearest enemy ship (position hint)
            w = env._world
            s = w.ships[me]
            foes = [o for o in w.ships.values() if o.team != s.team and not o.dead]
            memo["hunt"] = (min(((o.x, o.y) for o in foes),
                                key=lambda p: math.hypot(p[0] - s.x, p[1] - s.y))
                            if foes else None)
    if sm and sm.get("raid"):      # raid: guard the approach (see raid_guard_point)
        memo.setdefault("station", (env._world.ships[me].x, env._world.ships[me].y))
        memo["zone"] = (*memo["station"], 0.0)
        memo["hunt"] = raid_guard_point(env._world, me, memo)
    return _mirror_inputs(env, me, smuggler_captain(env._world, me, memo))


def smuggler_captain(w, me: str, memo: dict) -> np.ndarray:
    """Full ahead for the protected zone, zig-zagging (a slow weave of
    +-SMUGGLER_WEAVE rad, own phase per ship) so the fleet's long-range fire
    has to lead it; the two MGs are automatic. Without a zone: head west."""
    s = w.ships[me]
    m = w.cfg.map_size
    cx, cy, _ = memo.get("zone", (60.0 if s.x > m / 2.0 else m - 60.0, m / 2.0, 0.0))
    if memo.get("hunt") is not None:   # duel: run at the enemy instead (MGs automatic)
        cx, cy = memo["hunt"]
    if "phase" not in memo:
        memo["phase"] = (sum(map(ord, me)) * 1.7) % (2 * math.pi)
    want = math.atan2(cy - s.y, cx - s.x)
    d = math.hypot(cx - s.x, cy - s.y)
    if d > 250.0:                  # weave out in the open, go straight in at the end
        want += SMUGGLER_WEAVE * math.sin(2 * math.pi * w.t / SMUGGLER_WEAVE_PERIOD
                                          + memo["phase"])
    dh = _wrap(want - s.heading)
    turn = 0 if dh > 0.05 else (2 if dh < -0.05 else 1)
    return np.array([2, turn, 1] + [0] * (len(ACTION_SHAPE) - 3), dtype=np.int64)


# ---------------------------------------------------------------------------
# 鹈鹕号 (aircraft carrier) + a hunting 狗子号 to fight it
# ---------------------------------------------------------------------------
CARRIER_KITE = 1200.0          # px: hold this far from the nearest enemy (BB gun 800,
                               # BB radar / missile lock 800; strike radius ~1243)
CARRIER_TOO_CLOSE = 1100.0     # px: inside this, run
CARRIER_MARGIN = 220.0         # px from the map edge
CARRIER_SUB_KITE = 1600.0      # px from a known sub / torpedo datum (torpedo run 1500)


def carrier_captain_env(env, me: str, memo: dict) -> np.ndarray:
    """``carrier_captain`` inside ``env``, east-side mirroring pre-applied
    (缉私 zone defence: ``smuggle_carrier_captain``)."""
    sm = getattr(env, "_smuggle", None)
    if sm and not sm.get("duel") and env._world.ships[me].team != sm["team"]:
        memo["zone"] = sm["zone"]
        return _mirror_inputs(env, me, smuggle_carrier_captain(env._world, me, memo))
    return _mirror_inputs(env, me, carrier_captain(env._world, me, memo))


# 缉私 (smuggle mode) carrier: zone defence behind the fleet
SMUG_CV_KEEP = 450.0       # px from any known enemy ship (mothership MG 200, RPG 120, AK 80)
SMUG_CV_X = (220.0, 800.0)  # station strip: from the map edge margin to behind the screen
SMUG_CV_GRID = 40.0        # px between candidate station points
SMUG_CV_HOME_DX = 350.0    # home point: zone centre + this far east (strike reach ~1240 px
                           # covers nearly the whole map from there), still behind the screen
SMUG_CV_ZONE_W = 0.25      # score per px from the home point
SMUG_CV_OWN_R = 140.0      # px: keep clear of own ships (no collisions)
SMUG_CV_SWITCH = 40.0      # score gain needed to move the station (no dithering)
SMUG_CV_ATTACK_SHARE = 0.5  # launches that go to attack planes while both kinds are in reach


def _smug_station_score(w, s, x, y, foes, zone):
    hx, hy = zone[0] + SMUG_CV_HOME_DX, zone[1]
    near = min((math.hypot(o.x - x, o.y - y) for o in foes), default=1e9)
    sc = min(near, SMUG_CV_KEEP + 150.0) - SMUG_CV_ZONE_W * math.hypot(x - hx, y - hy)
    if near < SMUG_CV_KEEP:
        sc -= 3.0 * (SMUG_CV_KEEP - near)
    for o in w.ships.values():
        if o is s or o.dead or o.team != s.team or o.submerged:
            continue
        dd = math.hypot(o.x - x, o.y - y)
        if dd < SMUG_CV_OWN_R:
            sc -= 2.0 * (SMUG_CV_OWN_R - dd)
    return sc


def smuggle_air_choice(w, me: str, s):
    """(missile head, range level) for the 缉私 carrier: attack planes (30 mm
    + bombs) against the skiff swarm while some skiff in reach has no attack
    plane on it, anti-ship missiles against the motherships; with both in
    reach launches are shared SMUG_CV_ATTACK_SHARE : rest by count. Without
    the refit2 loadouts: anti-ship only. Strike (1) once the loadout is set."""
    skiffs = mothers = 0
    r_att, r_as = w.strike_radius("attack"), w.strike_radius("antiship")
    for k, o in w.ships.items():
        if o.dead or o.team == s.team or o.submerged or not w.can_see(me, k):
            continue
        d = math.hypot(o.x - s.x, o.y - s.y)
        if o.ship_class == "skiff":
            skiffs += d <= r_att
        elif d <= r_as:
            mothers += 1
    att_up = sum(1 for p in w.planes if p.owner == me and p.kind == "strike"
                 and p.loadout == "attack" and p.state == "out" and (p.gun > 0 or p.missiles > 0))
    need_att = s.strike2 and skiffs > att_up
    if need_att and mothers:
        n_a = s.air_launched.get("attack", 0)
        n_s = s.air_launched.get("antiship", 0)
        want = "attack" if n_a * (1.0 - SMUG_CV_ATTACK_SHARE) <= n_s * SMUG_CV_ATTACK_SHARE else "antiship"
    elif need_att:
        want = "attack"
    elif mothers:
        want = "antiship"
    elif skiffs and s.strike2:
        want = "attack"           # every skiff covered: one more pair of guns on them
    else:
        return 0, 0               # nothing in reach: hold the deck
    if s.air_loadout != want:
        return 4, _STRIKE2_LEVEL[want] if s.strike2 else 0
    return 1, 0


def smuggle_carrier_captain(w, me: str, memo: dict) -> np.ndarray:
    """鹈鹕号 in 缉私 zone defence: the hull stays home -- on a station in
    the strip between the map edge and the fleet's screen, near a home point
    SMUG_CV_HOME_DX px east of the zone centre (planes reach most of the
    map from there), at least SMUG_CV_KEEP px from every enemy it knows of (AEW sees
    them all: out of mothership-MG / skiff AK / RPG reach) and clear of own
    ships; the AEW flies by itself. Air: ``smuggle_air_choice`` (attack
    planes on skiffs, anti-ship missiles on the most urgent motherships)."""
    s = w.ships[me]
    cfg = w.cfg
    m = cfg.map_size
    n = len(ACTION_SHAPE)
    zone = memo["zone"]
    foes = [o for k, o in w.ships.items()
            if o.team != s.team and not o.dead and not o.submerged and w.can_see(me, k)]
    lo, hi = CARRIER_MARGIN, m - CARRIER_MARGIN
    best, bsc = None, -math.inf
    x = SMUG_CV_X[0]
    while x <= SMUG_CV_X[1] + 1e-6:
        y = lo
        while y <= hi + 1e-6:
            sc = _smug_station_score(w, s, x, y, foes, zone)
            if sc > bsc:
                best, bsc = (x, y), sc
            y += SMUG_CV_GRID
        x += SMUG_CV_GRID
    cur = memo.get("station")
    if cur is not None:
        csc = _smug_station_score(w, s, cur[0], cur[1], foes, zone)
        if csc + SMUG_CV_SWITCH >= bsc:
            best = cur
    memo["station"] = best
    tx, ty = best
    thr, turn = _steer(s, tx, ty, stop_r=50.0)
    near = min((math.hypot(o.x - s.x, o.y - s.y) for o in foes), default=1e9)
    if near < SMUG_CV_KEEP:
        thr = 2
    cmd, lv = smuggle_air_choice(w, me, s)
    a = [thr, turn, 1, lv, 0, 0, cmd] + [0] * (n - 7)
    return np.array(a[:n], dtype=np.int64)


def carrier_captain(w, me: str, memo: dict) -> np.ndarray:
    """鹈鹕号's scripted captain (the planes fly themselves): strike orders
    always on (the engine picks the target and launches 4 per plane_launch_s; the
    loadout follows the threat, see ``_carrier_air_order``), and
    the hull kites — it holds CARRIER_KITE px (or 90 px inside the strike
    radius, if that is shorter: 1150 px with the stock planes) from the nearest surface
    enemy it knows of (AEW: all of them; else radar / last seen), sliding
    round it along that circle when a map edge is in the way, and runs
    straight away inside CARRIER_TOO_CLOSE. Against a submarine (seen by its
    ASW planes, or the torpedo datum) it keeps CARRIER_SUB_KITE px instead,
    beyond the torpedo run. The turret (designator) points
    at that enemy. Nothing known: steam for the map centre."""
    s = w.ships[me]
    cfg = w.cfg
    m = cfg.map_size
    n = len(ACTION_SHAPE)
    foes = [(math.hypot(o.x - s.x, o.y - s.y), k, o) for k, o in w.ships.items()
            if o.team != s.team and not o.dead and w.can_see(me, k)]   # (subs: sonar / ASW planes)
    sub_threat = False
    if foes:
        d, k, o = min(foes, key=lambda f: (f[0], f[1]))
        memo["threat"] = (o.x, o.y)
        memo["threat_t"] = w.t
        sub_threat = o.submarine
    else:
        dat = w.sub_datum.get(s.team)
        if dat is not None and w.t - dat[2] <= 120.0:      # torpedoes came from there
            memo["threat"] = (dat[0], dat[1])
            sub_threat = True
    cmd, lv = carrier_air_choice(w, me, s)
    th = memo.get("threat")
    if th is None:
        tx, ty = m / 2.0, m / 2.0
        thr, turn = _steer(s, tx, ty, stop_r=200.0)
        aim = s.heading
    else:
        ex, ey = th
        d = math.hypot(s.x - ex, s.y - ey)
        # inside the strike radius (planes launch only there), outside BB reach
        kite = min(CARRIER_KITE, w.strike_radius() - 90.0)
        if sub_threat:              # a submarine: beyond its torpedo run
            kite = CARRIER_SUB_KITE
        close = kite - (CARRIER_KITE - CARRIER_TOO_CLOSE)
        ang = math.atan2(s.y - ey, s.x - ex)          # bearing threat -> carrier
        lo, hi = CARRIER_MARGIN, m - CARRIER_MARGIN
        best = None
        for k in range(0, 25):                         # +-180 deg in 7.5 deg steps
            for sg in ((1,) if k == 0 else (1, -1)):
                a = ang + sg * k * math.radians(7.5)
                px, py = ex + kite * math.cos(a), ey + kite * math.sin(a)
                if lo <= px <= hi and lo <= py <= hi:
                    best = (px, py)
                    break
            if best is not None:
                break
        if best is None:                                # no room on the circle: centre
            best = (min(max(s.x, lo), hi), min(max(s.y, lo), hi))
        tx, ty = best
        if d < close:
            # run: away from the threat, bent towards the free point on the circle
            ax, ay = s.x - ex, s.y - ey
            an = math.hypot(ax, ay) or 1.0
            tx = 0.5 * tx + 0.5 * (s.x + 400.0 * ax / an)
            ty = 0.5 * ty + 0.5 * (s.y + 400.0 * ay / an)
            tx, ty = min(max(tx, lo), hi), min(max(ty, lo), hi)
        thr, turn = _steer(s, tx, ty, stop_r=40.0)
        if d < close:
            thr = 2
        aim = math.atan2(ey - s.y, ex - s.x)
    dt_ = _wrap(aim - s.turret)
    tur = 0 if dt_ > 0.03 else (2 if dt_ < -0.03 else 1)
    a = [thr, turn, tur, lv, 0, 0, cmd] + [0] * (n - 7)  # missile head: strike / loadout
    return np.array(a[:n], dtype=np.int64)


CARRIER_MAX_FIGHTERS = 12      # fighters up at once while an enemy air raid is inbound
CARRIER_STANDING_CAP = 4       # fighters kept up while an enemy carrier is afloat
CARRIER_MAX_ASW = 8            # anti-sub planes up at once while an enemy sub lives
_LOADOUT_CMD = {"antiship": 4, "asw": 5, "fighter": 6}


def _carrier_air_order(w, me: str, s) -> int:
    """Missile-head order for the scripted carrier: pick the loadout of the
    next launch (fighters: a standing CAP of CARRIER_STANDING_CAP against an
    enemy carrier, up to CARRIER_MAX_FIGHTERS while armed enemy strike planes
    are within 1500 px; anti-sub while an enemy submarine is
    afloat and fewer than CARRIER_MAX_ASW hunt; else anti-ship, or anti-sub
    when no surface target is in reach), then strike (1). A loadout change
    takes one decision step."""
    mine = [p for p in w.planes if p.owner == me and p.kind == "strike"]
    n_f = sum(1 for p in mine if p.loadout == "fighter")
    n_s = sum(1 for p in mine if p.loadout == "asw")
    raid = any(w.ships[p.owner].team != s.team and p.kind == "strike"
               and p.loadout in ("antiship", "torpedo", "attack") and p.missiles > 0
               and math.hypot(p.x - s.x, p.y - s.y) <= 1500.0 for p in w.planes)
    enemy_cv = any(o.air_wing > 0 and not o.dead and o.team != s.team for o in w.ships.values())
    enemy_sub = any(o.submarine and not o.dead and o.team != s.team for o in w.ships.values())
    surface = w.air_target(me) is not None
    want = "antiship"
    if (raid and n_f < CARRIER_MAX_FIGHTERS) or (enemy_cv and n_f < CARRIER_STANDING_CAP):
        want = "fighter"
    elif enemy_sub and (n_s < CARRIER_MAX_ASW or not surface):
        want = "asw"
    elif not surface:
        want = "asw" if enemy_sub else "antiship"
    if s.air_loadout != want:
        return _LOADOUT_CMD[want]
    return 1


CARRIER_AA_LOW = 4             # enemy SAMs left covering the target: "AA depleted"
CARRIER_AA_DAMAGED = 12        # ... and with the target below CARRIER_HP_LOW: torpedoes
CARRIER_HP_LOW = 0.35
SMALL_CLASSES = ("destroyer", "skiff", "supply", "patrol", "pirate", "submarine", "freighter")


def target_sams(w, s, t) -> int:
    """Enemy SAMs left that cover ship ``t``: its own, plus every area-SAM
    ship whose range reaches it."""
    n = 0
    for o in w.ships.values():
        if o.dead or o.team == s.team or o.sam_left <= 0:
            continue
        if o is t or (o.sam_area and math.hypot(o.x - t.x, o.y - t.y) <= o.sam_range):
            n += o.sam_left
    return n


def strike_variant(w, me: str, s) -> str:
    """Refit2 strike loadout for the next anti-ship launch: anti-ship
    missiles while the target is covered by SAMs; once its SAM cover is
    depleted (<= CARRIER_AA_LOW), attack planes against small ships and
    torpedo bombers (2 : 1 with attack planes, by launches) against big ones; a badly
    damaged big target (< CARRIER_HP_LOW) with thin cover gets torpedoes."""
    tid = w.air_target(me, lo="torpedo")
    if tid is None:
        return "antiship"
    t = w.ships[tid]
    sams = target_sams(w, s, t)
    small = t.ship_class in SMALL_CLASSES
    hurt = t.hp / max(t.max_hp, 1.0) < CARRIER_HP_LOW
    if sams <= CARRIER_AA_LOW:
        if small:
            return "attack"
        n_t = s.air_launched.get("torpedo", 0)
        n_k = s.air_launched.get("attack", 0)
        return "torpedo" if n_t <= 2 * n_k else "attack"
    if hurt and sams <= CARRIER_AA_DAMAGED and not small:
        return "torpedo"
    return "antiship"


_STRIKE2_LEVEL = {"antiship": 0, "torpedo": 1, "attack": 2}


def carrier_air_choice(w, me: str, s):
    """(missile head, range level) for the scripted carrier: as
    ``_carrier_air_order``; with the refit2 loadouts the anti-ship choice is
    refined by ``strike_variant`` (selected with head 4 + range level 1 / 2)."""
    cmd = _carrier_air_order(w, me, s)
    if not s.strike2:
        return cmd, 0
    if cmd == 4 or (cmd in (1, 3) and s.air_loadout in ("antiship", "torpedo", "attack")):
        want = strike_variant(w, me, s)
        if s.air_loadout != want:
            return 4, _STRIKE2_LEVEL[want]
        return (1 if cmd == 4 else cmd), 0
    return cmd, 0


def bb_hunter_env(env, me: str, memo: dict) -> np.ndarray:
    """``bb_hunter`` inside ``env``, east-side mirroring pre-applied."""
    return _mirror_inputs(env, me, bb_hunter(env._world, me, memo))


def bb_hunter(w, me: str, memo: dict) -> np.ndarray:
    """A simple hunting 狗子号 (opt-in benchmark opponent; the registry's
    scripted battleship still holds course): full ahead at the enemy it
    sees (radar 800), turrets on it (the director aims inside 9 deg), main
    guns when in range, 8-missile salvos when locked, torpedoes when a tube
    bears inside 600 px. Out of contact: it backtracks enemy aircraft on
    its radar (outbound planes came from their carrier, homebound ones fly
    to it), else the last position seen, else sweeps the map."""
    s = w.ships[me]
    cfg = w.cfg
    n = len(ACTION_SHAPE)
    foes = [(math.hypot(o.x - s.x, o.y - s.y), k, o) for k, o in w.ships.items()
            if o.team != s.team and not o.dead and w.can_see(me, k)]
    contact = None
    if foes:
        d, k, o = min(foes, key=lambda f: (f[0], f[1]))
        contact = (k, o, d)
        memo["seen"] = (o.x, o.y)
        tx, ty = o.x, o.y
    else:
        sight = s.sight(cfg)
        pts = []
        for p in getattr(w, "planes", ()):
            if w.ships[p.owner].team == s.team or math.hypot(p.x - s.x, p.y - s.y) > sight:
                continue
            if p.kind == "helo":           # (refit2) a helicopter's track says nothing
                continue
            sg = -1.0 if p.state == "o" or p.state == "out" else 1.0
            pts.append((p.x + sg * 700.0 * math.cos(p.heading),
                        p.y + sg * 700.0 * math.sin(p.heading)))
        if pts:
            tx = sum(q[0] for q in pts) / len(pts)
            ty = sum(q[1] for q in pts) / len(pts)
            memo["seen"] = (tx, ty)
        else:
            tx, ty = search_target(w, me, memo)
    want = math.atan2(ty - s.y, tx - s.x)
    dh = _wrap(want - s.heading)
    turn = 0 if dh > 0.05 else (2 if dh < -0.05 else 1)
    dt_ = _wrap(want - s.turret)
    tur = 0 if dt_ > 0.02 else (2 if dt_ < -0.02 else 1)
    fire = launch = cmd = lv = 0
    if contact is not None:
        k, o, d = contact
        lv = int(np.argmin([abs(r - d) for r in s.shell_ranges]))
        if not o.submerged and d <= s.max_range and abs(dt_) < max(s.fire_control_arc, 0.06):
            fire = 1                       # (escorts without a director: within ~3.4 deg)
        if not o.submerged and d > cfg.missile_min_range and s.has_vls:
            cmd = 4                                    # medium salvo: 8 missiles
        if d < 600.0:
            kk, off = s.best_tube(cfg)
            if kk >= 0 and off <= math.radians(cfg.torpedo_arc_deg):
                launch = 1
    a = [2, turn, tur, lv, fire, launch, cmd] + [0] * (n - 7)
    return np.array(a[:n], dtype=np.int64)


# ---------------------------------------------------------------------------
# 捅海盗老窝 (raid mode, wpd 2026-12-14): lair defenders + the attacking fleet
# ---------------------------------------------------------------------------
RAID_LEASH = 2000.0            # px from its station a lair defender sorties after a contact
RAID_BIG = ("steam", "smuggler", "lair")   # the big pirate ships (fleet targets)


def raid_contacts(w, team: int):
    """Enemy (non-submerged) ships seen by any ship of ``team`` (lookouts,
    skiff crews and radio: the pirates share contacts). Cached per tick."""
    key = (w.t, team)
    cache = w.__dict__.setdefault("_raid_contacts", {})
    if key in cache:
        return cache[key]
    eyes = np.array([(o.x, o.y, o.sight(w.cfg)) for o in w.ships.values()
                     if o.team == team and not o.dead]).reshape(-1, 3)
    out = []
    for k, o in w.ships.items():
        if o.dead or o.team == team or o.submerged or not len(eyes):
            continue
        if np.any(np.hypot(eyes[:, 0] - o.x, eyes[:, 1] - o.y) <= eyes[:, 2]):
            out.append(o)
    cache.clear()
    cache[key] = out
    return out


def raid_guard_point(w, me: str, memo: dict):
    """Lair defender: the nearest shared contact within RAID_LEASH px of its
    station, else None (go back to / hold the station)."""
    s = w.ships[me]
    sx, sy = memo["station"]
    c = [o for o in raid_contacts(w, s.team)
         if math.hypot(o.x - sx, o.y - sy) <= RAID_LEASH]
    if not c:
        return None
    o = min(c, key=lambda o: math.hypot(o.x - s.x, o.y - s.y))
    return (o.x, o.y)


def raid_steam_env(env, me: str, memo: dict) -> np.ndarray:
    """蒸汽战列舰 guarding the lair: fight what it sees (steam_captain's
    gunnery), else steam at the nearest contact the pirates share within
    RAID_LEASH px of its station, else hold the station."""
    w = env._world
    s = w.ships[me]
    memo.setdefault("station", (s.x, s.y))
    n = len(ACTION_SHAPE)
    vis = [(math.hypot(o.x - s.x, o.y - s.y), k) for k, o in w.ships.items()
           if o.team != s.team and not o.dead and w.can_see(me, k)]
    if vis:
        e = w.ships[min(vis)[1]]
        d = min(vis)[0]
        tx, ty = e.x + e.vx * d / s.shell_speed, e.y + e.vy * d / s.shell_speed
        want = math.atan2(ty - s.y, tx - s.x)
        dh = _wrap(want - s.heading)
        turn = 0 if dh > 0.05 else (2 if dh < -0.05 else 1)
        dt_ = _wrap(want - s.turret)
        tur = 0 if dt_ > 0.03 else (2 if dt_ < -0.03 else 1)
        aim = math.hypot(tx - s.x, ty - s.y)
        lv = int(np.argmin([abs(r - aim) for r in s.shell_ranges]))
        fire = 1 if (abs(dt_) < 0.08 and aim <= s.shell_ranges[-1] + 30.0) else 0
        a = np.array([2, turn, tur, lv, fire] + [0] * (n - 5), dtype=np.int64)
    else:
        p = raid_guard_point(w, me, memo)
        tx, ty = p if p is not None else memo["station"]
        thr, turn = _steer(s, tx, ty, stop_r=60.0)
        a = np.array([thr, turn, 1] + [0] * (n - 3), dtype=np.int64)
    return _mirror_inputs(env, me, a)


# the attacking fleet: (along, across) px from the guide (狗子号) in the
# frame pointing at the lair; escorts screen ahead / on the flanks
RAID_SLOTS = {"battleship": [(0.0, 0.0), (0.0, -300.0), (0.0, 300.0)],
              "cruiser": [(180.0, -260.0), (180.0, 260.0), (180.0, 0.0)],
              "destroyer": [(380.0, -480.0), (380.0, 480.0), (420.0, 0.0)],
              "submarine": [(600.0, 0.0)]}
RAID_STANDOFF = 0.85           # x main-gun range: where the guide stops from its target
RAID_CV_BACK = 1100.0          # px the carrier keeps behind the guide


def raid_fleet_env(env, me: str, memo: dict) -> np.ndarray:
    """The raid fleet's scripted captains: warships advance on the lair in
    formation (raid_warship), the carrier follows behind and runs the air
    wing (raid_carrier), the submarine hunts ahead (adaptive_sub, steered
    at the lair), supply ships as usual (supply_captain)."""
    w = env._world
    sm = env._smuggle
    s = w.ships[me]
    lair = w.ships[sm["raid"]["lair"]]
    memo["lair"] = (lair.x, lair.y)
    order = ("battleship", "cruiser", "destroyer")
    mine = [k for k, o in w.ships.items() if o.team == s.team]
    live = [k for k in mine if not w.ships[k].dead and w.ships[k].ship_class in order]
    memo["guide"] = (min(live, key=lambda k: (order.index(w.ships[k].ship_class), k))
                     if live else me)
    if "slot" not in memo:
        same = sorted(k for k in mine if w.ships[k].ship_class == s.ship_class)
        sl = RAID_SLOTS.get(s.ship_class, [(0.0, 0.0)])
        memo["slot"] = sl[same.index(me) % len(sl)]
    c = s.ship_class
    if c in order:
        a = raid_warship(w, me, memo)
    elif c == "carrier":
        a = raid_carrier(w, me, memo)
    elif c == "submarine":
        if not memo.get("raid_init"):
            memo["raid_init"] = True
            memo["missile_foe"] = False        # no missile ships among the pirates
        if "seen" not in memo:
            memo["seen"] = memo["lair"]
        return adaptive_sub_env(env, me, memo)
    else:
        return scripted_env(env, me, memo)
    return _mirror_inputs(env, me, a)


def _raid_frame(w, memo):
    g = w.ships[memo["guide"]]
    lx, ly = memo["lair"]
    ax = math.atan2(ly - g.y, lx - g.x)
    return g, ax


def raid_warship(w, me: str, memo: dict) -> np.ndarray:
    """狗子号 / 小狗子号 / 柯基号 in the raid: the guide (狗子号, else the
    next warship) steams for the lair and stops at RAID_STANDOFF x its gun
    range from the nearest big target in sight (steam BB / mothership /
    lair); escorts keep their RAID_SLOTS station on the guide. Guns and
    turret on the env's priority target (steam > mothership > lair, skiffs
    close by first), 8-missile salvos at big targets, torpedoes at ships
    (never at the lair or skiffs) inside 600 px."""
    s = w.ships[me]
    cfg = w.cfg
    n = len(ACTION_SHAPE)
    g, ax = _raid_frame(w, memo)
    lx, ly = memo["lair"]
    big = [(math.hypot(o.x - s.x, o.y - s.y), k, o) for k, o in w.ships.items()
           if o.team != s.team and not o.dead and o.ship_class in RAID_BIG
           and w.can_see(me, k)]
    if g is s:
        stand = RAID_STANDOFF * s.max_range
        if big and min(big)[0] <= stand:
            o = min(big)[2]
            spd = math.hypot(s.vx, s.vy)
            want = math.atan2(o.y - s.y, o.x - s.x)
            dh = _wrap(want - s.heading)
            turn = 0 if dh > 0.05 else (2 if dh < -0.05 else 1)
            thr = 0 if spd > 1.5 else 1
        else:
            thr, turn = _steer(s, lx, ly, stop_r=stand)
    else:
        al, ac = memo["slot"]
        tx = g.x + al * math.cos(ax) - ac * math.sin(ax)
        ty = g.y + al * math.sin(ax) + ac * math.cos(ax)
        m = cfg.map_size
        tx, ty = min(max(tx, 60.0), m - 60.0), min(max(ty, 60.0), m - 60.0)
        thr, turn = _steer(s, tx, ty, stop_r=50.0)
        if big and min(big)[0] <= 0.7 * s.max_range and math.hypot(tx - s.x, ty - s.y) < 200.0:
            thr = 0 if math.hypot(s.vx, s.vy) > 1.5 else 1   # in range of a big one: hold
    k = w.nearest_enemy(me)
    o = w.ships[k] if k is not None else None
    fire = launch = cmd = lv = 0
    tur = 1
    if o is not None and not o.dead and w.can_see(me, k):
        d = math.hypot(o.x - s.x, o.y - s.y)
        t = d / max(s.shell_speed, 1e-6)
        aim = math.atan2(o.y + o.vy * t - s.y, o.x + o.vx * t - s.x)
        dt_ = _wrap(aim - s.turret)
        tur = 0 if dt_ > 0.02 else (2 if dt_ < -0.02 else 1)
        lv = int(np.argmin([abs(r - d) for r in s.shell_ranges]))
        if not o.submerged and d <= s.max_range and abs(dt_) < max(s.fire_control_arc, 0.06):
            fire = 1
        if (o.ship_class in RAID_BIG and d > cfg.missile_min_range and s.has_vls
                and d <= max(s.radar_range, s.sight(cfg))):
            cmd = 4
        if (d < 600.0 and o.ship_class in ("steam", "smuggler")
                and lane_clear(w, me, math.atan2(o.y - s.y, o.x - s.x), target=k)):
            kk, off = s.best_tube(cfg)
            if kk >= 0 and off <= math.radians(cfg.torpedo_arc_deg):
                launch = 1
    a = [thr, turn, tur, lv, fire, launch, cmd] + [0] * (n - 7)
    return np.array(a[:n], dtype=np.int64)


def raid_carrier(w, me: str, memo: dict) -> np.ndarray:
    """鹈鹕号 in the raid: keep RAID_CV_BACK px behind the guide (on the
    line from the lair), run from any enemy closer than SMUG_CV_KEEP px,
    air wing as in 缉私 (smuggle_air_choice: attack planes on the skiff
    swarm, anti-ship missiles on the big ships, the nearest to our fleet
    first)."""
    s = w.ships[me]
    n = len(ACTION_SHAPE)
    g, ax = _raid_frame(w, memo)
    m = w.cfg.map_size
    if g is s:
        tx, ty = s.x, s.y
    else:
        tx, ty = g.x - RAID_CV_BACK * math.cos(ax), g.y - RAID_CV_BACK * math.sin(ax)
    foes = [o for k, o in w.ships.items()
            if o.team != s.team and not o.dead and not o.submerged and w.can_see(me, k)]
    near = min(foes, key=lambda o: math.hypot(o.x - s.x, o.y - s.y), default=None)
    if near is not None and math.hypot(near.x - s.x, near.y - s.y) < SMUG_CV_KEEP:
        away = math.atan2(s.y - near.y, s.x - near.x)
        tx, ty = s.x + 300.0 * math.cos(away), s.y + 300.0 * math.sin(away)
    tx, ty = min(max(tx, CARRIER_MARGIN), m - CARRIER_MARGIN), \
        min(max(ty, CARRIER_MARGIN), m - CARRIER_MARGIN)
    thr, turn = _steer(s, tx, ty, stop_r=60.0)
    cmd, lv = smuggle_air_choice(w, me, s)
    a = [thr, turn, 1, lv, 0, 0, cmd] + [0] * (n - 7)
    return np.array(a[:n], dtype=np.int64)


SCRIPTED_BY_CLASS = {"steam": steam_captain_env, "submarine": adaptive_sub_env,
                     "destroyer": asw_hunter_env, "supply": supply_captain_env,
                     "pirate": pirate_captain_env, "freighter": freighter_captain_env,
                     "skiff": skiff_captain_env, "smuggler": smuggler_captain_env,
                     "carrier": carrier_captain_env}


def scripted_env(env, me: str, memo: dict) -> np.ndarray:
    """The scripted captain for ``me``'s ship class (steam captain, torpedo
    sub, ASW hunter, supply captain); other classes hold."""
    cls = env._world.ships[me].ship_class
    sm = getattr(env, "_smuggle", None)
    if sm and sm.get("raid") and cls == "steam":
        return raid_steam_env(env, me, memo)
    fn = SCRIPTED_BY_CLASS.get(cls)
    if fn is None:
        return np.array([1, 1, 1] + [0] * (len(ACTION_SHAPE) - 3), dtype=np.int64)
    return fn(env, me, memo)
