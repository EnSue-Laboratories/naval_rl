#!/usr/bin/env python
"""Fleet carrier battle: N x 狗子号 (battleship) vs M x 鹈鹕号 (carrier).

    python scripts/fleet_carrier.py --bbs 5 --cvs 3 --seeds 8 --json out.json

No rule changes: stock classes (refit on), scripted captains plus a little
team logic that lives only in this script:

* 狗子号 fleet ("goz", team 0): a line abreast, SLOT px between ships,
  advancing on a shared guide point = a carrier any BB sees on radar, else
  the carriers' position backtracked from the 小鹈鹕 any BB sees (outbound
  planes came from it, homebound ones fly to it; one shared plot = a
  datalink), else the far side of the map. Slots are kept in lateral order
  (no crossing) so the line sweeps wide and the ships don't all eat the same
  strike. A BB that holds a carrier on its own radar (800 px) drops out of
  the line and plays ``naval.scripted.bb_hunter`` (chase, guns, 8-missile
  salvos, torpedoes).
* 鹈鹕号 group ("pelican", team 1): ``carrier_captain``'s kite (KITE px
  from the nearest BB, run inside CLOSE) with two fleet tweaks: the kite
  point on the circle must also be >= CLOSE from every other BB and >= SEP
  from the other carriers (no collisions, no herding into one spot), and
  when running it flees from all BBs inside CLOSE at once. Strikes focus
  fire: the team target is the BB nearest the carrier group whose HP is
  not already covered by the whole group's inbound missiles (x0.3 hit
  share); a carrier that has it in strike radius aims its designator at
  it and orders an aimed strike (air order 3), else a normal strike (1).
  Loadouts as ``carrier_air_choice`` (refit2: anti-ship missiles while the
  target has SAM cover, torpedo bombers / attack planes once it is gone).

Mixed fleet (``--fleet battleship:1,cruiser:2,destroyer:2``): the "goz" side
is any mix of 狗子号 / 小狗子号 / 柯基号 in the same line abreast; escorts
(cruiser / destroyer) keep station (coast when ahead of the line) and only
break off to hunt an enemy within ESCORT_ENGAGE px (the cruiser's satellite
sees the whole map, so "in sight" is not enough). Ships are still named
bb0..bbN in the results. ``--prerefit2``: the classes before modernization
round 2 (no SAMs / helicopter / torpedo bombers / attack planes).

Spawns: map 4000, BBs in a north-south line at x = 800 (SLOT apart), the
carriers in a loose triangle around x = 3200 (gap 2400), +-80 px jitter
from the seed; swap = sides exchanged. Decisions every 5 ticks (0.5 s).
Result: a side annihilated loses (both = draw); at the timeout the higher
team hull-HP fraction (sum hp / sum max hp, sunk = 0) wins, |diff| < 0.01
= draw.
"""
from __future__ import annotations

import argparse
import os
import dataclasses
import json
import math
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from naval import ships as ships_mod  # noqa: E402
from naval.config import MatchConfig  # noqa: E402
from naval.env import ACTION_SHAPE, NavalParallelEnv  # noqa: E402
from naval.scripted import (carrier_air_choice, _mirror_inputs, _steer, _wrap,  # noqa: E402
                            bb_hunter, CARRIER_KITE, CARRIER_MARGIN, CARRIER_TOO_CLOSE)

ACTION_REPEAT = 5
DRAW_EPS = 0.01
SLOT = 320.0          # px between BBs in the line
SEP = 320.0           # px: min spacing of a carrier's kite point from the other carriers
ESCORT_ENGAGE = 900.0  # px: an escort breaks formation for an enemy this close
ESCORT_MSL = [1e9]     # --escort-missile-range: escorts' salvos only inside this (px)
CLASS_CN = {"battleship": "狗子号", "cruiser": "小狗子号", "destroyer": "柯基号"}
N_ACT = len(ACTION_SHAPE)


# --------------------------------------------------------------------------- BBs
def bb_team_plot(w, bbs, team):
    """Shared guide point for the BB line (see module doc)."""
    seen = []
    for a in bbs:
        s = w.ships[a]
        if s.dead:
            continue
        for k, o in w.ships.items():
            if o.team != s.team and not o.dead and w.can_see(a, k):
                seen.append((o.x, o.y))
    if seen:
        team["plot"] = (sum(p[0] for p in seen) / len(seen), sum(p[1] for p in seen) / len(seen))
        team["plot_t"] = w.t
        return
    pts = []
    for a in bbs:
        s = w.ships[a]
        if s.dead:
            continue
        sight = s.sight(w.cfg)
        for p in w.planes:
            if w.ships[p.owner].team == s.team or math.hypot(p.x - s.x, p.y - s.y) > sight:
                continue
            if p.kind in ("aew", "helo"):   # orbits its carrier / no carrier: no useful track
                continue
            sg = -1.0 if p.state in ("o", "out") else 1.0
            pts.append((p.x + sg * 700.0 * math.cos(p.heading),
                        p.y + sg * 700.0 * math.sin(p.heading)))
    if pts:
        team["plot"] = (sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts))
        team["plot_t"] = w.t


def bb_fleet(env, me, memo, team, bbs):
    w = env._world
    s = w.ships[me]
    a = bb_hunter(w, me, memo)
    escort = s.ship_class != "battleship"
    contact = any(o.team != s.team and not o.dead and w.can_see(me, k)
                  and (not escort or math.hypot(o.x - s.x, o.y - s.y) <= ESCORT_ENGAGE)
                  for k, o in w.ships.items())
    if contact:
        return _mirror_inputs(env, me, a)
    m = w.cfg.map_size
    live = [b for b in bbs if not w.ships[b].dead]
    cx = sum(w.ships[b].x for b in live) / len(live)
    cy = sum(w.ships[b].y for b in live) / len(live)
    gx, gy = team.get("plot") or team["far"]
    if team.get("plot") and math.hypot(gx - cx, gy - cy) < 250.0 and w.t - team.get("plot_t", 0) > 30:
        team["plot"] = None                           # stale plot reached: back to the far side
        gx, gy = team["far"]
    ang = math.atan2(gy - cy, gx - cx)
    px, py = -math.sin(ang), math.cos(ang)            # lateral unit vector
    order = sorted(live, key=lambda b: (w.ships[b].x - cx) * px + (w.ships[b].y - cy) * py)
    off = (order.index(me) - (len(order) - 1) / 2.0) * SLOT
    # aim 600 px ahead of the ship along the advance, on its slot line
    along = (s.x - cx) * math.cos(ang) + (s.y - cy) * math.sin(ang)
    tx = cx + math.cos(ang) * (along + 600.0) + px * off
    ty = cy + math.sin(ang) * (along + 600.0) + py * off
    # don't overshoot the guide point by much
    tx, ty = min(max(tx, 120.0), m - 120.0), min(max(ty, 120.0), m - 120.0)
    want = math.atan2(ty - s.y, tx - s.x)
    dh = _wrap(want - s.heading)
    a[1] = 0 if dh > 0.05 else (2 if dh < -0.05 else 1)
    tw = math.atan2(gy - s.y, gx - s.x)
    dt_ = _wrap(tw - s.turret)
    a[2] = 0 if dt_ > 0.02 else (2 if dt_ < -0.02 else 1)
    a[0] = 2
    if escort:                                        # keep station with the line
        cal = sum(((w.ships[b].x - cx) * math.cos(ang) + (w.ships[b].y - cy) * math.sin(ang))
                  for b in live) / len(live)
        if along - cal > 60.0:
            a[0] = 1
        a[4] = 0 if not any(o.team != s.team and not o.dead
                            and math.hypot(o.x - s.x, o.y - s.y) <= s.max_range
                            for o in w.ships.values()) else a[4]
        if not any(o.team != s.team and not o.dead and w.can_see(me, k_)
                   and math.hypot(o.x - s.x, o.y - s.y) <= w.cfg.missile_speed
                   * w.cfg.missile_max_flight * 0.85
                   and math.hypot(o.x - s.x, o.y - s.y) <= ESCORT_MSL[0]
                   for k_, o in w.ships.items()):
            a[6] = 0                                  # salvos only at targets in missile reach
        a[5] = 0
    return _mirror_inputs(env, me, a)


# ------------------------------------------------------------------- carriers
def cv_team_target(w, cvs):
    """Focus-fire target: the BB nearest the carrier group, skipping ones
    whose HP the group's inbound missiles already cover."""
    live = [w.ships[c] for c in cvs if not w.ships[c].dead]
    if not live:
        return None
    team = live[0].team
    foes = [(k, o) for k, o in w.ships.items() if o.team != team and not o.dead and not o.submerged]
    if not foes:
        return None
    inbound = defaultdict(float)
    for p in w.planes:
        if p.owner in cvs and p.kind == "strike" and p.missiles > 0 and p.target:
            inbound[p.target] += p.missiles
    for mm in w.missiles:
        if mm.kind == "missile" and mm.owner in cvs:
            inbound[mm.target] += 1.0
    dmg = w.cfg.plane_missile_damage * 0.3

    def key(f):
        k, o = f
        d = min(math.hypot(o.x - c.x, o.y - c.y) for c in live)
        return (o.hp - inbound[k] * dmg <= 0.0, d, k)
    return min(foes, key=key)[0]


def cv_fleet(env, me, memo, team, cvs):
    w = env._world
    s = w.ships[me]
    m = w.cfg.map_size
    foes = [(math.hypot(o.x - s.x, o.y - s.y), k, o) for k, o in w.ships.items()
            if o.team != s.team and not o.dead and w.can_see(me, k)]
    if foes:
        memo["threats"] = [(o.x, o.y) for _, _, o in foes]
        memo["threat"] = True
    cmd, lv = carrier_air_choice(w, me, s)
    mates = [w.ships[c] for c in cvs if c != me and not w.ships[c].dead]
    th = memo.get("threat")
    aim = s.heading
    if th is None:
        thr, turn = _steer(s, m / 2.0, m / 2.0, stop_r=200.0)
    else:
        ex, ey = min(((x, y) for x, y in memo["threats"]),
                     key=lambda q: math.hypot(q[0] - s.x, q[1] - s.y))
        others = memo["threats"]
        d = math.hypot(s.x - ex, s.y - ey)
        kite = min(CARRIER_KITE, w.strike_radius() - 90.0)
        close = kite - (CARRIER_KITE - CARRIER_TOO_CLOSE)
        ang = math.atan2(s.y - ey, s.x - ex)
        lo, hi = CARRIER_MARGIN, m - CARRIER_MARGIN
        best = None
        for relax in (0, 1):                     # 1: drop the other-BB / mate checks
            for k in range(0, 25):
                for sg in ((1,) if k == 0 else (1, -1)):
                    a_ = ang + sg * k * math.radians(7.5)
                    px, py = ex + kite * math.cos(a_), ey + kite * math.sin(a_)
                    if not (lo <= px <= hi and lo <= py <= hi):
                        continue
                    if not relax and (
                            any(math.hypot(px - x, py - y) < close for x, y in others)
                            or any(math.hypot(px - c.x, py - c.y) < SEP for c in mates)):
                        continue
                    best = (px, py)
                    break
                if best:
                    break
            if best:
                break
        if best is None:
            best = (min(max(s.x, lo), hi), min(max(s.y, lo), hi))
        tx, ty = best
        near = [(x, y) for x, y in others if math.hypot(s.x - x, s.y - y) < close]
        if near:
            ax = sum(s.x - x for x, y in near)
            ay = sum(s.y - y for x, y in near)
            an = math.hypot(ax, ay) or 1.0
            tx = 0.5 * tx + 0.5 * (s.x + 400.0 * ax / an)
            ty = 0.5 * ty + 0.5 * (s.y + 400.0 * ay / an)
            tx, ty = min(max(tx, lo), hi), min(max(ty, lo), hi)
        # last-ditch: steer off a mate that is very close
        for c in mates:
            dd = math.hypot(s.x - c.x, s.y - c.y)
            if dd < 150.0:
                tx += (s.x - c.x) / max(dd, 1.0) * 200.0
                ty += (s.y - c.y) / max(dd, 1.0) * 200.0
        thr, turn = _steer(s, tx, ty, stop_r=40.0)
        if near:
            thr = 2
        aim = math.atan2(ey - s.y, ex - s.x)
    tgt = team.get("target")
    if cmd == 1 and tgt is not None:
        o = w.ships[tgt]
        lo = s.air_loadout if s.air_loadout in ("antiship", "torpedo", "attack") else "antiship"
        if math.hypot(o.x - s.x, o.y - s.y) <= w.strike_radius(lo) and w.can_see(me, tgt):
            aim = math.atan2(o.y - s.y, o.x - s.x)
            cmd = 3
    dt_ = _wrap(aim - s.turret)
    tur = 0 if dt_ > 0.03 else (2 if dt_ < -0.03 else 1)
    a = np.array(([thr, turn, tur, lv, 0, 0, cmd] + [0] * N_ACT)[:N_ACT], dtype=np.int64)
    return _mirror_inputs(env, me, a)


# ---------------------------------------------------------------------- match
def make_env(n_bb, n_cv, map_size, timeout, record, rdir, refit2=True):
    ships_mod.set_refit(True)
    ships_mod.set_refit2(refit2)
    cfg = dataclasses.replace(MatchConfig(), shaping=False, action_repeat=1,
                              timeout_s=timeout, timeout_hp_win=False, map_size=map_size)
    agents = [f"bb{i}" for i in range(n_bb)] + [f"cv{i}" for i in range(n_cv)]
    return NavalParallelEnv(cfg, record_replays=record, replays_dir=rdir, agents=agents)


def spawns(n_bb, n_cv, m, gap, swap, rng):
    xb = (m - gap) / 2.0
    xc = m - xb
    sp = {}
    for i in range(n_bb):
        y = m / 2.0 + (i - (n_bb - 1) / 2.0) * SLOT + rng.uniform(-80, 80)
        sp[f"bb{i}"] = [xb + rng.uniform(-80, 80), y]
    tri = [(0.0, -420.0), (150.0, 0.0), (0.0, 420.0), (200.0, -840.0), (200.0, 840.0)]
    if n_cv == 1:
        tri = [(0.0, 0.0)]
    elif n_cv == 2:
        tri = [(0.0, -300.0), (0.0, 300.0)]
    for i in range(n_cv):
        dx, dy = tri[i]
        sp[f"cv{i}"] = [xc + dx + rng.uniform(-80, 80), m / 2.0 + dy + rng.uniform(-80, 80)]
    out = {}
    for a, (x, y) in sp.items():
        if swap:
            x = m - x
        out[a] = ((x, y), 0.0 if x < m / 2.0 else math.pi)
    return out


def fleet_classes(spec, n_bb):
    """``battleship:1,cruiser:2,destroyer:2`` -> class per line slot; the
    battleships go in the middle of the line, escorts on the wings."""
    if not spec:
        return ["battleship"] * n_bb
    out = []
    for part in spec.split(","):
        c, n = part.split(":")
        out += [c.strip()] * int(n)
    big = [c for c in out if c == "battleship"]
    esc = [c for c in out if c != "battleship"]
    line = list(big)
    for k, c in enumerate(esc):          # alternate wings: escort, BB(s), escort
        if k % 2 == 0:
            line.append(c)
        else:
            line.insert(0, c)
    return line


def play(job):
    n_bb, n_cv, seed, swap, m, gap, timeout, record, rdir = job[:9]
    fspec = job[9] if len(job) > 9 else None
    refit2 = job[10] if len(job) > 10 else True
    ESCORT_MSL[0] = job[11] if len(job) > 11 else 1e9
    cls = fleet_classes(fspec, n_bb)
    n_bb = len(cls)
    env = make_env(n_bb, n_cv, m, timeout, record, rdir, refit2)
    bbs = [f"bb{i}" for i in range(n_bb)]
    cvs = [f"cv{i}" for i in range(n_cv)]
    rng = np.random.default_rng(seed)
    cnt_cls = defaultdict(int)
    names = {}
    for a, c in zip(bbs, cls):
        cnt_cls[c] += 1
        names[a] = f"{CLASS_CN.get(c, c)}{cnt_cls[c]}"
    opts = {"classes": {**{a: c for a, c in zip(bbs, cls)}, **{a: "carrier" for a in cvs}},
            "teams": {**{a: 0 for a in bbs}, **{a: 1 for a in cvs}},
            "spawns": spawns(n_bb, n_cv, m, gap, swap, rng),
            "names": {**names, **{a: f"鹈鹕号{i + 1}" for i, a in enumerate(cvs)}}}
    env.reset(seed=seed, options=opts)
    w = env._world
    side_cv = sum(w.ships[c].x for c in cvs) / n_cv
    bteam = {"far": (side_cv, m / 2.0)}
    cteam = {}
    dmg = defaultdict(float)          # "side:weapon" -> damage dealt
    gun_on_cv = defaultdict(float)    # BB gun damage on carriers
    launched = defaultdict(int)
    lost = defaultdict(int)
    sams = defaultdict(int)
    sinks = []
    orig = env._record_tick

    def tap(events, _orig=orig):
        for ev in events:
            t = ev.get("type")
            if t == "hit" and ev.get("by") in w.ships:
                side = "bb" if ev["by"] in bbs else "cv"
                wpn = ev.get("weapon") or ev.get("battery") or "main_guns"
                dmg[f"{side}:{wpn}"] += float(ev["damage"])
                if side == "bb" and ev.get("on") in cvs and wpn in ("main_guns", "main"):
                    gun_on_cv[ev["on"]] += float(ev["damage"])
            elif t == "plane_launch":
                launched[ev.get("loadout", "antiship")] += len(ev["planes"])
            elif t == "sam_launch" and ev.get("weapon"):
                sams[ev["weapon"]] += 1
            elif t == "helo_launch":
                launched["helo"] += 1
            elif t == "aew_launch":
                launched["aew"] += 1
            elif t == "plane_down":
                lost[f"{ev.get('kind')}:{ev.get('weapon')}"] += 1
            elif t == "plane_lost":
                lost[f"{ev.get('kind')}:{ev.get('reason')}"] += 1
            elif t == "sink":
                sinks.append((round(w.t, 1), ev.get("agent")))
        return _orig(events)
    env._record_tick = tap
    memos = {a: {} for a in bbs + cvs}
    acts = {}
    k = 0
    min_d = float("inf")
    peak_planes = 0
    t0 = time.perf_counter()
    while env.agents:
        if k % ACTION_REPEAT == 0:
            if any(not w.ships[b].dead for b in bbs):
                bb_team_plot(w, bbs, bteam)
            cteam["target"] = cv_team_target(w, cvs)
            for a in env.agents:
                if w.ships[a].dead:
                    acts[a] = np.array([1, 1, 1] + [0] * (N_ACT - 3), dtype=np.int64)
                elif a in bbs:
                    acts[a] = bb_fleet(env, a, memos[a], bteam, bbs)
                else:
                    acts[a] = cv_fleet(env, a, memos[a], cteam, cvs)
        env.step({a: acts[a] for a in env.agents})
        k += 1
        peak_planes = max(peak_planes, len(w.planes))
        for b in bbs:
            sb = w.ships[b]
            if sb.dead:
                continue
            for c in cvs:
                sc = w.ships[c]
                if not sc.dead:
                    min_d = min(min_d, math.hypot(sb.x - sc.x, sb.y - sc.y))
    wall = time.perf_counter() - t0

    def frac(team):
        hp = sum(0.0 if w.ships[a].dead else max(0.0, w.ships[a].hp) for a in team)
        return hp / sum(w.ships[a].max_hp for a in team)
    hb, hc = frac(bbs), frac(cvs)
    bb_dead = sum(w.ships[a].dead for a in bbs)
    cv_dead = sum(w.ships[a].dead for a in cvs)
    if bb_dead == n_bb and cv_dead == n_cv:
        res, how = "D", "mutual_kill"
    elif bb_dead == n_bb:
        res, how = "CV", "annihilated"
    elif cv_dead == n_cv:
        res, how = "BB", "annihilated"
    elif abs(hb - hc) < DRAW_EPS:
        res, how = "D", "timeout_close"
    else:
        res, how = ("BB" if hb > hc else "CV"), "timeout_hp"
    return {"n_bb": n_bb, "n_cv": n_cv, "seed": seed, "swap": swap, "result": res, "how": how,
            "t": round(w.t, 1), "bb_sunk": bb_dead, "cv_sunk": cv_dead,
            "hp_bb": round(hb, 3), "hp_cv": round(hc, 3), "sinks": sinks,
            "launched": dict(launched), "lost": dict(lost), "sams_fired": dict(sams),
            "classes": cls,
            "planes_lost": sum(w.ships[c].planes_lost for c in cvs),
            "min_dist": round(min_d), "gun_on_cv": {c: round(v) for c, v in gun_on_cv.items()},
            "dmg": {k_: round(v) for k_, v in dmg.items()}, "peak_planes": peak_planes,
            "wall_s": round(wall, 1), "sim_x": round(w.t / max(wall, 1e-9), 1),
            "replay": env.last_replay_path if record else None}


def summarize(rows):
    tally = defaultdict(int)
    for r in rows:
        tally[r["result"]] += 1
    n = len(rows)
    agg = lambda key: {k: sum(r[key].get(k, 0) for r in rows) / n  # noqa: E731
                       for k in sorted({k for r in rows for k in r[key]})}
    return {"tally": dict(tally), "n": n,
            "t_mean": round(sum(r["t"] for r in rows) / n, 1),
            "bb_sunk_mean": round(sum(r["bb_sunk"] for r in rows) / n, 2),
            "cv_sunk_mean": round(sum(r["cv_sunk"] for r in rows) / n, 2),
            "launched_mean": {k: round(v, 1) for k, v in agg("launched").items()},
            "lost_mean": {k: round(v, 1) for k, v in agg("lost").items()},
            "sams_mean": {k: round(v, 1) for k, v in agg("sams_fired").items()},
            "dmg_mean": {k: round(v) for k, v in agg("dmg").items()},
            "min_dist_min": min(r["min_dist"] for r in rows),
            "min_dist_mean": round(sum(r["min_dist"] for r in rows) / n),
            "gun_hit_matches": sum(1 for r in rows if r["gun_on_cv"]),
            "gun_on_cv_total": sum(sum(r["gun_on_cv"].values()) for r in rows),
            "sim_x_mean": round(sum(r["sim_x"] for r in rows) / n, 1),
            "wall_mean": round(sum(r["wall_s"] for r in rows) / n, 1),
            "peak_planes_max": max(r["peak_planes"] for r in rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bbs", type=int, default=5)
    ap.add_argument("--cvs", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=95000)
    ap.add_argument("--no-swap", action="store_true")
    ap.add_argument("--map-size", type=float, default=4000.0)
    ap.add_argument("--gap", type=float, default=2400.0)
    ap.add_argument("--timeout", type=float, default=1200.0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--json", default=None)
    ap.add_argument("--record", default=None, metavar="DIR")
    ap.add_argument("--fleet", default=None, metavar="CLS:N,...",
                    help="mixed goz side, e.g. battleship:1,cruiser:2,destroyer:2 (overrides --bbs)")
    ap.add_argument("--prerefit2", action="store_true",
                    help="classes before modernization round 2 (no SAMs / helo / new loadouts)")
    ap.add_argument("--escort-missile-range", type=float, default=1e9,
                    help="escorts fire anti-ship salvos only at targets this close (default: "
                         "anywhere in missile reach)")
    ap.add_argument("--launch-s", type=float, default=None,
                    help="carrier catapult launch interval in s (default cfg: 2; old: 8)")
    args = ap.parse_args()
    if args.launch_s is not None:
        os.environ["NAVAL_PLANE_LAUNCH_S"] = str(args.launch_s)
    swaps = (False,) if args.no_swap else (False, True)
    jobs = [(args.bbs, args.cvs, args.seed_base + k, s, args.map_size, args.gap, args.timeout,
             bool(args.record), args.record or "replays/fleet_carrier", args.fleet,
             not args.prerefit2, args.escort_missile_range)
            for k in range(args.seeds) for s in swaps]
    t0 = time.time()
    if args.jobs > 1:
        with Pool(args.jobs) as pool:
            rows = pool.map(play, jobs)
    else:
        rows = [play(j) for j in jobs]
    for r in rows:
        print(f"seed {r['seed']} swap {int(r['swap'])}: {r['result']:<2} {r['how']:<12} "
              f"t={r['t']:6.1f} sunk bb {r['bb_sunk']} cv {r['cv_sunk']} hp bb {r['hp_bb']:.2f} "
              f"cv {r['hp_cv']:.2f} dmin {r['min_dist']} launched {r['launched']} lost {r['lost']} "
              f"gun>cv {r['gun_on_cv']} dmg {r['dmg']} peak {r['peak_planes']} "
              f"x{r['sim_x']} ({r['wall_s']}s)", flush=True)
    s = summarize(rows)
    print(json.dumps(s, ensure_ascii=False))
    print(f"{args.bbs} BB vs {args.cvs} CV: CV {s['tally'].get('CV', 0)} - BB "
          f"{s['tally'].get('BB', 0)} - D {s['tally'].get('D', 0)}  ({len(rows)} matches, "
          f"{time.time() - t0:.0f}s)")
    if args.json:
        Path(args.json).write_text(json.dumps({"args": vars(args), "summary": s, "rows": rows},
                                              ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
