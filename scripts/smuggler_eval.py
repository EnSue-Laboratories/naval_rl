#!/usr/bin/env python
"""缉私 (anti-smuggling) scenario: the fleet guards a zone on the west side;
10 smuggling motherships (走私母船, 11500 HP, armoured, 2 MGs) come in from
the east in groups (3/3/2/2 at 0/55/110/160 s) and launch Somali skiffs as
escorts. Each mothership that gets into the zone is a leak; more than 3
leaks loses. Only motherships count.

    python scripts/smuggler_eval.py --matches 8 \\
        --fleet battleship=CKPT cruiser=CKPT cruiser=CKPT destroyer=CKPT \\
                destroyer=CKPT submarine=CKPT supply=scripted supply=scripted \\
        [--record --replays-dir DIR] [--hp 11500] [--out rows.json]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naval import ships as ships_mod
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
from naval.scripted import scripted_env
from train.train_fleet import load_net

GROUPS = [(0.0, 3), (55.0, 3), (110.0, 2), (160.0, 2)]   # (arrival s, motherships)


def schedule(n_ships, seed, wave_every=50.0, wave_min=3, wave_max=5):
    """[(arrival s, count)]: the classic 3/3/2/2 for 10 motherships, else
    waves of wave_min..wave_max every wave_every s (seeded)."""
    if n_ships == sum(n for _, n in GROUPS):
        return list(GROUPS)
    rng = np.random.default_rng(seed + 4242)
    out, t, left = [], 0.0, n_ships
    while left > 0:
        n = min(left, int(rng.integers(wave_min, wave_max + 1)))
        out.append((t, n))
        left -= n
        t += wave_every
    return out


def build(fleet, map_size, n_skiffs, record, replays_dir, timeout, n_ships=10,
          agile_sub=False, prerefit=False):
    agents = ([f"f{i}" for i in range(len(fleet))]
              + [f"s{i}" for i in range(n_ships)]
              + [f"k{i}" for i in range(n_skiffs)])
    cfg = MatchConfig(shaping=False, action_repeat=5, timeout_s=timeout,
                      friendly_fire=True, map_size=map_size)
    ships_mod.set_agile_submarine(agile_sub)
    ships_mod.set_refit(not prerefit)
    if agile_sub:
        cfg = dataclasses.replace(cfg, dive_time=ships_mod.AGILE_SUB_DIVE_TIME)
    return NavalParallelEnv(cfg, record_replays=record, replays_dir=replays_dir,
                            agents=agents)


def _spread(n, lo, hi):
    return [lo + (hi - lo) * (j + 0.5) / n for j in range(n)]


def big_fleet_spawns(fleet, order, zone, line_x, m):
    """Layout for fleets bigger than the default 8: battleships in the middle
    of the screen line, cruisers / destroyers spread along it (a second row
    60 px further east), submarines 250 px ahead, supply ships behind the
    screen next to the zone."""
    cx, cy, r = zone
    out = {}
    by = {c: [i for i in order if fleet[i] == c] for c in set(fleet)}
    bb, sup, sub = by.get("battleship", []), by.get("supply", []), by.get("submarine", [])
    rest = [i for i in order if fleet[i] not in ("battleship", "supply", "submarine")]
    for i, y in zip(bb, _spread(len(bb), cy - 120.0 * len(bb), cy + 120.0 * len(bb))):
        out[f"f{i}"] = ((line_x, y), 0.0)
    span = min(m / 2.0 - 120.0, 160.0 * max(1, len(rest)) / 2.0 + 200.0)
    for j, (i, y) in enumerate(zip(rest, _spread(len(rest), cy - span, cy + span))):
        out[f"f{i}"] = ((line_x + 60.0 + 60.0 * (j % 2), y), 0.0)
    for i, y in zip(sub, _spread(len(sub), cy - 300.0, cy + 300.0)):
        out[f"f{i}"] = ((line_x + 250.0, y), 0.0)
    for i, y in zip(sup, _spread(len(sup), cy - 110.0 * len(sup), cy + 110.0 * len(sup))):
        out[f"f{i}"] = ((cx + r + 40.0, y), 0.0)
    return out


def far_sub_spawns(spawns, fleet, zone, m, gap=650.0):
    """--sub-spawn far (wpd 2026-12-13: 让她离狗子号远一点): move each
    submarine round the zone on its south flank, keeping its distance to the
    zone centre, to the first bearing at least ``gap`` px from every
    battleship (as far as the map allows)."""
    cx, cy, _ = zone
    bbs = [spawns[f"f{i}"][0] for i, c in enumerate(fleet) if c == "battleship"]
    for i, c in enumerate(fleet):
        if c != "submarine":
            continue
        (x, y), hd = spawns[f"f{i}"]
        rad = math.hypot(x - cx, y - cy)
        best = (x, y)
        for deg in range(0, 91):
            th = math.radians(deg)
            px, py = cx + rad * math.cos(th), min(m - 80.0, cy + rad * math.sin(th))
            best = (px, py)
            if all(math.hypot(px - bx, py - by) >= gap for bx, by in bbs):
                break
        spawns[f"f{i}"] = (best, hd)


def options(env, fleet, seed, zone, args):
    m = env.cfg.map_size
    rng = np.random.default_rng(seed + 991)
    classes, teams, spawns, names = {}, {}, {}, {}
    cx, cy, r = zone
    # the fleet: a screen between the zone and the east, BB in the middle
    line_x = cx + r + args.screen
    # carriers (鹈鹕号) stay out of the screen layout: they start on the zone
    # centre and keep station behind the fleet (scripted), the other ships
    # spawn exactly as without them
    cvs = [i for i, c in enumerate(fleet) if c == "carrier"]
    for j, i in enumerate(cvs):
        classes[f"f{i}"], teams[f"f{i}"] = "carrier", 0
        spawns[f"f{i}"] = ((cx, cy + 160.0 * (j - (len(cvs) - 1) / 2.0)), 0.0)
    core = [c for c in fleet if c != "carrier"]
    order = sorted((i for i in range(len(fleet)) if fleet[i] != "carrier"),
                   key=lambda i: {"battleship": 0, "cruiser": 1, "destroyer": 2,
                                  "submarine": 3, "supply": 4}.get(fleet[i], 5))
    ys = [cy + d for d in (0, -220, 220, -440, 440, -650, 650, 0)]
    cnt = {c: core.count(c) for c in set(core)}
    big = (len(core) > 8 or cnt.get("submarine", 0) > 1 or cnt.get("supply", 0) > 2
           or sum(cnt.get(c, 0) for c in ("battleship", "cruiser", "destroyer")) > 7)
    if big:
        spawns.update(big_fleet_spawns(fleet, order, zone, line_x, m))
        for i in order:
            classes[f"f{i}"], teams[f"f{i}"] = fleet[i], 0
    for k, i in enumerate([] if big else order):
        a = f"f{i}"
        classes[a], teams[a] = fleet[i], 0
        if fleet[i] == "supply":
            spawns[a] = ((cx + r + 40.0, cy + (90.0 if k % 2 else -90.0)), 0.0)
        elif fleet[i] == "submarine":
            spawns[a] = ((line_x + 250.0, cy + 120.0), 0.0)
        else:
            spawns[a] = ((line_x + (60.0 if fleet[i] != "battleship" else 0.0),
                          min(max(ys[k], 80.0), m - 80.0)), 0.0)
    if getattr(args, "sub_spawn", "default") == "far":
        far_sub_spawns(spawns, fleet, zone, m)
    arrivals = {}
    n = 0
    n_ships = getattr(args, "motherships", 10)
    for t, cnt in schedule(n_ships, seed, getattr(args, "wave_every", 50.0),
                           getattr(args, "wave_min", 3), getattr(args, "wave_max", 5)):
        ylist = sorted(rng.uniform(0.12, 0.88, size=cnt) * m)
        for y in ylist:
            a = f"s{n}"
            classes[a], teams[a] = "smuggler", 1
            spawns[a] = ((m - 80.0, float(y)), math.pi)
            names[a] = f"走私{n + 1}"
            arrivals[a] = t
            n += 1
    skiffs = [a for a in env.possible_agents if a.startswith("k")]
    for j, a in enumerate(skiffs):
        classes[a], teams[a] = "skiff", 1
        spawns[a] = ((m - 20.0, 20.0 + j), math.pi)     # parked off-play (dead)
    return {"classes": classes, "teams": teams, "spawns": spawns, "names": names,
            "smuggle": {"team": 1, "ships": arrivals, "skiffs": skiffs, "zone": zone,
                        "max_leaks": getattr(args, "max_leaks", 3),
                        "launch_every": args.launch_every,
                        "launch_n": args.launch_n, "launch_cap": args.launch_cap,
                        "launch_first": getattr(args, "launch_first", None),
                        "launch_on_detect": getattr(args, "launch_on_detect", False),
                        "duel": getattr(args, "duel", False),
                        "priority": not args.no_priority}}


def run(args):
    if args.hp:
        sm = ships_mod.SHIP_CLASSES["smuggler"]
        ships_mod.SHIP_CLASSES["smuggler"] = dataclasses.replace(sm, max_hp=float(args.hp))
    if args.counts:          # composition: class=count, checkpoints from --ckpt class=path
        ck = dict(x.split("=", 1) for x in args.ckpt)
        args.fleet = [f"{c}={ck.get(c, 'scripted')}"
                      for c, n in (x.split("=", 1) for x in args.counts) for _ in range(int(n))]
    specs = [s.split("=", 1) for s in args.fleet]
    fleet = [c for c, _ in specs]
    pol, nets = {}, {}
    for i, (c, p) in enumerate(specs):
        pol[f"f{i}"] = p
        if p != "scripted" and p not in nets:
            nets[p] = load_net(p).eval()
    m = args.map_size
    zone = (args.zone_x, m / 2.0, args.zone_r)
    env = build(fleet, m, args.skiffs, args.record, args.replays_dir, args.timeout,
                n_ships=args.motherships, agile_sub=args.agile_sub,
                prerefit=args.prerefit)
    cls_of = {f"f{i}": c for i, c in enumerate(fleet)}
    rows = []
    for k in range(args.matches):
        seed = args.seed_base + k
        torch.manual_seed(seed)
        obs, _ = env.reset(seed=seed, options=options(env, fleet, seed, zone, args))
        wall0 = time.time()
        memo = defaultdict(dict)
        # where each fleet ship spends the match: px from the zone centre
        dist_sum, dist_n, death_t = defaultdict(float), defaultdict(int), {}
        path, last, pos_s, pos_q = defaultdict(float), {}, defaultdict(lambda: [0.0, 0.0]), \
            defaultdict(lambda: [0.0, 0.0])
        bb = next((a for a, c in cls_of.items() if c == "battleship"), None)
        bbd_sum, bbd_n = defaultdict(float), defaultdict(int)   # sub <-> 狗子号
        while env.agents:
            w = env._world
            for a in cls_of:
                s = w.ships[a]
                if s.dead:
                    death_t.setdefault(a, round(w.t, 1))
                else:
                    dist_sum[a] += math.hypot(s.x - zone[0], s.y - zone[1])
                    dist_n[a] += 1
                    if a in last:
                        path[a] += math.hypot(s.x - last[a][0], s.y - last[a][1])
                    last[a] = (s.x, s.y)
                    if cls_of[a] == "submarine" and bb is not None and not w.ships[bb].dead:
                        bbd_sum[a] += math.hypot(s.x - w.ships[bb].x, s.y - w.ships[bb].y)
                        bbd_n[a] += 1
                    for j, v in enumerate((s.x, s.y)):
                        pos_s[a][j] += v
                        pos_q[a][j] += v * v
            acts, groups = {}, defaultdict(list)
            for a in env.possible_agents:
                if w.ships[a].dead:
                    continue
                if a in pol and pol[a] != "scripted":
                    groups[pol[a]].append(a)
                else:
                    if args.intel and a in pol:   # shore radar: where the mothership is
                        sm_ = env._smuggle
                        live = [w.ships[b] for b in sm_["ships"] if b in sm_["arrived"]
                                and b not in sm_["resolved"] and not w.ships[b].dead]
                        if live:
                            o = min(live, key=lambda o: math.hypot(o.x - zone[0], o.y - zone[1]))
                            memo[a]["seen"] = (o.x, o.y)
                    acts[a] = scripted_env(env, a, memo[a])
            for p, ags in groups.items():
                x = torch.as_tensor(np.stack([obs[a] for a in ags]), dtype=torch.float32)
                with torch.no_grad():
                    at, _ = nets[p].sample(x)
                for a, row in zip(ags, at.numpy()):
                    acts[a] = row
            obs, _, _, _, _ = env.step(acts)
        w = env._world
        res = env._result
        mt = res.get("metrics") or {}
        sm = mt.get("smuggle") or {}
        kill_w, kill_c = defaultdict(int), defaultdict(int)
        dmg_c = defaultdict(float)
        kill_d = defaultdict(list)      # px from the zone centre of each kill
        moth = set(env._smuggle["ships"])
        death_by = {}                   # fleet losses: who / what sank them
        # automatic guns (Gatling "mg" / Phalanx "ciws"): sinks by class:battery,
        # Phalanx missile kills, torpedo launches held by IFF
        auto_sinks, auto_dmg = defaultdict(int), defaultdict(float)
        ciws_msl, torp_hold = defaultdict(int), defaultdict(int)
        for e in w.event_log:
            bat = e.get("battery")
            if e["type"] == "hit" and bat in ("mg", "ciws") and e.get("by") in cls_of:
                auto_dmg[f"{cls_of[e['by']]}:{bat}"] += float(e.get("damage", 0.0))
            elif e["type"] == "sink" and e.get("by") in cls_of and e["agent"] not in cls_of:
                kw = e.get("weapon") or bat or e.get("cause")
                if kw in ("mg", "ciws"):
                    auto_sinks[f"{cls_of[e['by']]}:{kw}"] += 1
            elif e["type"] == "ciws_kill" and "missile" in e and e.get("agent") in cls_of:
                ciws_msl[cls_of[e["agent"]]] += 1
            elif e["type"] == "torpedo_hold" and e.get("agent") in cls_of:
                torp_hold[cls_of[e["agent"]]] += 1
        # skiff kills by class:weapon; aircraft (鹈鹕号): launches, losses,
        # bombs, strafing, friendly fire by the air wing
        skiff_set = set(env._smuggle["skiffs"])
        skiff_kw = defaultdict(int)
        air = {"launched": defaultdict(int), "lost_by": defaultdict(int),
               "lost_other": defaultdict(int), "strafes": 0, "strafe_on_skiff": 0,
               "bombs": 0, "bomb_hits": defaultdict(int), "bomb_iff_holds": 0,
               "ff_hits": defaultdict(float), "dmg_moth": defaultdict(float),
               "dmg_skiff": defaultdict(float), "aew_lost": 0}
        cv = {a for a, c in cls_of.items() if c == "carrier"}
        for e in w.event_log:
            t_ = e["type"]
            if t_ == "sink" and e["agent"] in skiff_set:
                kw = e.get("weapon") or e.get("battery") or e.get("cause") or "?"
                skiff_kw[f"{cls_of.get(e.get('by'), e.get('by'))}:{kw}"] += 1
            if not cv:
                continue
            if t_ == "plane_launch" and e.get("agent") in cv:
                air["launched"][e.get("loadout")] += len(e.get("planes") or ())
            elif t_ == "plane_down" and e.get("agent") in cv:
                by = e.get("by")
                cl = cls_of.get(by) or (w.ships[by].ship_class if by in w.ships else by)
                air["lost_by"][f"{e.get('kind')}:{cl}:{e.get('weapon')}"] += 1
                air["aew_lost"] += e.get("kind") == "aew"
            elif t_ == "plane_lost" and e.get("agent") in cv:
                air["lost_other"][e.get("reason")] += 1
            elif t_ == "strafe" and e.get("agent") in cv:
                air["strafes"] += 1
                air["strafe_on_skiff"] += e.get("on") in skiff_set
            elif t_ == "bomb_drop" and e.get("agent") in cv:
                air["bombs"] += 1
            elif t_ == "bomb_burst" and e.get("agent") in cv:
                for h in e.get("hit") or ["miss"]:
                    air["bomb_hits"]["own" if h in cls_of else "skiff" if h in skiff_set
                                     else "mothership" if h in moth else h] += 1
            elif t_ == "bomb_iff_hold" and e.get("agent") in cv:
                air["bomb_iff_holds"] += 1
            elif t_ == "hit" and e.get("by") in cv:
                wk = e.get("weapon") or e.get("battery") or e.get("cause") or "?"
                if e.get("on") in cls_of:
                    air["ff_hits"][f"{cls_of[e['on']]}:{wk}"] += float(e.get("damage", 0.0))
                elif e.get("on") in moth:
                    air["dmg_moth"][wk] += float(e.get("damage", 0.0))
                elif e.get("on") in skiff_set:
                    air["dmg_skiff"][wk] += float(e.get("damage", 0.0))
        for e in w.event_log:
            if e["type"] == "sink" and e["agent"] in cls_of:
                by = e.get("by")
                kw = e.get("weapon") or e.get("battery") or e.get("cause") or "?"
                death_by[f"{e['agent']}:{cls_of[e['agent']]}"] = (
                    f"{cls_of.get(by, w.ships[by].ship_class if by in w.ships else by)}:{kw}")
            if e["type"] == "sink" and e["agent"] in moth:
                v = w.ships[e["agent"]]
                kill_d[cls_of.get(e.get("by"), str(e.get("by")))].append(
                    round(math.hypot(e.get("x", v.x) - zone[0], e.get("y", v.y) - zone[1])))
                kw = e.get("weapon") or e.get("battery") or e.get("cause") or "main"
                kill_w[f"{cls_of.get(e.get('by'), e.get('by'))}:{kw}"] += 1
                kill_c[cls_of.get(e.get("by"), str(e.get("by")))] += 1
            elif e["type"] == "hit" and e.get("on") in moth and e.get("by") in cls_of:
                dmg_c[cls_of[e["by"]]] += e.get("damage", 0.0)
        # closest a sunk mothership got to the zone edge
        row = {"seed": seed, "winner": res.get("winner"), "reason": res.get("reason"),
               "win": res.get("winner") == "team_0",
               "leaks": sm.get("leaks"), "intercepted": sm.get("intercepted"),
               "time_s": mt.get("time_s"), "leak_list": sm.get("leak_list"),
               "sunk_list": sm.get("sunk_list"),
               "skiffs_launched": sm.get("skiffs_launched"),
               "skiffs_sunk": sm.get("skiffs_sunk"), "no_slot": sm.get("no_slot"),
               "mothership_kills": dict(kill_w), "mothership_kills_by_class": dict(kill_c),
               "mothership_damage_by_class": {c: round(v) for c, v in dmg_c.items()},
               "mothership_kill_dist_by_class": dict(kill_d),
               "mean_dist_from_zone": {f"{a}:{cls_of[a]}": round(dist_sum[a] / dist_n[a])
                                       for a in cls_of if dist_n[a]},
               "death_t": {f"{a}:{cls_of[a]}": t for a, t in death_t.items()},
               # movement while afloat: path length (px) and the spread of
               # positions (px, sqrt of the summed x / y variances)
               "sub_dist_to_bb": {f"{a}:{cls_of[a]}": round(bbd_sum[a] / bbd_n[a])
                                  for a in cls_of if bbd_n[a]},
               "path_px": {f"{a}:{cls_of[a]}": round(path[a]) for a in cls_of if dist_n[a]},
               "pos_spread_px": {f"{a}:{cls_of[a]}": round(math.sqrt(max(0.0, sum(
                   pos_q[a][j] / dist_n[a] - (pos_s[a][j] / dist_n[a]) ** 2 for j in (0, 1)))))
                   for a in cls_of if dist_n[a]},
               "death_by": death_by,
               "auto_gun_sinks": dict(auto_sinks),
               "auto_gun_damage": {k: round(v) for k, v in auto_dmg.items()},
               "ciws_missile_kills": dict(ciws_msl), "torpedo_iff_holds": dict(torp_hold),
               "wall_s": round(time.time() - wall0, 1),
               "fleet_lost": mt.get("fleet_lost"), "friendly_fire": mt.get("friendly_fire"),
               "boardings": mt.get("boardings"),
               "hp_end": {f"{a}:{cls_of[a]}": round(max(0.0, w.ships[a].hp))
                          for a in cls_of},
               "mothership_hp_end": {a: round(max(0.0, w.ships[a].hp)) for a in moth},
               "skiff_kills": dict(skiff_kw)}
        if cv:
            row["air"] = {k: (({kk: round(vv) for kk, vv in v.items()})
                              if isinstance(v, defaultdict) else v) for k, v in air.items()}
            row["air"]["planes_lost"] = sum(w.ships[a].planes_lost for a in cv)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if args.record and env.last_replay_path:
            print("replay:", env.last_replay_path, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fleet", nargs="+", default=[], help="class=ckpt|scripted (one per ship)")
    ap.add_argument("--counts", nargs="+", default=[],
                    help="fleet composition class=N (e.g. battleship=2 cruiser=4); "
                         "replaces --fleet, checkpoints from --ckpt")
    ap.add_argument("--ckpt", nargs="+", default=[],
                    help="with --counts: class=ckpt|scripted (default scripted)")
    ap.add_argument("--matches", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=81000)
    ap.add_argument("--map-size", type=float, default=2000.0)
    ap.add_argument("--zone-x", type=float, default=300.0)
    ap.add_argument("--zone-r", type=float, default=170.0)
    ap.add_argument("--screen", type=float, default=250.0,
                    help="px east of the zone edge where the fleet's screen starts")
    ap.add_argument("--skiffs", type=int, default=30, help="skiff slots (max afloat)")
    ap.add_argument("--launch-every", type=float, default=30.0)
    ap.add_argument("--launch-n", type=int, default=3)
    ap.add_argument("--launch-cap", type=int, default=9)
    ap.add_argument("--launch-first", type=int, default=None,
                    help="skiffs in a mothership's first launch (default --launch-n)")
    ap.add_argument("--duel", action="store_true",
                    help="pure duel: no zone rule, win = motherships sunk, loss = our "
                         "ships sunk, timeout = draw; motherships hunt our ships")
    ap.add_argument("--intel", action="store_true",
                    help="scripted fleet ships get the most urgent mothership's position "
                         "as their search target (shore radar / data link)")
    ap.add_argument("--launch-on-detect", action="store_true",
                    help="a mothership starts launching only once it detects an enemy")
    ap.add_argument("--hp", type=float, default=None, help="override mothership HP")
    ap.add_argument("--no-priority", action="store_true",
                    help="fleet targets the nearest enemy (no mothership priority)")
    ap.add_argument("--timeout", type=float, default=None,
                    help="match clock (default 600 s, longer for more motherships)")
    ap.add_argument("--motherships", type=int, default=10)
    ap.add_argument("--max-leaks", type=int, default=None,
                    help="leaks allowed (default 3 per 10 motherships)")
    ap.add_argument("--wave-every", type=float, default=50.0,
                    help="s between waves (non-default counts)")
    ap.add_argument("--wave-min", type=int, default=3)
    ap.add_argument("--wave-max", type=int, default=5)
    ap.add_argument("--agile-sub", action="store_true",
                    default=os.environ.get("NAVAL_AGILE_SUB", "") == "1",
                    help="灵活猫猫号 buff: turn x1.5, submerged 12 kn, dive / surface 3 s "
                         "(also env NAVAL_AGILE_SUB=1)")
    ap.add_argument("--sub-spawn", choices=("default", "far"), default="default",
                    help="far: submarines start on the zone's south flank, >= 650 px "
                         "from the battleship, same distance to the zone")
    ap.add_argument("--prerefit", action="store_true",
                    help="the classes before the 2026-12-13 refit (8 MGs on 狗子号, "
                         "1 CIWS on 小狗子号 / 柯基号, 30 mm on 狗粮袋子号, no Phalanx / IFF)")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--replays-dir", default="replays/smuggle")
    ap.add_argument("--out", default=None)
    ap.add_argument("--launch-s", type=float, default=None,
                    help="carrier catapult launch interval in s (default cfg: 2; old: 8)")
    args = ap.parse_args()
    if args.launch_s is not None:
        os.environ["NAVAL_PLANE_LAUNCH_S"] = str(args.launch_s)
    if args.max_leaks is None:
        args.max_leaks = max(1, round(3 * args.motherships / 10))
    if args.timeout is None:
        n_waves = len(schedule(args.motherships, 0, args.wave_every, args.wave_min,
                               args.wave_max))
        args.timeout = max(600.0, args.wave_every * n_waves + 400.0)
    torch.set_num_threads(2)
    rows = run(args)
    n = len(rows)
    summ = {"matches": n, "wins": sum(r["win"] for r in rows),
            "leaks_mean": round(float(np.mean([r["leaks"] for r in rows])), 2),
            "time_mean": round(float(np.mean([r["time_s"] for r in rows])), 1)}
    print("SUMMARY", json.dumps(summ, ensure_ascii=False), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summ, "rows": rows},
                                             ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
