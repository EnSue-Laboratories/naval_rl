#!/usr/bin/env python
"""捅海盗老窝 (wpd 2026-12-14): the fleet raids the pirates' home base.

Map 4000. The lair (海盗老窝, stationary, 20000 HP, 10 MG nests + 8 coastal
guns 900 px, radar 1000) sits on the east side and pours out skiffs
(``--lair-n`` every ``--lair-every`` s into free skiff slots, ``--lair-total``
over the match, while it stands) from ``--exits`` harbour mouths over
+-``--arc`` deg; each skiff takes its own target and a flank waypoint.
Guarding the approach: ``--steam`` steam battleships (蒸汽战列舰, 12)
in a wide picket line and ``--motherships`` smuggling motherships (each
launches its 10 skiffs once it detects us, as in fleet50). The fleet starts
on the west side, all scripted (naval.scripted.raid_fleet_env): warships
advance on the lair in formation, the carrier follows and runs the air
wing, the submarine hunts ahead, supply ships heal.

Win: the lair destroyed (``--win-steam``: and all steam BBs sunk) -> fleet;
fleet wiped out or the clock (``--timeout``, 1500 s) -> pirates.

    python scripts/lair_raid.py --matches 1 --seed-base 85300 [--no-carrier]
        [--record --replays-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naval.config import MatchConfig  # noqa: E402
from naval.env import NavalParallelEnv  # noqa: E402
from naval.scripted import raid_fleet_env, scripted_env  # noqa: E402

FLEET = ["battleship", "cruiser", "cruiser", "destroyer", "destroyer", "submarine",
         "supply", "supply", "carrier"]
NAMES = {"battleship": "狗子号", "cruiser": "小狗子号", "destroyer": "柯基号",
         "submarine": "猫猫号", "supply": "狗粮袋子号", "carrier": "鹈鹕号"}


def build(args, fleet):
    agents = ([f"f{i}" for i in range(len(fleet))] + ["lair"]
              + [f"b{i}" for i in range(args.steam)]
              + [f"s{i}" for i in range(args.motherships)]
              + [f"k{i}" for i in range(args.skiffs)])
    cfg = MatchConfig(shaping=False, action_repeat=5, timeout_s=args.timeout,
                      friendly_fire=True, map_size=args.map_size)
    return NavalParallelEnv(cfg, record_replays=args.record, replays_dir=args.replays_dir,
                            agents=agents)


def options(env, fleet, seed, args):
    m = args.map_size
    cy = m / 2.0
    rng = np.random.default_rng(seed + 991)
    classes, teams, spawns, names = {}, {}, {}, {}
    # the fleet: west side, in its raid formation around 狗子号 (facing east)
    bx = 520.0
    slots = {"battleship": [(0, 0)], "cruiser": [(180, -260), (180, 260)],
             "destroyer": [(380, -480), (380, 480)], "submarine": [(600, 0)],
             "supply": [(-150, -110), (-150, 110)], "carrier": [(-270, 0)]}
    seen = Counter()
    for i, c in enumerate(fleet):
        a = f"f{i}"
        al, ac = slots[c][seen[c] % len(slots[c])]
        seen[c] += 1
        classes[a], teams[a] = c, 0
        spawns[a] = ((bx + al, cy + ac), 0.0)
        names[a] = NAMES.get(c, c)
    lair_x = m - 300.0
    classes["lair"], teams["lair"] = "lair", 1
    spawns["lair"] = ((lair_x, cy), math.pi)
    names["lair"] = "海盗老窝"
    # steam battleships: a picket line 700 px in front of the lair, spread
    # over most of the map's height (two staggered rows)
    ns = args.steam
    gap = min(300.0, (m - 500.0) / max(1, ns - 1))
    for j in range(ns):
        a = f"b{j}"
        classes[a], teams[a] = "steam", 1
        spawns[a] = ((lair_x - 700.0 - 120.0 * (j % 2), cy + (j - (ns - 1) / 2) * gap),
                     math.pi)
        names[a] = f"蒸汽{j + 1}"
    # motherships: scattered over the approach, 500..1500 px west of the lair
    for j in range(args.motherships):
        a = f"s{j}"
        classes[a], teams[a] = "smuggler", 1
        x = lair_x - rng.uniform(500.0, 1500.0)
        y = rng.uniform(0.2, 0.8) * m
        spawns[a] = ((float(x), float(y)), math.pi)
        names[a] = f"走私{j + 1}"
    skiffs = [a for a in env.possible_agents if a.startswith("k")]
    for j, a in enumerate(skiffs):
        classes[a], teams[a] = "skiff", 1
        spawns[a] = ((m - 20.0, 20.0 + j), math.pi)     # parked off-play (dead)
    return {"classes": classes, "teams": teams, "spawns": spawns, "names": names,
            "smuggle": {"team": 1, "ships": {f"s{j}": 0.0 for j in range(args.motherships)},
                        "skiffs": skiffs, "zone": (lair_x, cy, 0.0), "max_leaks": 999,
                        "launch_every": 15.0, "launch_n": 5, "launch_cap": 10,
                        "launch_first": 5, "launch_on_detect": True, "priority": True,
                        "raid": {"lair": "lair", "steam": [f"b{j}" for j in range(args.steam)],
                                 "exits": args.exits, "arc_deg": args.arc,
                                 "launch_every": args.lair_every, "launch_n": args.lair_n,
                                 "total": args.lair_total, "win_steam": args.win_steam}}}


def kind(w, a, cls_of):
    if a in cls_of:
        return cls_of[a]
    return w.ships[a].ship_class if a in w.ships else str(a)


def run(args):
    fleet = [c for c in FLEET if not (args.no_carrier and c == "carrier")]
    env = build(args, fleet)
    cls_of = {f"f{i}": c for i, c in enumerate(fleet)}
    rows = []
    for k in range(args.matches):
        seed = args.seed_base + k
        np.random.seed(seed)
        env.reset(seed=seed, options=options(env, fleet, seed, args))
        wall0 = time.time()
        memo = defaultdict(dict)
        peak_alive = 0
        while env.agents:
            w = env._world
            acts = {}
            alive_sk = 0
            for a in env.possible_agents:
                s = w.ships[a]
                if s.dead:
                    continue
                if a in cls_of:
                    acts[a] = raid_fleet_env(env, a, memo[a])
                else:
                    alive_sk += a.startswith("k")
                    acts[a] = scripted_env(env, a, memo[a])
            peak_alive = max(peak_alive, alive_sk)
            env.step(acts)
        w = env._world
        res = env._result
        mt = res.get("metrics") or {}
        sm = mt.get("smuggle") or {}
        rd = sm.get("raid") or {}
        steam = {f"b{j}" for j in range(args.steam)}
        moth = {f"s{j}" for j in range(args.motherships)}
        skiffs = set(env._smuggle["skiffs"])
        cv = {a for a, c in cls_of.items() if c == "carrier"}
        kills = {"skiff": Counter(), "smuggler": Counter(), "steam": Counter(), "lair": Counter()}
        death_by, ff, steam_dmg, lair_dmg = {}, Counter(), Counter(), Counter()
        dmg_by_pirates = Counter()
        air = {"launched": Counter(), "lost_by": Counter(), "lost_other": Counter()}
        for e in w.event_log:
            t_ = e["type"]
            wk = e.get("weapon") or e.get("battery") or e.get("cause") or "main"
            if t_ == "sink":
                ag, by = e["agent"], e.get("by")
                key = f"{kind(w, by, cls_of)}:{wk}"
                if ag in cls_of:
                    death_by[f"{ag}:{cls_of[ag]}"] = key
                elif ag in skiffs:
                    kills["skiff"][key] += 1
                elif ag in moth:
                    kills["smuggler"][key] += 1
                elif ag in steam:
                    kills["steam"][key] += 1
                elif ag == "lair":
                    kills["lair"][key] += 1
            elif t_ == "hit":
                by, on, dmg = e.get("by"), e.get("on"), float(e.get("damage", 0.0))
                if by in cls_of and on in cls_of and by != on:
                    ff[f"{cls_of[by]}>{cls_of[on]}:{wk}"] += dmg
                if by in steam and on in cls_of:
                    steam_dmg[f"{cls_of[on]}:{wk}"] += dmg
                if by in steam and on not in cls_of and on in w.ships:
                    steam_dmg[f"FF>{w.ships[on].ship_class}:{wk}"] += dmg
                if on == "lair" and by in cls_of:
                    lair_dmg[f"{cls_of[by]}:{wk}"] += dmg
                if on in cls_of and by in w.ships and by not in cls_of:
                    dmg_by_pirates[w.ships[by].ship_class] += dmg
            elif t_ == "plane_launch" and e.get("agent") in cv:
                air["launched"][e.get("loadout")] += len(e.get("planes") or ())
            elif t_ == "plane_down" and e.get("agent") in cv:
                air["lost_by"][f"{e.get('kind')}:{kind(w, e.get('by'), cls_of)}:{e.get('weapon')}"] += 1
            elif t_ == "plane_lost" and e.get("agent") in cv:
                air["lost_other"][e.get("reason")] += 1
        launched_by = Counter("lair" if e.get("by") == "lair" else "mothership"
                              for e in w.event_log if e["type"] == "skiff_launch")
        row = {"seed": seed, "win": res.get("winner") == "team_0", "reason": res.get("reason"),
               "time_s": mt.get("time_s"), "lair_dead_t": rd.get("lair_dead_t"),
               "lair_hp_end": rd.get("lair_hp"),
               "steam_sunk": rd.get("steam_sunk"), "motherships_sunk": sum(kills["smuggler"].values()),
               "skiffs_launched": sm.get("skiffs_launched"), "skiffs_launched_by": dict(launched_by),
               "skiffs_sunk": sm.get("skiffs_sunk"), "no_slot": sm.get("no_slot"),
               "peak_skiffs_afloat": peak_alive,
               "skiff_kills": dict(kills["skiff"]), "mothership_kills": dict(kills["smuggler"]),
               "steam_kills": dict(kills["steam"]), "lair_kill": dict(kills["lair"]),
               "lair_damage_by": {k_: round(v) for k_, v in lair_dmg.items()},
               "steam_damage_dealt": {k_: round(v) for k_, v in steam_dmg.items()},
               "damage_taken_by_pirate_class": {k_: round(v) for k_, v in dmg_by_pirates.items()},
               "fleet_lost": mt.get("fleet_lost"), "death_by": death_by,
               "friendly_fire": mt.get("friendly_fire"),
               "ff_by": {k_: round(v) for k_, v in ff.most_common(8)},
               "boardings": mt.get("boardings"),
               "hp_end": {f"{a}:{c}": round(max(0.0, w.ships[a].hp)) for a, c in cls_of.items()},
               "wall_s": round(time.time() - wall0, 1)}
        if cv:
            row["air"] = {k_: dict(v) for k_, v in air.items()}
            row["air"]["planes_lost"] = sum(w.ships[a].planes_lost for a in cv)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if args.record and env.last_replay_path:
            print("replay:", env.last_replay_path, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", type=int, default=1)
    ap.add_argument("--seed-base", type=int, default=85300)
    ap.add_argument("--map-size", type=float, default=4000.0)
    ap.add_argument("--motherships", type=int, default=20)
    ap.add_argument("--steam", type=int, default=12, help="steam battleships")
    ap.add_argument("--skiffs", type=int, default=300, help="skiff slots (max afloat)")
    ap.add_argument("--lair-every", type=float, default=8.0)
    ap.add_argument("--lair-n", type=int, default=30)
    ap.add_argument("--lair-total", type=int, default=1000)
    ap.add_argument("--exits", type=int, default=5, help="harbour exits")
    ap.add_argument("--arc", type=float, default=60.0, help="exits spread over +- deg")
    ap.add_argument("--win-steam", action="store_true",
                    help="the fleet must also sink every steam battleship")
    ap.add_argument("--no-carrier", action="store_true")
    ap.add_argument("--timeout", type=float, default=1500.0)
    ap.add_argument("--launch-s", type=float, default=None,
                    help="carrier catapult interval s (default cfg: 2)")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--replays-dir", default="replays/raid")
    args = ap.parse_args()
    if args.launch_s is not None:
        os.environ["NAVAL_PLANE_LAUNCH_S"] = str(args.launch_s)
    rows = run(args)
    print("SUMMARY", json.dumps({"matches": len(rows), "wins": sum(r["win"] for r in rows),
                                 "time_mean": round(float(np.mean([r["time_s"] for r in rows])), 1)}),
          flush=True)


if __name__ == "__main__":
    main()
