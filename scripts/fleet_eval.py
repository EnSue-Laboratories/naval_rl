#!/usr/bin/env python
"""Fleet wave-mode evaluation with extended metrics (per class, missiles,
gun discipline, supply), for comparing v1 (1v1 checkpoints) vs fleet-trained
policies.

    python scripts/fleet_eval.py --tag v1 --matches 16 \\
        --fleet battleship=models/battleship4.pt cruiser=models/cruiser6.pt \\
                destroyer=scripted supply=models/supply2.pt \\
        --opp models/goz3.pt [--enemy-subs 2 --steam 1] [--no-retarget] [--record]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naval.scripted import scripted_env
from train.train_fleet import load_net, make_env, reset_opts


def run(args):
    specs = [s.split("=", 1) for s in args.fleet]
    fleet = [c for c, _ in specs]
    pol = {}
    nets = {}
    for i, (c, p) in enumerate(specs):
        pol[f"f{i}"] = p
        if p != "scripted" and p not in nets:
            nets[p] = load_net(p).eval()
    opp = load_net(args.opp).eval() if args.opp else None
    env = make_env(fleet, args.wave_size, record=args.record, replays_dir=args.replays_dir)
    if args.timeout:
        env.cfg = dataclasses.replace(env.cfg, timeout_s=float(args.timeout))
    if args.no_retarget:
        env.cfg = dataclasses.replace(env.cfg, salvo_retarget=False)
    cls_of = {f"f{i}": c for i, c in enumerate(fleet)}
    rows = []
    for k in range(args.matches):
        seed = args.seed_base + k
        torch.manual_seed(seed)
        opts = reset_opts(fleet, args.wave_size, args.waves, enemy_subs=args.enemy_subs,
                          steam=args.steam, pirates=args.pirates, escort=args.escort,
                          skiffs=args.skiffs)
        obs, _ = env.reset(seed=seed, options=opts)
        memo = defaultdict(dict)
        while env.agents:
            w = env._world
            acts, groups = {}, defaultdict(list)
            for a in env.possible_agents:
                if w.ships[a].dead:
                    continue
                if a in pol:
                    if pol[a] == "scripted":
                        acts[a] = scripted_env(env, a, memo[a])
                    else:
                        groups[pol[a]].append(a)
                elif w.ships[a].ship_class == "patrol" and opp is not None:
                    groups["__opp"].append(a)
                else:
                    acts[a] = scripted_env(env, a, memo[a])
            for p, ags in groups.items():
                x = torch.as_tensor(np.stack([obs[a] for a in ags]), dtype=torch.float32)
                with torch.no_grad():
                    at, _ = (opp if p == "__opp" else nets[p]).sample(x)
                for a, row in zip(ags, at.numpy()):
                    acts[a] = row
            obs, _, _, _, _ = env.step(acts)
        w = env._world
        res = env._result
        m = res.get("metrics") or {}
        ev = w.event_log
        fleet_ag = set(cls_of)
        kbc, ff_by, shells, bad = defaultdict(int), defaultdict(float), defaultdict(int), \
            defaultdict(int)
        ff_on = defaultdict(float)
        sunk_by_ff = defaultdict(int)
        msl_launch = sum(e["type"] == "missile_launch" and e["agent"] in fleet_ag for e in ev)
        msl_kills = sum(e["type"] == "sink" and e.get("by") in fleet_ag
                        and e.get("weapon") == "missile" for e in ev)
        msl_lost = sum(e["type"] == "missile_end" and e.get("agent") in fleet_ag
                       and e.get("reason") == "target_lost" for e in ev)
        # enemy positions per tick are not kept: gun discipline from the
        # replay-free event stream uses the nearest enemy at the end of the
        # tick the shell was fired (good enough for an aggregate)
        for e in ev:
            t = e["type"]
            if t == "sink" and e.get("by") in fleet_ag and w.ships[e["agent"]].team != 0:
                kbc[cls_of[e["by"]]] += 1
            elif t == "hit" and e.get("by") in fleet_ag and e.get("on") in fleet_ag \
                    and e["by"] != e["on"]:
                ff_by[cls_of[e["by"]]] += e.get("damage", 0.0)
                ff_on[cls_of[e["on"]]] += e.get("damage", 0.0)
            elif t == "sink" and e.get("agent") in fleet_ag and e.get("by") in fleet_ag \
                    and e["by"] != e["agent"]:
                sunk_by_ff[cls_of[e["agent"]]] += 1
            elif t == "fire" and e.get("agent") in fleet_ag and "battery" not in e:
                shells[cls_of[e["agent"]]] += 1
        final = res.get("final_hp", {})
        row = {"seed": seed, "cleared": bool((m.get("waves") or {}).get("cleared")),
               "kills": m.get("kills", 0), "time_s": m.get("time_s"),
               "s_per_kill": m.get("s_per_kill"), "shots_per_kill": m.get("shots_per_kill"),
               "kills_by_weapon": m.get("kills_by_weapon", {}),
               "kills_by_class": dict(kbc), "fleet_hp_lost": m.get("fleet_hp_lost"),
               "friendly_fire": m.get("friendly_fire"), "ff_by_class": dict(ff_by), "ff_on_class": dict(ff_on),
               "sunk_by_ally": dict(sunk_by_ff),
               "healed": m.get("fleet_healed"), "fleet_lost": m.get("fleet_lost"),
               "survived": {cls_of[a]: bool(final.get(a, 0) > 0) for a in cls_of},
               "shells_by_class": dict(shells),
               "missiles": msl_launch, "missile_kills": msl_kills,
               "missiles_target_lost": msl_lost,
               "boardings": m.get("boardings", 0), "winner": res.get("winner"),
               # enemy kills per enemy class and the weapon that sank them
               "kills_on": _kills_on(w, fleet_ag),
               "reason": res.get("reason"), "escort": m.get("escort"),
               # what is left at the end: HP per fleet ship, supply cargo
               "hp_end": {a: round(max(0.0, w.ships[a].hp), 1) for a in cls_of},
               "cargo_left": {a: round(w.ships[a].cargo, 1) for a in cls_of
                              if w.ships[a].cargo_max > 0.0}}
        rows.append(row)
        print(json.dumps({k_: v for k_, v in row.items()}, ensure_ascii=False), flush=True)
        if args.record and env.last_replay_path:
            print("replay:", env.last_replay_path, flush=True)
    return rows


def _kills_on(w, fleet_ag):
    out = defaultdict(lambda: defaultdict(int))
    for e in w.event_log:
        if e["type"] == "sink" and e.get("by") in fleet_ag:
            c = e.get("cls") or w.ships[e["agent"]].ship_class
            k = e.get("weapon") or e.get("battery") or e.get("cause") or "main"
            out[c][k] += 1
    return {c: dict(v) for c, v in out.items()}


def _sum_nested(ds, n):
    acc = defaultdict(lambda: defaultdict(int))
    for d in ds:
        for c, v in d.items():
            for k, x in v.items():
                acc[c][k] += x
    return {c: {k: round(x / n, 2) for k, x in v.items()} for c, v in acc.items()}


def summary(rows):
    n = len(rows)

    def mean(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return round(float(np.mean(v)), 2) if v else None

    kbw, kbc, ffc, sh = defaultdict(int), defaultdict(int), defaultdict(float), defaultdict(int)
    ffo, sba = defaultdict(float), defaultdict(int)
    surv = defaultdict(int)
    for r in rows:
        for d, acc in ((r["kills_by_weapon"], kbw), (r["kills_by_class"], kbc),
                       (r["ff_by_class"], ffc), (r["shells_by_class"], sh),
                       (r.get("ff_on_class", {}), ffo), (r.get("sunk_by_ally", {}), sba)):
            for k, v in d.items():
                acc[k] += v
        for c, ok in r["survived"].items():
            surv[c] += int(ok)
    tk = sum(r["kills"] for r in rows) or 1
    ml = sum(r["missiles"] for r in rows)
    mk = sum(r["missile_kills"] for r in rows)
    return {"matches": n, "clear_rate": round(sum(r["cleared"] for r in rows) / n, 3),
            "kills": mean("kills"), "s_per_kill": mean("s_per_kill"),
            "shots_per_kill": mean("shots_per_kill"),
            "kills_by_weapon": {k: round(v / tk, 3) for k, v in kbw.items()},
            "kills_by_class": {k: round(v / n, 2) for k, v in kbc.items()},
            "fleet_hp_lost": mean("fleet_hp_lost"), "friendly_fire": mean("friendly_fire"),
            "ff_by_class": {k: round(v / n, 1) for k, v in ffc.items()},
            "ff_on_class": {k: round(v / n, 1) for k, v in ffo.items()},
            "sunk_by_ally_per_match": {k: round(v / n, 2) for k, v in sba.items()},
            "healed": mean("healed"), "fleet_lost": mean("fleet_lost"),
            "survival": {k: round(v / n, 2) for k, v in surv.items()},
            "cruiser_shells_per_cruiser_kill": round(sh.get("cruiser", 0)
                                                     / max(1, kbc.get("cruiser", 0)), 1),
            "missiles_per_match": round(ml / n, 1),
            "missiles_per_missile_kill": round(ml / max(1, mk), 2),
            "missiles_target_lost_share": round(sum(r["missiles_target_lost"] for r in rows)
                                                / max(1, ml), 3),
            "boardings": mean("boardings"),
            "kills_on": _sum_nested([r.get("kills_on") or {} for r in rows], n),
            "outcomes": {k: sum(r.get("reason") == k for r in rows)
                         for k in sorted({r.get("reason") for r in rows if r.get("reason")})},
            "escort": (None if not any(r.get("escort") for r in rows) else {
                "arrived": sum(bool((r.get("escort") or {}).get("arrived")) for r in rows),
                "freighter_hp_at_arrival": (round(float(np.mean(
                    [r["escort"]["freighter_hp"] for r in rows
                     if (r.get("escort") or {}).get("arrived")])), 1)
                    if any((r.get("escort") or {}).get("arrived") for r in rows) else None),
                "escort_time": (round(float(np.mean(
                    [r["escort"]["escort_time"] for r in rows
                     if (r.get("escort") or {}).get("arrived")])), 1)
                    if any((r.get("escort") or {}).get("arrived") for r in rows) else None)})}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fleet", nargs="+", required=True, help="class=ckpt|scripted")
    ap.add_argument("--opp", default=None, help="patrol-boat checkpoint (wave opponents)")
    ap.add_argument("--pirates", action="store_true", help="pirate waves (scripted)")
    ap.add_argument("--skiffs", type=int, default=0,
                    help="pirate skiffs per wave (the last slots; wpd's mix: "
                         "--wave-size 16 --skiffs 12 = 4 galleons + 12 skiffs)")
    ap.add_argument("--escort", action="store_true",
                    help="escort mode: the fleet list has a freighter=scripted")
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--matches", type=int, default=16)
    ap.add_argument("--seed-base", type=int, default=70000)
    ap.add_argument("--wave-size", type=int, default=10)
    ap.add_argument("--waves", type=int, default=4)
    ap.add_argument("--enemy-subs", type=int, default=0)
    ap.add_argument("--steam", type=int, default=0)
    ap.add_argument("--no-retarget", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--replays-dir", default="replays/fleet_eval")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(2)
    rows = run(args)
    s = summary(rows)
    s["tag"] = args.tag
    print("SUMMARY", json.dumps(s, ensure_ascii=False), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": s, "rows": rows},
                                             ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
