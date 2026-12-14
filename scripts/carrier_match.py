#!/usr/bin/env python
"""1v1 carrier duel: 鹈鹕号 (aircraft carrier) vs 狗子号 (battleship), or with
``--enemy-class submarine|carrier --bb scripted`` vs 猫猫号 / another 鹈鹕号.

    python scripts/carrier_match.py --carrier scripted --bb hunter \\
        --seeds 8 --seed-base 90000 --json out.json

Side SPECs (see scripts/duel_match.py): a duelist wrapper path, ``ckpt:PATH``,
or ``scripted``. Extra for the battleship: ``hunter`` = the opt-in hunting
captain (naval.scripted.bb_hunter); ``scripted`` = the registry's scripted
battleship, which holds course (automatic weapons only).

Defaults (carrier matches use a bigger sea): map 3000, gap 1800, 900 s,
refit on, decisions every 5 ticks. ship_0 = carrier, ship_1 = battleship;
each seed is played normal + swapped (result "BB" = the enemy, whatever
its class). A sink wins, both sunk = draw,
timeout -> higher hull-HP fraction wins (|diff| < 0.01 = draw).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

os.environ.setdefault("DUEL_MAP", "3000")
os.environ.setdefault("DUEL_GAP", "1800")
os.environ.setdefault("DUEL_TIMEOUT", "900")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import duel_match as dm  # noqa: E402
from naval.env import ACTION_SHAPE  # noqa: E402

CLS = {"ship_0": "carrier", "ship_1": "battleship"}


def play(job):
    c_spec, bb_spec, seed, swap, record, rdir, names = job[:7]
    if len(job) > 7:
        CLS["ship_1"] = job[7]
    torch.set_num_threads(1)
    torch.manual_seed(seed * 2 + int(swap))
    env = dm.make_env(record, rdir or "replays/carrier")
    rng = {a: np.random.default_rng(seed * 10 + i) for i, a in enumerate(CLS)}
    sides = {"ship_0": dm.load_side(c_spec, "carrier", rng["ship_0"]),
             "ship_1": ("hunter" if bb_spec == "hunter"
                        else dm.load_side(bb_spec, CLS["ship_1"], rng["ship_1"]))}
    opts = {"classes": dict(CLS), "swap_sides": swap, "gap": dm.GAP}
    if names:
        opts["names"] = {"ship_0": names[0], "ship_1": names[1]}
    obs, _ = env.reset(seed=seed, options=opts)
    dmg = {a: defaultdict(float) for a in CLS}
    cnt = {a: defaultdict(int) for a in CLS}
    aa = defaultdict(int)             # planes shot down by weapon
    orig = env._record_tick

    def tap(events, _orig=orig):
        for ev in events:
            t = ev.get("type")
            if t == "hit" and ev.get("by") in dmg:
                w = ev.get("weapon") or ev.get("battery") or "main_guns"
                dmg[ev["by"]][w] += float(ev["damage"])
            elif t == "plane_down":
                aa[f"{ev.get('agent')}:{ev.get('kind')}:{ev.get('weapon')}"] += 1
            elif t == "plane_lost":
                aa[f"{ev.get('agent')}:{ev.get('kind')}:{ev.get('reason')}"] += 1
            if t == "sam_launch" and ev.get("agent") in cnt and ev.get("weapon"):
                cnt[ev["agent"]]["sam_" + ev["weapon"]] += 1
            if t in ("plane_launch", "missile_launch", "plane_land", "aew_launch", "torpedo_launch",
                     "sam_launch", "smoke", "decoy", "air_dc", "asw_contact", "nuke_launch",
                     "emp_launch") and ev.get("agent") in cnt:
                k = t
                if t == "missile_launch" and "plane" in ev:
                    k = "air_missile_launch"
                if t == "plane_launch":
                    k = "launch_" + ev.get("loadout", "antiship")
                cnt[ev["agent"]][k] += len(ev["planes"]) if t == "plane_launch" else 1
        return _orig(events)
    env._record_tick = tap
    memos = {a: {} for a in CLS}
    acts = {}
    k = 0
    min_d = float("inf")
    errors = {a: 0 for a in CLS}
    from naval.scripted import bb_hunter_env, scripted_env
    while env.agents:
        if k % dm.ACTION_REPEAT == 0:
            for a in CLS:
                s = sides[a]
                try:
                    if s == "scripted":
                        acts[a] = np.asarray(scripted_env(env, a, memos[a]), dtype=np.int64)
                    elif s == "hunter":
                        acts[a] = np.asarray(bb_hunter_env(env, a, memos[a]), dtype=np.int64)
                    else:
                        acts[a] = np.asarray(s.act(np.asarray(obs[a], dtype=np.float32)),
                                             dtype=np.int64).reshape(len(ACTION_SHAPE))
                except Exception:
                    errors[a] += 1
                    acts[a] = np.array([1, 1, 1] + [0] * (len(ACTION_SHAPE) - 3), dtype=np.int64)
        obs, _, _, _, info = env.step({a: acts[a] for a in env.agents})
        k += 1
        s0, s1 = env._world.ships["ship_0"], env._world.ships["ship_1"]
        min_d = min(min_d, ((s0.x - s1.x) ** 2 + (s0.y - s1.y) ** 2) ** 0.5)
    w = env._world
    hp = {a: (0.0 if w.ships[a].dead else max(0.0, w.ships[a].hp) / w.ships[a].max_hp)
          for a in CLS}
    dead = {a: bool(w.ships[a].dead) for a in CLS}
    if all(dead.values()):
        res, how = "D", "mutual_kill"
    elif dead["ship_1"]:
        res, how = "CV", "sink"
    elif dead["ship_0"]:
        res, how = "BB", "sink"
    elif abs(hp["ship_0"] - hp["ship_1"]) < dm.DRAW_EPS:
        res, how = "D", "timeout_close"
    else:
        res, how = ("CV" if hp["ship_0"] > hp["ship_1"] else "BB"), "timeout_hp"
    cv = w.ships["ship_0"]
    sink = next((ev for ev in w.event_log if ev["type"] == "sink"), None)
    return {"seed": seed, "swap": swap, "result": res, "how": how, "t": round(w.t, 1),
            "hp_cv": round(hp["ship_0"], 3), "hp_bb": round(hp["ship_1"], 3),
            "sink_by": (sink or {}).get("weapon") or (sink or {}).get("cause"),
            "planes_lost": cv.planes_lost, "aew_up_end": bool(cv.aew_up),
            "enemy_planes_lost": w.ships["ship_1"].planes_lost,
            "aa": dict(aa),
            "dmg_cv": {k: round(v) for k, v in dmg["ship_0"].items()},
            "dmg_bb": {k: round(v) for k, v in dmg["ship_1"].items()},
            "cnt_cv": dict(cnt["ship_0"]), "cnt_bb": dict(cnt["ship_1"]),
            "min_dist": round(min_d), "errors": errors}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--carrier", default="scripted")
    ap.add_argument("--bb", default="hunter")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=90000)
    ap.add_argument("--no-swap", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--json", default=None)
    ap.add_argument("--record", default=None, metavar="DIR")
    ap.add_argument("--names", default=None, metavar="CV,BB")
    ap.add_argument("--enemy-class", default="battleship",
                    help="ship_1's class (battleship; submarine / carrier with --bb scripted)")
    ap.add_argument("--prerefit2", action="store_true",
                    help="classes before modernization round 2 (no SAMs / helo / torpedo "
                         "bombers / attack planes)")
    ap.add_argument("--launch-s", type=float, default=None,
                    help="carrier catapult launch interval in s (default cfg: 2; old: 8)")
    args = ap.parse_args()
    if args.launch_s is not None:
        os.environ["NAVAL_PLANE_LAUNCH_S"] = str(args.launch_s)
    if args.prerefit2:
        os.environ["DUEL_PREREFIT2"] = "1"
    swaps = (False,) if args.no_swap else (False, True)
    names = tuple(args.names.split(",")) if args.names else None
    jobs = [(args.carrier, args.bb, args.seed_base + k, s, bool(args.record), args.record, names,
             args.enemy_class) for k in range(args.seeds) for s in swaps]
    t0 = time.time()
    if args.jobs > 1:
        with Pool(args.jobs) as pool:
            rows = pool.map(play, jobs)
    else:
        rows = [play(j) for j in jobs]
    tally = defaultdict(int)
    for r in rows:
        tally[r["result"]] += 1
        print(f"seed {r['seed']} swap {int(r['swap'])}: {r['result']:<2} {r['how']:<13} "
              f"t={r['t']:6.1f} hp cv {r['hp_cv']:.2f} bb {r['hp_bb']:.2f} "
              f"dmin {r['min_dist']} lost {r['planes_lost']} aa {r['aa']} cv dmg {r['dmg_cv']} bb dmg {r['dmg_bb']}",
              flush=True)
    print(f"CV {tally['CV']} - BB {tally['BB']} - D {tally['D']}   "
          f"({len(rows)} matches, {time.time() - t0:.0f}s)")
    if args.json:
        Path(args.json).write_text(json.dumps({"carrier": args.carrier, "bb": args.bb,
                                               "map": dm.MAP_SIZE, "gap": dm.GAP,
                                               "timeout_s": dm.TIMEOUT_S, "rows": rows,
                                               "tally": dict(tally)}, indent=1))


if __name__ == "__main__":
    main()
