#!/usr/bin/env python
"""1v1 trained-model duel: 猫猫号 (submarine) vs 狗子号 (battleship). See DUEL_SPEC.md.

    python scripts/duel_match.py --sub duelists/claude_sub.py --bb duelists/astra_bb.py \\
        --seeds 8 --seed-base 80000 --json out.json

Each side SPEC is one of:
  path/to/wrapper.py      a duelist wrapper (module with ``class Duelist``)
  ckpt:path/to/ckpt.pt    a train_ppo-style checkpoint played by sampling
  scripted                the class's scripted captain (submarine only; a
                          battleship has none and just holds course)

Fixed rules: refit on, gap 600 px, 300 s sim, one decision = 5 ticks = 0.5 s.
ship_0 = submarine, ship_1 = battleship; every seed is played twice
(normal + swapped spawn sides). Result: a sink wins; both sunk = draw
(mutual kill); timeout -> higher hull-HP fraction wins, |diff| < 0.01 = draw.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from naval import ships as ships_mod  # noqa: E402
from naval.config import MatchConfig  # noqa: E402
from naval.env import ACTION_SHAPE, NavalParallelEnv  # noqa: E402

GAP = float(os.environ.get("DUEL_GAP", 600.0))
TIMEOUT_S = float(os.environ.get("DUEL_TIMEOUT", 300.0))
MAP_SIZE = float(os.environ.get("DUEL_MAP", 0.0))   # 0 = MatchConfig default
ACTION_REPEAT = 5
DRAW_EPS = 0.01
CLS = {"ship_0": "submarine", "ship_1": "battleship"}


class _Ckpt:
    def __init__(self, path, rng):
        from train.train_ppo import ActorCritic, load_compatible
        self.net = ActorCritic()
        load_compatible(self.net, torch.load(path, map_location="cpu", weights_only=True)["policy"],
                        verbose=False)
        self.net.eval()

    def act(self, obs):
        with torch.no_grad():
            a, _ = self.net.sample(torch.as_tensor(obs[None], dtype=torch.float32))
        return a.numpy()[0]


def load_side(spec, ship_class, rng):
    if spec == "scripted":
        return "scripted"
    if spec.startswith("ckpt:"):
        return _Ckpt(spec[5:], rng)
    p = Path(spec).resolve()
    name = f"duelist_{p.stem}_{abs(hash(str(p))) % 10**8}"
    mspec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(mspec)
    mspec.loader.exec_module(mod)
    return mod.Duelist(ship_class, rng)


def make_env(record=False, replays_dir="replays/duel"):
    ships_mod.set_refit(True)
    ships_mod.set_refit2(os.environ.get("DUEL_PREREFIT2") != "1")   # modernization round 2
    if os.environ.get("DUEL_SUB_PREREFIT") == "1":   # --sub-prerefit: the old 猫猫号 rules
        ships_mod.SHIP_CLASSES["submarine"] = ships_mod.PRE_REFIT["submarine"]
    cfg = dataclasses.replace(MatchConfig(), shaping=False, action_repeat=1,
                              timeout_s=TIMEOUT_S, timeout_hp_win=False)
    if MAP_SIZE > 0:
        cfg = dataclasses.replace(cfg, map_size=MAP_SIZE)
    return NavalParallelEnv(cfg, record_replays=record, replays_dir=replays_dir)


def play(job):
    sub_spec, bb_spec, seed, swap, record, rdir = job[:6]
    names = job[6] if len(job) > 6 else None
    rdir = rdir or "replays/duel"
    torch.set_num_threads(1)
    torch.manual_seed(seed * 2 + int(swap))
    env = make_env(record, rdir)
    rng = {a: np.random.default_rng(seed * 10 + i) for i, a in enumerate(CLS)}
    sides = {"ship_0": load_side(sub_spec, "submarine", rng["ship_0"]),
             "ship_1": load_side(bb_spec, "battleship", rng["ship_1"])}
    opts = {"classes": dict(CLS), "swap_sides": swap, "gap": GAP}
    if names:
        opts["names"] = {"ship_0": names[0], "ship_1": names[1]}
    obs, _ = env.reset(seed=seed, options=opts)
    dmg = {a: defaultdict(float) for a in CLS}       # damage dealt by weapon
    cnt = {a: defaultdict(int) for a in CLS}          # launches etc.
    orig = env._record_tick

    def tap(events, _orig=orig):
        for ev in events:
            t = ev.get("type")
            if t == "hit" and ev.get("by") in dmg:
                w = ev.get("weapon") or ev.get("battery") or "main_guns"
                dmg[ev["by"]][w] += float(ev["damage"])
            elif t in ("torpedo_launch", "missile_launch", "nuke_launch", "nuke_detonation",
                       "nuke_abort", "emp_launch", "emp_detonation", "torpedo_hit", "dive", "surface", "smoke", "decoy", "asw_rocket",
                       "depth_charge") and ev.get("agent") in cnt:
                cnt[ev["agent"]][t] += 1
        return _orig(events)
    env._record_tick = tap
    memos = {a: {} for a in CLS}
    acts = {}
    k = 0
    errors = {a: 0 for a in CLS}
    while env.agents:
        if k % ACTION_REPEAT == 0:
            for a in CLS:
                if a not in env.agents:
                    continue
                s = sides[a]
                try:
                    if s == "scripted":
                        from naval.scripted import scripted_env
                        acts[a] = np.asarray(scripted_env(env, a, memos[a]), dtype=np.int64)
                    else:
                        acts[a] = np.asarray(s.act(np.asarray(obs[a], dtype=np.float32)),
                                             dtype=np.int64).reshape(len(ACTION_SHAPE))
                except Exception:
                    errors[a] += 1
                    acts[a] = np.array([1, 1, 1] + [0] * (len(ACTION_SHAPE) - 3), dtype=np.int64)
        obs, _, _, _, info = env.step({a: acts[a] for a in env.agents})
        k += 1
    w = env._world
    hp = {a: (0.0 if w.ships[a].dead else max(0.0, w.ships[a].hp) / w.ships[a].max_hp) for a in CLS}
    dead = {a: bool(w.ships[a].dead) for a in CLS}
    if all(dead.values()):
        res, how = "D", "mutual_kill"
    elif dead["ship_1"]:
        res, how = "SUB", "sink"
    elif dead["ship_0"]:
        res, how = "BB", "sink"
    elif abs(hp["ship_0"] - hp["ship_1"]) < DRAW_EPS:
        res, how = "D", "timeout_close"
    else:
        res, how = ("SUB" if hp["ship_0"] > hp["ship_1"] else "BB"), "timeout_hp"
    return {"seed": seed, "swap": swap, "result": res, "how": how, "t": round(w.t, 1),
            "hp_sub": round(hp["ship_0"], 3), "hp_bb": round(hp["ship_1"], 3),
            "dmg_sub": {k: round(v) for k, v in dmg["ship_0"].items()},
            "dmg_bb": {k: round(v) for k, v in dmg["ship_1"].items()},
            "cnt_sub": dict(cnt["ship_0"]), "cnt_bb": dict(cnt["ship_1"]),
            "errors": errors}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--bb", required=True)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=80000)
    ap.add_argument("--no-swap", action="store_true", help="only the normal spawn sides")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--json", default=None)
    ap.add_argument("--record", default=None, metavar="DIR", help="write replays here")
    ap.add_argument("--names", default=None, metavar="SUB,BB", help="ship names in replays")
    ap.add_argument("--sub-prerefit", action="store_true",
                    help="猫猫号 without its 2026-12-13 refit (8 kn submerged, no quiet "
                         "running / EMP, 15 s nuke, straight torpedoes); 狗子号 stays refit")
    ap.add_argument("--map-size", type=float, default=None, help="sea size (default 1000)")
    ap.add_argument("--gap", type=float, default=None, help="spawn gap (default 600)")
    ap.add_argument("--timeout", type=float, default=None, help="sim seconds (default 300)")
    args = ap.parse_args()
    for k, v in (("DUEL_MAP", args.map_size), ("DUEL_GAP", args.gap), ("DUEL_TIMEOUT", args.timeout)):
        if v is not None:
            os.environ[k] = str(v)
    if args.map_size or args.gap or args.timeout:       # this process too
        global GAP, TIMEOUT_S, MAP_SIZE
        GAP = float(os.environ.get("DUEL_GAP", GAP))
        TIMEOUT_S = float(os.environ.get("DUEL_TIMEOUT", TIMEOUT_S))
        MAP_SIZE = float(os.environ.get("DUEL_MAP", MAP_SIZE))
    if args.sub_prerefit:
        os.environ["DUEL_SUB_PREREFIT"] = "1"
    swaps = (False,) if args.no_swap else (False, True)
    names = tuple(args.names.split(",")) if args.names else None
    jobs = [(args.sub, args.bb, args.seed_base + k, s, bool(args.record), args.record, names)
            for k in range(args.seeds) for s in swaps]
    t0 = time.time()
    if args.jobs > 1:
        with Pool(args.jobs) as pool:
            rows = pool.map(play, jobs)
    else:
        rows = [play(j) for j in jobs]
    tally = defaultdict(int)
    for r in rows:
        tally[r["result"]] += 1
        print(f"seed {r['seed']} swap {int(r['swap'])}: {r['result']:<3} {r['how']:<13} "
              f"t={r['t']:6.1f}  hp sub {r['hp_sub']:.2f} bb {r['hp_bb']:.2f}  "
              f"sub dmg {r['dmg_sub']}  bb dmg {r['dmg_bb']}", flush=True)
    print(f"SUB {tally['SUB']} - BB {tally['BB']} - D {tally['D']}   "
          f"({len(rows)} matches, {time.time() - t0:.0f}s)")
    if args.json:
        Path(args.json).write_text(json.dumps({"sub": args.sub, "bb": args.bb, "gap": GAP,
                                               "timeout_s": TIMEOUT_S, "rows": rows,
                                               "tally": dict(tally)}, indent=1))


if __name__ == "__main__":
    main()
