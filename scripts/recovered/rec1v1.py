"""Record 1v1 replays for class-matrix captains, keep the ones matching a filter.
usage: rec1v1.py OUTDIR GAP N_SEEDS SEED0 row=SPEC col=SPEC [--want W|L|any] [--need-surface]
SPEC = class=ckpt|scripted[@loadout]
"""
import sys, json, dataclasses
sys.path.insert(0, "naval_close")
sys.path.insert(0, "naval_close/scripts")
import numpy as np, torch
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
from naval.loadout import parse_loadout
import class_matrix as cm

out, gap, n, s0 = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rspec, cspec = sys.argv[5], sys.argv[6]
want = "W"; need_surface = False
for a in sys.argv[7:]:
    if a.startswith("--want="): want = a.split("=")[1]
    if a == "--need-surface": need_surface = True
specs = cm.parse_captains([rspec, cspec])
names = list(specs)
row, col = names[0], names[-1]
if row == col:
    specs = {"r": dict(specs[row]), "c": dict(cm.parse_captains([cspec])[col])}
    row, col = "r", "c"
kept = []
for k in range(n):
    for swap in (False, True):
        cfg = dataclasses.replace(MatchConfig(), timeout_s=120.0)
        env = NavalParallelEnv(cfg, record_replays=True, replays_dir=out)
        sp = {"ship_0": specs[row], "ship_1": specs[col]}
        opts = {"classes": {a: sp[a]["cls"] for a in sp}, "swap_sides": swap, "gap": gap}
        lo = {a: parse_loadout(sp[a]["lo"])[1] for a in sp if sp[a]["lo"]}
        if lo: opts["loadouts"] = lo
        seed = s0 + k
        torch.manual_seed(seed * 2 + int(swap)); rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed, options=opts)
        memos = {"ship_0": {}, "ship_1": {}}
        while env.agents:
            acts = {a: cm._act(env, a, sp[a], obs, memos[a], rng) for a in sp}
            obs, _, _, _, info = env.step(acts)
        w = info["ship_0"].get("winner")
        res = "W" if w == "ship_0" else "L" if w == "ship_1" else "D"
        surf = any(e["type"] == "surfaced" and e["agent"] == "ship_0" for e in env._world.event_log)
        msl = sum(e["type"] == "missile_launch" and e["agent"] == "ship_0" for e in env._world.event_log)
        ok = (want == "any" or res == want) and (surf or not need_surface)
        print(seed, swap, res, "surfaced" if surf else "", "missiles", msl, env.last_replay_path, "KEEP" if ok else "")
