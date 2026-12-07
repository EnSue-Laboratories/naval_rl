"""Cross-class win matrix (1v1, paired sides) for a set of per-class captains.

usage:
    python scripts/class_matrix.py --gap 400 --seeds 8 --json out.json \\
        --captain patrol=models/goz3.pt@goz supply=models/supply2.pt \\
                  cruiser=models/cruiser6.pt battleship=models/battleship4.pt \\
                  destroyer=scripted steam=scripted submarine=models/submarine3.pt

Each captain: ``class=CKPT|scripted|random[@loadout]``. Every ordered pair
(row = the policy, column = the opponent; mirror matches included) plays
``--seeds`` world seeds from both sides (2 x seeds matches). Cells report
row wins / losses / draws. Runs cells in parallel (``--jobs``).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from naval.config import MatchConfig  # noqa: E402
from naval.env import ACTION_SHAPE, NavalParallelEnv  # noqa: E402
from naval.loadout import parse_loadout  # noqa: E402

_NETS = {}


def _net(path):
    from train.train_ppo import ActorCritic, load_compatible
    if path not in _NETS:
        net = ActorCritic()
        load_compatible(net, torch.load(path, map_location="cpu", weights_only=True)["policy"],
                        verbose=False)
        net.eval()
        _NETS[path] = net
    return _NETS[path]


def _act(env, agent, spec, obs, memo, rng):
    from naval.scripted import scripted_env
    src = spec["src"]
    if src == "scripted":
        return scripted_env(env, agent, memo)
    if src == "random":
        return rng.integers(0, ACTION_SHAPE)
    with torch.no_grad():
        a, _ = _net(src).sample(torch.tensor(obs[agent][None], dtype=torch.float32))
    return a.cpu().numpy()[0]


def play(job):
    row, col, specs, gap, seed, swap, timeout = job
    torch.set_num_threads(1)
    cfg = dataclasses.replace(MatchConfig(), timeout_s=timeout)
    env = NavalParallelEnv(cfg, record_replays=False)
    sp = {"ship_0": specs[row], "ship_1": specs[col]}
    opts = {"classes": {a: sp[a]["cls"] for a in sp}, "swap_sides": swap, "gap": gap}
    lo = {a: parse_loadout(sp[a]["lo"])[1] for a in sp if sp[a]["lo"]}
    if lo:
        opts["loadouts"] = lo
    torch.manual_seed(seed * 2 + int(swap))
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed, options=opts)
    memos = {"ship_0": {}, "ship_1": {}}
    info = {}
    while env.agents:
        acts = {a: _act(env, a, sp[a], obs, memos[a], rng) for a in sp}
        obs, _, _, _, info = env.step(acts)
    w = info["ship_0"].get("winner")
    return row, col, ("W" if w == "ship_0" else "L" if w == "ship_1" else "D")


def parse_captains(items):
    specs = {}
    for it in items:
        cls, src = it.split("=", 1)
        src, _, lo = src.partition("@")
        specs[cls] = {"cls": cls, "src": src, "lo": lo or None}
    return specs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--captain", nargs="+", required=True)
    ap.add_argument("--gap", type=float, default=400.0)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=90000)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--json", default=None)
    ap.add_argument("--rows", default=None, help="only these row classes (comma list)")
    args = ap.parse_args()
    specs = parse_captains(args.captain)
    names = list(specs)
    rows = args.rows.split(",") if args.rows else names
    jobs = [(r, c, specs, args.gap, args.seed_base + k, swap, args.timeout)
            for r in rows for c in names for k in range(args.seeds) for swap in (False, True)]
    cells = {(r, c): {"W": 0, "L": 0, "D": 0} for r in rows for c in names}
    with Pool(args.jobs) as pool:
        for r, c, res in pool.imap_unordered(play, jobs, chunksize=4):
            cells[(r, c)][res] += 1
    w = max(len(n) for n in names)
    print(f"gap {args.gap:.0f}, {2 * args.seeds} matches per cell, row W-L-D vs column")
    print(" " * (w + 2) + "  ".join(f"{c[:9]:>9}" for c in names))
    for r in rows:
        row = "  ".join(f"{'%d-%d-%d' % (cells[(r, c)]['W'], cells[(r, c)]['L'], cells[(r, c)]['D']):>9}"
                        for c in names)
        print(f"{r:<{w}}  {row}")
    if args.json:
        Path(args.json).write_text(json.dumps({
            "gap": args.gap, "seeds": args.seeds, "captains": args.captain,
            "cells": {f"{r}|{c}": v for (r, c), v in cells.items()}}, indent=1))


if __name__ == "__main__":
    main()
