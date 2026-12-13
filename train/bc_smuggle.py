#!/usr/bin/env python
"""Behaviour-clone a scripted captain inside 缉私 (smuggle) matches: a warm
start for train_smuggle.py when no checkpoint of a class exists (wpd
2026-12-13: retrain 柯基号 under the refit rules; the x7 / fleet3 destroyer
checkpoints are gone).

The fleet plays as in scripts/smuggler_eval.py (BB / cruisers / sub from
--ckpt, the cloned class and supply scripted, with the --intel position
hint for the scripted ships); every decision of a --cls ship becomes an
(obs, action) pair, the policy is fitted to it (cross-entropy). --duel-share
of the episodes are 1v1 duels (--duel mode) of a lone --cls ship.

    python train/bc_smuggle.py --cls destroyer --episodes 16 --workers 8 \\
        --ckpt battleship=BB.pt cruiser=CR.pt submarine=SS.pt --out corgi_bc.pt
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

FLEET = ["battleship", "cruiser", "cruiser", "destroyer", "destroyer", "submarine",
         "supply", "supply"]


def episode(job):
    """One match; returns (obs, acts) of the cloned class's decisions."""
    import math
    from naval.scripted import scripted_env
    from smuggler_eval import build, options, schedule
    from train.train_fleet import load_net
    seed, duel, cls, ckpts, wave = job
    torch.set_num_threads(1)
    fleet = [cls] if duel else FLEET
    n_ships, n_skiffs = (1, 12) if duel else (wave["motherships"], wave["skiffs"])
    timeout = 600.0 if duel else max(600.0, wave["wave_every"]
                                     * len(schedule(n_ships, 0, wave["wave_every"])) + 400.0)
    env = build(fleet, 2000.0, n_skiffs, False, "replays/x", timeout, n_ships=n_ships)
    zone = (300.0, 1000.0, 170.0)
    a = argparse.Namespace(screen=250.0, no_priority=False, motherships=n_ships,
                           wave_every=wave["wave_every"], wave_min=3, wave_max=5,
                           max_leaks=0 if duel else max(1, round(3 * n_ships / 10)),
                           launch_every=15.0 if duel else 30.0, launch_n=1 if duel else 3,
                           launch_cap=12 if duel else 9, launch_on_detect=False, duel=duel)
    nets = {c: load_net(p).eval() for c, p in ckpts.items() if c in fleet and c != cls}
    cls_of = {f"f{i}": c for i, c in enumerate(fleet)}
    torch.manual_seed(seed)
    obs, _ = env.reset(seed=seed, options=options(env, fleet, seed, zone, a))
    memo = defaultdict(dict)
    O, A = [], []
    while env.agents:
        w = env._world
        sm = env._smuggle
        live = [w.ships[b] for b in sm["ships"] if b in sm["arrived"]
                and b not in sm["resolved"] and not w.ships[b].dead]
        acts, groups = {}, defaultdict(list)
        for ag in env.possible_agents:
            if w.ships[ag].dead:
                continue
            c = cls_of.get(ag)
            if c in nets:
                groups[c].append(ag)
                continue
            if c is not None and live:            # --intel for the scripted fleet ships
                o = min(live, key=lambda o: math.hypot(o.x - zone[0], o.y - zone[1]))
                memo[ag]["seen"] = (o.x, o.y)
            acts[ag] = scripted_env(env, ag, memo[ag])
            if c == cls:
                O.append(obs[ag])
                A.append(np.asarray(acts[ag], dtype=np.int64))
        for c, ags in groups.items():
            x = torch.as_tensor(np.stack([obs[g] for g in ags]), dtype=torch.float32)
            with torch.no_grad():
                at, _ = nets[c].sample(x)
            for g, row in zip(ags, at.numpy()):
                acts[g] = row
        obs, _, _, _, _ = env.step(acts)
    res = env._result or {}
    from naval.env import ACTION_SHAPE, OBS_DIM
    return (np.array(O, np.float32).reshape(-1, OBS_DIM),
            np.array(A, np.int64).reshape(-1, len(ACTION_SHAPE)),
            res.get("winner") == "team_0", duel)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cls", default="destroyer")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--duel-share", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ckpt", nargs="+", default=[], help="class=ckpt for the other classes")
    ap.add_argument("--motherships", type=int, default=50)
    ap.add_argument("--wave-every", type=float, default=40.0)
    ap.add_argument("--skiffs", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from train.train_ppo import ActorCritic
    torch.manual_seed(args.seed)
    ckpts = dict(s.split("=", 1) for s in args.ckpt)
    wave = {"motherships": args.motherships, "wave_every": args.wave_every,
            "skiffs": args.skiffs}
    n_duel = int(round(args.episodes * args.duel_share))
    jobs = [(700_000 + args.seed * 1000 + k, k < n_duel, args.cls, ckpts, wave)
            for k in range(args.episodes)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        out = pool.map(episode, jobs)
    O = np.concatenate([o for o, _, _, _ in out])
    A = np.concatenate([a for _, a, _, _ in out])
    wins = [(w, d) for _, _, w, d in out]
    print(f"{len(O)} samples from {len(out)} episodes; captain wins: fleet "
          f"{sum(w for w, d in wins if not d)}/{sum(not d for _, d in wins)}, duel "
          f"{sum(w for w, d in wins if d)}/{sum(d for _, d in wins)}", flush=True)
    pol = ActorCritic()
    opt = torch.optim.Adam(pol.parameters(), lr=args.lr)
    Ot, At = torch.as_tensor(O), torch.as_tensor(A)
    n = len(Ot)
    for ep in range(args.epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for s in range(0, n, 1024):
            mb = perm[s:s + 1024]
            lp, _ = pol.log_prob(Ot[mb], At[mb])
            loss = -lp.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
            opt.step()
            tot += loss.item() * len(mb)
        print(f"epoch {ep + 1}: bc nll {tot / n:.3f}", flush=True)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"policy": pol.state_dict(), "iter": 0, "args": vars(args),
                "cfg": {"ship_class": args.cls, "action_repeat": 5, "bc": "smuggle"}}, outp)
    print(f"wrote {outp}")


if __name__ == "__main__":
    main()
