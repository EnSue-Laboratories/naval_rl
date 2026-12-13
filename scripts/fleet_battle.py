#!/usr/bin/env python
"""Multi-ship melee (舰队混战) and wave mode (车轮战) with existing checkpoints.

Every ship acts with its class's checkpoint (one network per checkpoint, all
ships using it decided in ONE batched forward pass), or a scripted captain
(``scripted``: steam captain / torpedo sub / ASW hunter), or holds / acts
randomly.

Examples::

    # 4-ship fleet vs 4 waves of 10 Goz patrol boats (one wave at a time)
    python scripts/fleet_battle.py \\
        --fleet battleship=models/battleship4.pt cruiser=models/cruiser6.pt \\
                destroyer=scripted supply=models/supply2.pt \\
        --attackers patrol=models/goz3.pt:goz --wave-size 10 --waves 4

    # plain fleet battle: 3 v 3, no waves
    python scripts/fleet_battle.py --fleet battleship=A.pt cruiser=B.pt cruiser=B.pt \\
        --enemy battleship=A.pt cruiser=B.pt cruiser=B.pt

Ship spec: ``class=policy[:loadout]`` with policy a checkpoint path,
``scripted``, ``hold`` or ``random``; loadout a preset (``goz``) or k=v list
for patrol boats.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naval.config import MatchConfig
from naval.env import ACTION_SHAPE, NavalParallelEnv
from naval.loadout import parse_loadout
from naval.scripted import scripted_env
from naval.ships import get_class

HOLD = np.array([1, 1, 1] + [0] * (len(ACTION_SHAPE) - 3), dtype=np.int64)


def parse_ship(spec: str):
    cls, _, rest = spec.partition("=")
    pol, _, lo = rest.partition(":")
    return get_class(cls).name, (pol or "hold"), (lo or None)


class Pilots:
    """Decides every ship's action each step; checkpoints are batched."""

    def __init__(self, env: NavalParallelEnv, specs: dict, device: str = "cpu"):
        from scripts.eval_policy import load_policy
        self.env = env
        self.device = torch.device(device)
        self.specs = specs                         # agent -> policy spec
        self.nets = {}
        for pol in sorted(set(specs.values())):
            if pol not in ("scripted", "hold", "random"):
                self.nets[pol] = load_policy(pol).to(self.device)
        self.memo = {a: {} for a in specs}
        self.rng = np.random.default_rng(0)
        self.infer_s = 0.0

    def reset(self, seed: int):
        self.memo = {a: {} for a in self.specs}
        self.rng = np.random.default_rng(seed ^ 0x9E3779B9)
        torch.manual_seed(seed)

    def act(self, obs: dict) -> dict:
        env = self.env
        w = env._world
        acts = {}
        groups = {}
        for a, pol in self.specs.items():
            if w.ships[a].dead:
                continue
            if pol in self.nets:
                groups.setdefault(pol, []).append(a)
            elif pol == "scripted":
                acts[a] = scripted_env(env, a, self.memo[a])
            elif pol == "random":
                acts[a] = self.rng.integers(0, ACTION_SHAPE)
            else:
                acts[a] = HOLD
        t0 = time.perf_counter()
        for pol, agents in groups.items():
            x = torch.as_tensor(np.stack([obs[a] for a in agents]), dtype=torch.float32,
                                device=self.device)
            with torch.no_grad():
                a_t, _ = self.nets[pol].sample(x)
            for a, row in zip(agents, a_t.cpu().numpy()):
                acts[a] = row
        self.infer_s += time.perf_counter() - t0
        return acts


def build(args):
    fleet = [parse_ship(s) for s in args.fleet]
    enemy = [parse_ship(s) for s in (args.enemy or [])]
    attackers = [parse_ship(s) for s in (args.attackers or [])]
    if attackers and enemy:
        raise SystemExit("use --enemy (fixed fleet) or --attackers (waves), not both")
    agents, classes, teams, specs, loadouts, names = [], {}, {}, {}, {}, {}
    for i, (cls, pol, lo) in enumerate(fleet):
        a = f"f{i}"
        agents.append(a)
        classes[a], teams[a], specs[a] = cls, 0, pol
        if lo:
            nm, loadouts[a] = parse_loadout(lo)
    if attackers:
        cls, pol, lo = attackers[0]
        for i in range(args.wave_size):
            a = f"w{i}"
            agents.append(a)
            classes[a], teams[a], specs[a] = cls, 1, pol
            if lo:
                _, loadouts[a] = parse_loadout(lo)
    for i, (cls, pol, lo) in enumerate(enemy):
        a = f"e{i}"
        agents.append(a)
        classes[a], teams[a], specs[a] = cls, 1, pol
        if lo:
            _, loadouts[a] = parse_loadout(lo)
    cfg = MatchConfig(shaping=False, action_repeat=args.action_repeat,
                      timeout_s=args.timeout, friendly_fire=not args.no_friendly_fire)
    if args.spawn_margin is not None:
        cfg = dataclasses.replace(cfg, spawn_margin=args.spawn_margin)
    env = NavalParallelEnv(cfg, record_replays=args.record, replays_dir=args.replays_dir,
                           agents=agents)
    opts = {"classes": classes, "teams": teams, "loadouts": loadouts}
    if attackers:
        a_cls, _, a_lo = attackers[0]
        opts["waves"] = {"team": 1, "size": args.wave_size, "count": args.waves,
                         "mode": args.mode, "cls": a_cls,
                         "loadout": parse_loadout(a_lo)[1] if a_lo else None}
    return env, opts, specs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fleet", nargs="+", required=True, help="class=policy[:loadout] ...")
    ap.add_argument("--enemy", nargs="*", help="fixed enemy fleet (no waves)")
    ap.add_argument("--attackers", nargs="*", help="wave attacker spec (first one used)")
    ap.add_argument("--wave-size", type=int, default=10)
    ap.add_argument("--waves", type=int, default=4)
    ap.add_argument("--mode", choices=("wave", "rolling"), default="wave")
    ap.add_argument("--matches", type=int, default=1)
    ap.add_argument("--seed-base", type=int, default=70000)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--action-repeat", type=int, default=5)
    ap.add_argument("--spawn-margin", type=float, default=None)
    ap.add_argument("--device", choices=("cpu", "mps"), default="cpu",
                    help="batched policy inference device (mps only pays off at large batches)")
    ap.add_argument("--no-friendly-fire", action="store_true",
                    help="shells / torpedoes / charges pass allied hulls")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--replays-dir", default="replays/fleet")
    ap.add_argument("--json", default=None, help="write per-match metrics here")
    args = ap.parse_args()

    env, opts, specs = build(args)
    pilots = Pilots(env, specs, device=args.device)
    rows = []
    for i in range(args.matches):
        seed = args.seed_base + i
        pilots.reset(seed)
        obs, _ = env.reset(seed=seed, options=opts)
        t0 = time.perf_counter()
        pilots.infer_s = 0.0
        steps = 0
        info = {}
        while env.agents:
            obs, _, _, _, info = env.step(pilots.act(obs))
            steps += 1
        wall = time.perf_counter() - t0
        res = env._result
        m = res.get("metrics") or {}
        row = {"seed": seed, "winner": res["winner"], "reason": res["reason"],
               "steps": steps, "wall_s": round(wall, 2),
               "steps_per_s": round(steps / max(wall, 1e-9), 1),
               "infer_share": round(pilots.infer_s / max(wall, 1e-9), 3), **m}
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "kill_times"},
                         ensure_ascii=False))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    if env.last_replay_path:
        print("replay:", env.last_replay_path)


if __name__ == "__main__":
    main()
