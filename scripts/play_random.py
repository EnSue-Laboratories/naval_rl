#!/usr/bin/env python3
"""Random-policy vs random-policy match runner.

Runs N matches in which BOTH agents act with i.i.d. uniform random actions.
Each match gets a fixed seed and is saved as a JSON replay; a summary is
printed. This is the environment sanity check before any training.

Usage (from the project root):
    python scripts/play_random.py --matches 5
    python scripts/play_random.py --seed 42 --islands --no-shaping
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naval.config import MatchConfig
from naval.env import ACTION_SHAPE, NavalParallelEnv


def run_match(env: NavalParallelEnv, seed: int) -> dict:
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    steps = 0
    reward_sum = {a: 0.0 for a in env.possible_agents}
    info = {a: {} for a in env.possible_agents}
    while env.agents:
        actions = {
            a: rng.integers(0, ACTION_SHAPE, size=len(ACTION_SHAPE), dtype=np.int64)
            for a in env.possible_agents
        }
        _, rewards, _, _, step_info = env.step(actions)
        for a in env.possible_agents:
            reward_sum[a] += rewards[a]
            info[a] = step_info[a]
        steps += 1
    first = env.possible_agents[0]
    return {
        "seed": seed,
        "winner": info[first].get("winner"),
        "reason": info[first].get("reason"),
        "steps": steps,
        "rewards": reward_sum,
        "hp": {a: info[a].get("hp", float("nan")) for a in env.possible_agents},
        "loadouts": {a: info[a].get("loadout") for a in env.possible_agents},
        "replay": env.last_replay_path,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="random vs random naval matches")
    ap.add_argument("--matches", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None,
                    help="seed of the first match (default: time-based); "
                         "subsequent matches use seed+i")
    ap.add_argument("--no-shaping", action="store_true",
                    help="disable per-hit shaping rewards (pure win/lose)")
    ap.add_argument("--islands", action="store_true",
                    help="add one central island obstacle")
    ap.add_argument("--timeout", type=float, default=None,
                    help="override match timeout (seconds)")
    ap.add_argument("--replays-dir", default=str(ROOT / "replays"))
    args = ap.parse_args()

    seed0 = args.seed if args.seed is not None else int(time.time()) % 10**9
    cfg_kwargs = {"timeout_s": args.timeout} if args.timeout is not None else {}
    cfg = MatchConfig(
        shaping=not args.no_shaping,
        islands=((500.0, 500.0, 90.0),) if args.islands else (),
        **cfg_kwargs,
    )
    rows = []
    for i in range(args.matches):
        env = NavalParallelEnv(cfg, record_replays=True,
                               replays_dir=args.replays_dir)
        r = run_match(env, seed0 + i)
        rows.append(r)
        print(f"match {i + 1}/{args.matches} seed={r['seed']}: "
              f"winner={r['winner']} reason={r['reason']} steps={r['steps']} "
              f"hp=({r['hp']['ship_0']:.0f},{r['hp']['ship_1']:.0f}) "
              f"rewards=({r['rewards']['ship_0']:+.1f},{r['rewards']['ship_1']:+.1f}) "
              f"-> {r['replay']}")
    wins = {a: sum(1 for r in rows if r["winner"] == a)
            for a in ("ship_0", "ship_1")}
    draws = sum(1 for r in rows if r["winner"] is None)
    by_reason: dict = {}
    for r in rows:
        by_reason[r["reason"]] = by_reason.get(r["reason"], 0) + 1
    print(f"\nsummary: ship_0 wins {wins['ship_0']}, ship_1 wins {wins['ship_1']}, "
          f"{draws} draws | end reasons: {by_reason}")
    print(f"replays: {args.replays_dir}/  (view: python viewer/replay_viewer.py <file>)")


if __name__ == "__main__":
    main()
