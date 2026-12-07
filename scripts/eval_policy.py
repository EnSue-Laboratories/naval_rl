#!/usr/bin/env python3
"""Evaluate a trained checkpoint.

Plays ``--matches`` matches with the checkpoint policy as ship_0 against:
  * the uniform-random policy (``--against random``), or
  * a second checkpoint (``--against <other.ckpt>``)

Fixed match seeds => reproducible evaluation. One JSON replay per match
(default directory ``replays/eval``), so progress can be watched in the
viewer as training advances.

Usage (from project root):
    .venv/bin/python scripts/eval_policy.py --ckpt train/checkpoints/ppo/final.pt
    .venv/bin/python scripts/eval_policy.py --ckpt A/final.pt --against B/final.pt --matches 64
"""
from __future__ import annotations

import argparse
import math
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naval.config import MatchConfig
from naval.env import ACTION_SHAPE, NavalParallelEnv


def load_policy(ckpt_path: str) -> torch.nn.Module:
    """Load a checkpoint; older ones (smaller observation, no launch head)
    are adapted like ``train_ppo.py --init`` does."""
    from train.train_ppo import ActorCritic, adapt_state_dict

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    pol = ActorCritic()
    fitted, notes = adapt_state_dict(ckpt["policy"], pol.state_dict())
    if notes:
        print(f"{Path(ckpt_path).name}: older checkpoint adapted ({len(notes)} changes: "
              "new inputs zero-weighted, new launch heads start on hold)")
    pol.load_state_dict(fitted)
    pol.eval()
    return pol


def random_actions(rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, ACTION_SHAPE, size=len(ACTION_SHAPE), dtype=np.int64)


def steam_captain_env(env, me: str, memo: dict) -> np.ndarray:
    """``steam_captain`` for a ship inside ``env``: the env mirrors the turn /
    turret inputs of a ship that starts in the east (so policies always see
    "start west"), but the captain thinks in world coordinates, so pre-flip
    them and the env's mirroring flips them back."""
    a = steam_captain(env._world, me, memo)
    if env._mirror.get(me):
        a = a.copy()
        a[1] = 2 - a[1]
        a[2] = 2 - a[2]
    return a


def steam_captain(w, me: str, memo: dict) -> np.ndarray:
    """蒸汽战列舰's scripted captain: only what it can see (eyes, no radar).
    In sight: steer at the enemy, train the turrets on it, pick the range
    level nearest the distance and fire when on target. Out of sight: steam
    towards where it last saw the enemy, else the map centre."""
    s = w.ships[me]
    e = next(x for k, x in w.ships.items() if k != me)
    d = math.hypot(e.x - s.x, e.y - s.y)
    n = len(ACTION_SHAPE)
    if not e.dead and d <= s.sight(w.cfg):
        memo["seen"] = (e.x, e.y)
        tx, ty = e.x + e.vx * d / s.shell_speed, e.y + e.vy * d / s.shell_speed
    else:
        tx, ty = memo.get("seen", (w.cfg.map_size / 2.0, w.cfg.map_size / 2.0))
        if math.hypot(tx - s.x, ty - s.y) < 30.0:
            memo.pop("seen", None)
        want = math.atan2(ty - s.y, tx - s.x)
        dh = (want - s.heading + math.pi) % (2 * math.pi) - math.pi
        turn = 0 if dh > 0.05 else (2 if dh < -0.05 else 1)
        return np.array([2, turn, 1] + [0] * (n - 3), dtype=np.int64)
    want = math.atan2(ty - s.y, tx - s.x)
    dh = (want - s.heading + math.pi) % (2 * math.pi) - math.pi
    turn = 0 if dh > 0.05 else (2 if dh < -0.05 else 1)
    dt_ = (want - s.turret + math.pi) % (2 * math.pi) - math.pi
    tur = 0 if dt_ > 0.03 else (2 if dt_ < -0.03 else 1)
    aim = math.hypot(tx - s.x, ty - s.y)
    lv = int(np.argmin([abs(r - aim) for r in s.shell_ranges]))
    fire = 1 if (abs(dt_) < 0.08 and aim <= s.shell_ranges[-1] + 30.0) else 0
    return np.array([2, turn, tur, lv, fire] + [0] * (n - 5), dtype=np.int64)


def play_match(policy, opponent_kind, opponent, cfg, seed, record, replays_dir,
               reset_opts=None):
    env = NavalParallelEnv(cfg, record_replays=record,
                           replays_dir=replays_dir if record else "replays")
    opts = dict(reset_opts or {})
    opts["swap_sides"] = bool(seed % 2)      # half the matches from each side
    env.reset(seed=seed, options=opts)
    rng = np.random.default_rng(seed ^ 0x517CC1B7)
    steps = 0
    total = 0.0
    memo: dict = {}
    while env.agents:
        obs = {a: env._obs_cache[a] for a in env.possible_agents}
        tobs = torch.tensor(np.stack([obs[a] for a in env.possible_agents]),
                            dtype=torch.float32)
        with torch.no_grad():
            a0, _ = policy.sample(tobs[:1])
        a_pol = a0.cpu().numpy()[0]
        if opponent_kind == "random":
            a_opp = random_actions(rng)
        elif opponent_kind == "steam":      # scripted 1890s captain
            a_opp = steam_captain_env(env, "ship_1", memo)
        elif opponent_kind == "idle":       # a target that just floats there
            a_opp = np.array([1, 1, 1] + [0] * (len(ACTION_SHAPE) - 3), dtype=np.int64)
        else:
            with torch.no_grad():
                a1, _ = opponent.sample(tobs[1:2])
            a_opp = a1.cpu().numpy()[0]
        _, r, _, _, info = env.step({"ship_0": a_pol, "ship_1": a_opp})
        total += r["ship_0"]
        steps += 1
    log = env._world.event_log
    torp = {a: {"launched": sum(e["type"] == "torpedo_launch" and e["agent"] == a for e in log),
                "hits": sum(e["type"] == "torpedo_hit" and e["agent"] == a for e in log)}
            for a in env.possible_agents}
    msl = {a: {"launched": sum(e["type"] == "missile_launch" and e["agent"] == a for e in log),
               "hits": sum(e["type"] == "missile_hit" and e["agent"] == a for e in log),
               "int_launched": sum(e["type"] == "intercept_launch" and e["agent"] == a
                                   for e in log),
               "int_kills": sum(e["type"] == "intercept_kill" and e["agent"] == a
                                for e in log)}
           for a in env.possible_agents}
    winner = info["ship_0"].get("winner")
    by_torp = any(e["type"] == "sink" and e.get("by") == winner
                  and e.get("weapon") == "torpedo" for e in log) if winner else False
    by_msl = any(e["type"] == "sink" and e.get("by") == winner
                 and e.get("weapon") == "missile" for e in log) if winner else False
    sink = next((e for e in log if e["type"] == "sink"), None)
    how = None
    if sink is not None:
        how = sink.get("weapon") or sink.get("cause") or "shell"
        if any(e["type"] == "detonation" and e.get("agent") == sink["agent"] for e in log):
            how += "+magazine"
    return {
        "torpedoes": torp,
        "torpedo_decided": by_torp,
        "missiles": msl,
        "missile_decided": by_msl,
        "sunk_by": how,
        "seed": seed,
        "winner": info["ship_0"].get("winner"),
        "reason": info["ship_0"].get("reason"),
        "steps": steps,
        "policy_reward": total,
        "replay": env.last_replay_path,
    }


def main():
    ap = argparse.ArgumentParser(description="evaluate a naval PPO checkpoint")
    ap.add_argument("--ckpt", required=True, help="checkpoint .pt of the policy")
    ap.add_argument("--against", default="random",
                    help="'random', 'idle' (never moves or fires), 'steam' (scripted captain) or a second checkpoint .pt")
    ap.add_argument("--matches", type=int, default=32)
    ap.add_argument("--seed-base", type=int, default=50_000)
    ap.add_argument("--no-shaping", action="store_true",
                    help="evaluate under pure win/lose rewards")
    ap.add_argument("--record", action="store_true",
                    help="save one JSON replay per match")
    ap.add_argument("--spawn-margin", type=float, default=None,
                    help="spawn margin (gap = 1000 - 2*margin); default = full game (100)")
    ap.add_argument("--replays-dir", default=str(ROOT / "replays" / "eval"))
    ap.add_argument("--loadout", default=None,
                    help="ship_0 (the policy) loadout: preset name (e.g. 'goz') or "
                         "k=v,...; default: the one the checkpoint was trained with, "
                         "else random")
    ap.add_argument("--opp-loadout", default=None,
                    help="ship_1 loadout (preset or k=v,...); default: the opponent "
                         "checkpoint's, else random")
    ap.add_argument("--ship-class", default=None,
                    help="ship_0 class (patrol, supply, cruiser); default: the checkpoint's")
    ap.add_argument("--opp-class", default=None,
                    help="ship_1 class; default: the opponent checkpoint's ship class, "
                         "or (vs random) the opponent class the policy trained against")
    args = ap.parse_args()

    from naval.loadout import parse_loadout
    from naval.ships import get_class

    def _ckpt_cfg(path) -> dict:
        if not path or path in ("random", "idle", "steam"):
            return {}
        return torch.load(path, map_location="cpu", weights_only=True).get("cfg", {})

    def _ckpt_loadout(path):
        return _ckpt_cfg(path).get("loadout")

    pol_cfg = _ckpt_cfg(args.ckpt)
    ship_class = get_class(args.ship_class or pol_cfg.get("ship_class")).name
    opp_default = (_ckpt_cfg(args.against).get("ship_class") if args.against not in ("random", "idle", "steam")
                   else pol_cfg.get("opp_class"))
    opp_class = get_class(args.opp_class or opp_default).name
    reset_opts = {"loadouts": {}, "names": {},
                  "classes": {"ship_0": ship_class, "ship_1": opp_class}}
    for agent, spec in (("ship_0", args.loadout or _ckpt_loadout(args.ckpt)),
                        ("ship_1", args.opp_loadout or _ckpt_loadout(args.against))):
        if spec:
            name, pts = parse_loadout(spec)
            reset_opts["loadouts"][agent] = pts
            if name:
                reset_opts["names"][agent] = name

    ckpt_cfg = torch.load(args.ckpt, map_location="cpu", weights_only=True).get("cfg", {})
    # the policy was trained deciding every `action_repeat` ticks: evaluate it the same way
    cfg = MatchConfig(shaping=not args.no_shaping,
                      action_repeat=int(ckpt_cfg.get("action_repeat", 1)))
    if args.spawn_margin is not None:
        cfg = dataclasses.replace(cfg, spawn_margin=args.spawn_margin)
    policy = load_policy(args.ckpt)
    opponent = None
    if args.against not in ("random", "idle", "steam"):
        opponent = load_policy(args.against)

    rows = [
        play_match(policy, args.against,
                   opponent, cfg, args.seed_base + i, args.record, args.replays_dir,
                   reset_opts)
        for i in range(args.matches)
    ]
    pol_wins = sum(1 for r in rows if r["winner"] == "ship_0")
    opp_wins = sum(1 for r in rows if r["winner"] == "ship_1")
    draws = sum(1 for r in rows if r["winner"] is None)
    by_reason = {}
    for r in rows:
        by_reason[r["reason"]] = by_reason.get(r["reason"], 0) + 1
    print(f"policy: {args.ckpt} [{ship_class}]  vs  {args.against} [{opp_class}]  "
          f"({args.matches} matches, spawn gap {cfg.map_size - 2 * cfg.spawn_margin:g})")
    print(f"policy wins {pol_wins}, opponent wins {opp_wins}, draws {draws} "
          f"| win rate {pol_wins / max(1, args.matches):.2f} | reasons: {by_reason}")
    for side, par in (("west", 0), ("east", 1)):    # swap_sides = odd seeds: policy in the east
        sr = [r for r in rows if r["seed"] % 2 == par]
        if sr:
            print(f"  policy starting {side}: wins {sum(r['winner'] == 'ship_0' for r in sr)}, "
                  f"losses {sum(r['winner'] == 'ship_1' for r in sr)}, "
                  f"draws {sum(r['winner'] is None for r in sr)}")
    print(f"avg steps: {np.mean([r['steps'] for r in rows]):.0f}, "
          f"avg policy reward: {np.mean([r['policy_reward'] for r in rows]):+.1f}")
    n = max(1, len(rows))
    tl = {a: sum(r["torpedoes"][a]["launched"] for r in rows) for a in ("ship_0", "ship_1")}
    th = {a: sum(r["torpedoes"][a]["hits"] for r in rows) for a in ("ship_0", "ship_1")}
    if tl["ship_0"] or tl["ship_1"]:
        dec = sum(r["torpedo_decided"] for r in rows)
        print(f"torpedoes per match: policy {tl['ship_0'] / n:.2f} launched, "
              f"{th['ship_0'] / n:.2f} hits | opponent {tl['ship_1'] / n:.2f} launched, "
              f"{th['ship_1'] / n:.2f} hits | sunk by a torpedo: {dec} matches "
              f"(policy {sum(r['torpedo_decided'] and r['winner'] == 'ship_0' for r in rows)})")
        hit_seeds = [r["seed"] for r in rows if th["ship_0"] and r["torpedoes"]["ship_0"]["hits"]]
        if hit_seeds:
            print(f"seeds with a policy torpedo hit: {hit_seeds[:12]}")
    ml = {a: sum(r["missiles"][a]["launched"] for r in rows) for a in ("ship_0", "ship_1")}
    il = {a: sum(r["missiles"][a]["int_launched"] for r in rows) for a in ("ship_0", "ship_1")}
    if ml["ship_0"] or ml["ship_1"] or il["ship_0"] or il["ship_1"]:
        mh = {a: sum(r["missiles"][a]["hits"] for r in rows) for a in ("ship_0", "ship_1")}
        ik = {a: sum(r["missiles"][a]["int_kills"] for r in rows) for a in ("ship_0", "ship_1")}
        print(f"missiles per match: policy {ml['ship_0'] / n:.2f} launched, "
              f"{mh['ship_0'] / n:.2f} hits | opponent {ml['ship_1'] / n:.2f} launched, "
              f"{mh['ship_1'] / n:.2f} hits | sunk by a missile: "
              f"{sum(r['missile_decided'] for r in rows)} matches")
        for a, who in (("ship_0", "policy"), ("ship_1", "opponent")):
            if il[a]:
                print(f"interceptors ({who}): {il[a]} launched, {ik[a]} kills "
                      f"({ik[a] / il[a]:.0%} per interceptor)")
        mseeds = [r["seed"] for r in rows if r["missiles"]["ship_0"]["hits"]]
        if mseeds:
            print(f"seeds with a policy missile hit: {mseeds[:12]}")
        iseeds = [r["seed"] for r in rows
                  if r["missiles"]["ship_0"]["int_kills"] + r["missiles"]["ship_1"]["int_kills"]]
        if iseeds:
            print(f"seeds with an interception: {iseeds[:12]}")
    sunk = {}
    for r in rows:
        if r["sunk_by"]:
            sunk[r["sunk_by"]] = sunk.get(r["sunk_by"], 0) + 1
    if sunk:
        print(f"sinks by cause: {sunk}")
    if args.record:
        print(f"replays: {args.replays_dir}/ (view: .venv/bin/python "
              f"viewer/replay_viewer.py <file>)")


if __name__ == "__main__":
    main()
