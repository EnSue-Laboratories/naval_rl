"""Behaviour-clone the scripted steam captain into a policy checkpoint.

A warm start for PPO on the 蒸汽战列舰 (steam) class: the scripted captain
(naval/scripted.py) sails ship_0 against a fixed checkpoint (ship_1), and
the policy learns the captain's actions *in its own frame* (the env mirrors
the inputs of an east-side ship, so steam_captain_env's output is exactly
what the policy has to emit). The critic is fitted to the discounted
(shaped) returns so PPO does not start from a random value function.

usage:
    python train/bc_scripted.py --opp models/battleship2.pt --opp-class battleship \\
        --episodes 160 --out train/checkpoints/steam_bc/final.pt
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naval.config import MatchConfig
from naval.env import NavalParallelEnv
from naval.scripted import steam_captain_env
from train.train_ppo import REWARD_SCALE, ActorCritic, load_compatible


def rollouts(opp, opp_class, episodes, margins, seed0, gamma):
    obs_l, act_l, ret_l = [], [], []
    wins = 0
    for k in range(episodes):
        cfg = dataclasses.replace(MatchConfig(), spawn_margin=margins[k % len(margins)])
        env = NavalParallelEnv(cfg, record_replays=False)
        o, _ = env.reset(seed=seed0 + k, options={
            "classes": {"ship_0": "steam", "ship_1": opp_class},
            "swap_sides": bool(k % 2)})
        memo, ep_obs, ep_act, ep_rew = {}, [], [], []
        while env.agents:
            a0 = steam_captain_env(env, "ship_0", memo)
            with torch.no_grad():
                a1, _ = opp.sample(torch.tensor(o["ship_1"][None], dtype=torch.float32))
            ep_obs.append(o["ship_0"])
            ep_act.append(a0)
            o, r, _, _, info = env.step({"ship_0": a0, "ship_1": a1.numpy()[0]})
            ep_rew.append(r["ship_0"] * REWARD_SCALE)
        wins += info["ship_0"].get("winner") == "ship_0"
        g, rets = 0.0, []
        for rw in reversed(ep_rew):
            g = rw + gamma * g
            rets.append(g)
        obs_l += ep_obs
        act_l += ep_act
        ret_l += rets[::-1]
    return (np.array(obs_l, np.float32), np.array(act_l, np.int64),
            np.array(ret_l, np.float32), wins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opp", required=True, help="fixed opponent checkpoint (ship_1)")
    ap.add_argument("--opp-class", default="battleship")
    ap.add_argument("--episodes", type=int, default=160)
    ap.add_argument("--margins", default="300,200,100",
                    help="spawn margins cycled over the episodes (gap = 1000 - 2 m)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    opp = ActorCritic()
    load_compatible(opp, torch.load(args.opp, map_location="cpu", weights_only=True)["policy"],
                    verbose=False)
    opp.eval()
    margins = [float(m) for m in args.margins.split(",")]
    obs, act, ret, wins = rollouts(opp, args.opp_class, args.episodes, margins,
                                   90_000 + args.seed * 1000, args.gamma)
    print(f"{len(obs)} samples from {args.episodes} captain episodes "
          f"(captain won {wins}/{args.episodes})", flush=True)

    pol = ActorCritic()
    opt = torch.optim.Adam(pol.parameters(), lr=args.lr)
    O, A, R = map(torch.tensor, (obs, act, ret))
    n = len(O)
    for ep in range(args.epochs):
        perm = torch.randperm(n)
        tot_bc = tot_v = 0.0
        for s in range(0, n, 1024):
            mb = perm[s:s + 1024]
            lp, _ = pol.log_prob(O[mb], A[mb])
            v = pol.value(O[mb])
            bc = -lp.mean()
            vl = torch.nn.functional.mse_loss(v, R[mb])
            loss = bc + 0.5 * vl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
            opt.step()
            tot_bc += bc.item() * len(mb)
            tot_v += vl.item() * len(mb)
        print(f"epoch {ep + 1}: bc nll {tot_bc / n:.3f}  value mse {tot_v / n:.3f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"policy": pol.state_dict(), "iter": 0, "args": vars(args),
                "cfg": {"shaping": True, "islands": False, "spawn_margin": margins[0],
                        "action_repeat": MatchConfig().action_repeat, "stage": 0,
                        "loadout": None, "ship_class": "steam",
                        "opp_class": args.opp_class}}, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
