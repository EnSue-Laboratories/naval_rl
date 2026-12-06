#!/usr/bin/env python3
"""PPO mirror self-play for NavalParallelEnv (CleanRL-style, torch).

One network plays BOTH ships (mirror self-play); both agents' experience
trains the same policy. Episodes are full matches (sink or timeout), GAE
bootstrapped at episode boundaries; shaping is a config flag so it can be
phased out later without code changes.

Usage (from the project root):
    # train
    .venv/bin/python train/ppo_selfplay.py --iters 40 --envs 8 --tag v1
    .venv/bin/python train/ppo_selfplay.py --iters 40 --envs 8 --tag v2 --no-shaping
    # evaluate a checkpoint vs the uniform-random baseline
    .venv/bin/python train/ppo_selfplay.py --eval --ckpt checkpoints/naval_v1/last.pt --matches 20
    # evaluate two checkpoints against each other
    .venv/bin/python train/ppo_selfplay.py --eval --ckpt A.pt --opponent ckpt --opp-ckpt B.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils as nn_utils
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naval.config import MatchConfig
from naval.env import ACTION_SHAPE, NavalParallelEnv, OBS_DIM

AGENTS = ("ship_0", "ship_1")
HIDDEN = 256


# ---------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------
class ActorCritic(nn.Module):
    """LN -> MLP(256) trunk; one logit head per MultiDiscrete dim + value head."""

    def __init__(self):
        super().__init__()
        self.obs_ln = nn.LayerNorm(OBS_DIM)
        self.fc1 = nn.Linear(OBS_DIM, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, HIDDEN)
        self.heads = nn.ModuleList([nn.Linear(HIDDEN, int(n)) for n in ACTION_SHAPE])
        self.v_head = nn.Linear(HIDDEN, 1)

    def forward(self, obs: torch.Tensor):
        x = torch.tanh(self.fc1(self.obs_ln(obs)))
        x = torch.tanh(self.fc2(x))
        logits = [h(x) for h in self.heads]
        value = self.v_head(x).squeeze(-1)
        return logits, value

    def act(self, obs: torch.Tensor):
        """Sampled actions (n,5), summed logprobs, entropy, values."""
        logits, value = self.forward(obs)
        dists = [Categorical(logits=l) for l in logits]
        acts = [d.sample() for d in dists]
        logp = sum(d.log_prob(a) for d, a in zip(dists, acts))
        ent = sum(d.entropy() for d in dists)
        return torch.stack(acts, dim=-1), logp, ent, value

    def evaluate(self, obs: torch.Tensor, acts: torch.Tensor):
        logits, value = self.forward(obs)
        dists = [Categorical(logits=l) for l in logits]
        logp = sum(d.log_prob(acts[:, i]) for i, d in enumerate(dists))
        ent = sum(d.entropy() for d in dists)
        return logp, ent, value


# ---------------------------------------------------------------------------
# rollout (mirror self-play over M parallel match envs)
# ---------------------------------------------------------------------------
def empty_episode() -> Dict:
    return {"obs": [], "act": [], "logp": [], "val": [], "rew": [], "dones": []}


def add_gae(ep: Dict, gamma: float, lam: float, lastvalue: float,
            device: torch.device) -> None:
    """Textbook GAE with episode-boundary bootstrap (lastvalue)."""
    vals = torch.as_tensor(np.asarray(ep["val"]), dtype=torch.float32, device=device)
    rews = torch.as_tensor(np.asarray(ep["rew"]), dtype=torch.float32, device=device)
    dones = torch.as_tensor(np.asarray(ep["dones"]), dtype=torch.float32, device=device)
    T = len(rews)
    nextvals = torch.cat([vals[1:], torch.as_tensor([lastvalue], device=device)])
    nextvals = nextvals * (1.0 - dones)
    deltas = rews + gamma * nextvals - vals
    advs = torch.zeros(T, dtype=torch.float32, device=device)
    lasta = 0.0
    for t in range(T - 1, -1, -1):
        advs[t] = deltas[t] + gamma * lam * lasta * (1.0 - dones[t])
        lasta = advs[t]
    ep["adv"] = advs.cpu().numpy()
    ep["ret"] = (advs + vals).cpu().numpy()


def collect(policy, envs: List[NavalParallelEnv], obs_cache: Dict[int, dict],
            rng: np.random.Generator, ticks: int, gamma: float, lam: float,
            device: torch.device):
    """Run all live envs for `ticks` ticks (resetting matches as they end).
    Returns (buffer arrays, per-iteration episode stats)."""
    episodes: List[Dict] = []
    stats = {"wins": {a: 0 for a in AGENTS}, "draws": 0, "reasons": {},
             "term_rew": {a: [] for a in AGENTS}, "steps": []}

    def push_episode(ep, done: bool):
        lastvalue = 0.0
        if not done:
            obs_t = torch.as_tensor(np.stack(ep["obs"]), dtype=torch.float32,
                                    device=device)
            lastvalue = float(policy(obs_t.unsqueeze(0))[1].item())
        add_gae(ep, gamma, lam, lastvalue, device)
        episodes.append(ep)

    eps: Dict[int, Dict] = {i: empty_episode() for i in range(len(envs))}
    for _ in range(ticks):
        live = [i for i, e in enumerate(envs) if e.agents]
        if not live:
            break
        batch = np.stack([obs_cache[i][a] for i in live for a in AGENTS])
        t_obs = torch.as_tensor(batch, dtype=torch.float32, device=device)
        acts, logp, _ent, val = policy.act(t_obs)
        acts = acts.detach().cpu().numpy()
        logp = logp.detach().cpu().numpy()
        val = val.detach().cpu().numpy()
        for k, i in enumerate(live):
            a0, a1 = acts[2 * k], acts[2 * k + 1]
            o, rew, term, _trunc, info = envs[i].step({"ship_0": a0, "ship_1": a1})
            obs_cache[i] = o
            for j, a in enumerate(AGENTS):
                e = eps[i]
                e["obs"].append(batch[2 * k + j])
                e["act"].append(acts[2 * k + j])
                e["logp"].append(logp[2 * k + j])
                e["val"].append(val[2 * k + j])
                e["rew"].append(rew[a])
                e["dones"].append(1.0 if term[a] else 0.0)
            if term["ship_0"] and term["ship_1"]:
                push_episode(eps[i], done=True)
                winner = info["ship_0"]["winner"]
                if winner is None:
                    stats["draws"] += 1
                else:
                    stats["wins"][winner] += 1
                reason = info["ship_0"]["reason"]
                stats["reasons"][reason] = stats["reasons"].get(reason, 0) + 1
                stats["steps"].append(info["ship_0"]["steps"])
                for a in AGENTS:
                    stats["term_rew"][a].append(info[a]["terminal_reward"])
                o, _ = envs[i].reset(seed=int(rng.integers(0, 2**31)))
                obs_cache[i] = o
                eps[i] = empty_episode()
    for i, env in enumerate(envs):
        if env.agents:  # partial episode at the rollout boundary: bootstrap
            push_episode(eps[i], done=False)
    return stack_buffer(episodes), stats


def stack_buffer(episodes: List[Dict]):
    obs = np.stack([o for ep in episodes for o in ep["obs"]], dtype=np.float32)
    act = np.stack([a for ep in episodes for a in ep["act"]], dtype=np.int64)
    logp = np.concatenate([np.asarray(ep["logp"], dtype=np.float32)
                           for ep in episodes])
    val = np.concatenate([np.asarray(ep["val"], dtype=np.float32)
                          for ep in episodes])
    rew = np.concatenate([np.asarray(ep["rew"], dtype=np.float32)
                          for ep in episodes])
    adv = np.concatenate([np.asarray(ep["adv"], dtype=np.float32)
                          for ep in episodes])
    ret = np.concatenate([np.asarray(ep["ret"], dtype=np.float32)
                          for ep in episodes])
    return obs, act, logp, val, rew, adv, ret


# ---------------------------------------------------------------------------
# PPO update
# ---------------------------------------------------------------------------
def ppo_update(policy, opt, obs, act, logp, adv, ret,
               n_epochs, mb, clip, ent_coef, vf_coef, max_gnorm, device):
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
    act_t = torch.as_tensor(act, dtype=np.int64, device=device)
    oldlogp = torch.as_tensor(logp, dtype=torch.float32, device=device)
    adv_t = torch.as_tensor(adv, dtype=torch.float32, device=device)
    ret_t = torch.as_tensor(ret, dtype=torch.float32, device=device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    N = obs_t.shape[0]
    losses, pols, vals = [], [], []
    for _ in range(n_epochs):
        idx = torch.randperm(N, device=device)
        for s in range(0, N, mb):
            b = idx[s:s + mb]
            newlogp, ent, newval = policy.evaluate(obs_t[b], act_t[b])
            ratio = torch.exp(newlogp - oldlogp[b])
            l1 = ratio * adv_t[b]
            l2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv_t[b]
            pol_loss = -torch.min(l1, l2).mean()
            val_loss = ((newval - ret_t[b]) ** 2).mean()
            ent_loss = -ent.mean()
            loss = pol_loss + vf_coef * val_loss - ent_coef * ent_loss
            opt.zero_grad()
            loss.backward()
            nn_utils.clip_grad_norm_(policy.parameters(), max_gnorm)
            opt.step()
            losses.append(float(loss))
            pols.append(float(pol_loss))
            vals.append(float(val_loss))
    return {"loss": float(np.mean(losses)), "pol": float(np.mean(pols)),
            "val": float(np.mean(vals))}


# ---------------------------------------------------------------------------
# training / eval
# ---------------------------------------------------------------------------
def build_cfg(args) -> MatchConfig:
    return MatchConfig(shaping=not args.no_shaping, timeout_s=args.timeout)


def train(args) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    policy = ActorCritic().to(device)
    policy.train()
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    cfg = build_cfg(args)
    envs = [NavalParallelEnv(cfg, record_replays=False)
            for _ in range(args.envs)]
    rng = np.random.default_rng(args.seed)
    obs_cache: Dict[int, dict] = {}
    for i, env in enumerate(envs):
        o, _ = env.reset(seed=int(rng.integers(0, 2**31)))
        obs_cache[i] = o

    ck = ROOT / "checkpoints" / f"naval_{args.tag}"
    ck.mkdir(parents=True, exist_ok=True)
    metrics_path = ck / "metrics.jsonl"
    t0 = time.time()
    for it in range(1, args.iters + 1):
        buf, stats = collect(policy, envs, obs_cache, rng, ticks=args.ticks,
                             gamma=args.gamma, lam=args.lam, device=device)
        obs, act, logp, _val, _rew, adv, ret = buf
        if len(obs) < args.mb * 2:
            print(f"iter {it}: only {len(obs)} transitions — skipping update")
            continue
        m = ppo_update(policy, opt, obs, act, logp, adv, ret,
                       args.epochs, args.mb, args.clip, args.ent_coef,
                       args.vf_coef, args.max_gnorm, device)
        term0, term1 = stats["term_rew"]["ship_0"], stats["term_rew"]["ship_1"]
        mean_tr = (np.mean(term0) + np.mean(term1)) / 2 if term0 or term1 else 0.0
        mean_steps = float(np.mean(stats["steps"])) if stats["steps"] else float(args.ticks)
        row = {"iter": it, "n_trans": int(len(obs)), "loss": round(m["loss"], 4),
               "pol_loss": round(m["pol"], 4), "val_loss": round(m["val"], 4),
               "mean_term_rew": round(float(mean_tr), 2),
               "mean_ep_steps": round(mean_steps, 1),
               "wins": stats["wins"], "draws": stats["draws"],
               "reasons": stats["reasons"], "wall_s": round(time.time() - t0, 1)}
        print(f"iter {it:3d} | {len(obs):6d} trans | loss {m['loss']:+.3f} "
              f"(pol {m['pol']:+.3f} val {m['val']:+.3f}) | "
              f"term {row['mean_term_rew']:+.1f} | steps {row['mean_ep_steps']:.0f} | "
              f"wins {stats['wins']} draws {stats['draws']} "
              f"reasons {stats['reasons']} | {row['wall_s']}s", flush=True)
        with metrics_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if it % args.save_every == 0 or it == args.iters:
            torch.save({"policy": policy.state_dict(), "iter": it,
                        "args": vars(args), "metrics": row},
                       ck / f"iter_{it:03d}.pt")
            torch.save(policy.state_dict(), ck / "last.pt")
    print(f"checkpoints -> {ck}")


def load_policy(path: str) -> ActorCritic:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"checkpoint not found: {path}")
    blob = torch.load(p, map_location="cpu")
    policy = ActorCritic()
    policy.load_state_dict(blob["policy"] if isinstance(blob, dict)
                           and "policy" in blob else blob)
    policy.eval()
    return policy


def evaluate(args, policy: ActorCritic, opp_policy: Optional[ActorCritic]) -> None:
    device = torch.device(args.device)
    cfg = build_cfg(args)
    env = NavalParallelEnv(cfg, record_replays=True,
                           replays_dir=str(ROOT / "replays_eval"))
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    wins = losses = draws = 0
    reasons: Dict[str, int] = {}
    for i in range(args.matches):
        seed = int(rng.integers(0, 2**31))
        o, _ = env.reset(seed=seed)
        while env.agents:
            batch = torch.as_tensor(np.stack([o[a] for a in AGENTS]),
                                   dtype=torch.float32, device=device)
            a0 = policy.act(batch)[0][0].cpu().numpy()
            if opp_policy is not None:
                a1 = opp_policy.act(batch[1:2])[0][0].cpu().numpy()
            else:
                a1 = rng.integers(0, ACTION_SHAPE, size=len(ACTION_SHAPE),
                                  dtype=np.int64)
            o, _r, _t, _tr, info = env.step({"ship_0": a0, "ship_1": a1})
        winner = info["ship_0"]["winner"]
        reasons[info["ship_0"]["reason"]] = \
            reasons.get(info["ship_0"]["reason"], 0) + 1
        if winner == "ship_0":
            wins += 1
        elif winner == "ship_1":
            losses += 1
        else:
            draws += 1
        print(f"match {i + 1:2d}/{args.matches} seed={seed} winner={winner} "
              f"reason={info['ship_0']['reason']} -> {env.last_replay_path}")
    n = max(args.matches, 1)
    print(f"\nresult: {wins}W / {losses}L / {draws}D "
          f"({wins / n:.0%} win rate, "
          f"vs {'checkpoint' if opp_policy is not None else 'random'}) "
          f"| reasons {reasons}")


def main() -> None:
    ap = argparse.ArgumentParser(description="PPO mirror self-play trainer")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--envs", type=int, default=8, help="parallel matches")
    ap.add_argument("--ticks", type=int, default=1300,
                    help="sim ticks collected per iteration (>= max match length)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--mb", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-gnorm", type=float, default=0.5)
    ap.add_argument("--timeout", type=float, default=120.0,
                    help="match timeout (s) used during training")
    ap.add_argument("--no-shaping", action="store_true",
                    help="phase-out mode: pure terminal +/-50 rewards")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--eval", action="store_true", help="evaluate instead of train")
    ap.add_argument("--ckpt", default=None,
                    help="checkpoint under test (plays ship_0) for --eval")
    ap.add_argument("--opponent", choices=["random", "ckpt"], default="random")
    ap.add_argument("--opp-ckpt", default=None, help="opponent checkpoint")
    ap.add_argument("--matches", type=int, default=20, help="eval matches")
    args = ap.parse_args()

    if args.eval:
        if not args.ckpt:
            ap.error("--eval needs --ckpt")
        policy = load_policy(args.ckpt)
        opp = None
        if args.opponent == "ckpt":
            if not args.opp_ckpt:
                ap.error("--opponent ckpt needs --opp-ckpt")
            opp = load_policy(args.opp_ckpt)
        evaluate(args, policy, opp)
    else:
        train(args)


if __name__ == "__main__":
    main()
