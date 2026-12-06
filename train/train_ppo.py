#!/usr/bin/env python3
"""PPO self-play for naval combat (CleanRL-style, single file, torch only).

Design
------
One shared policy network plays both agents of the 1v1 match:

* ``ship_0``: actions sampled live by ``policy``
* ``ship_1``: actions sampled by ``opponent`` — a frozen copy refreshed
  every ``--lag`` iterations from ``policy`` (lagged self-play; it starts
  at the same random initialization)

Both agents' transitions (obs, action, old-logprob, reward, done, value)
are stored per agent-trajectory and used together to update ``policy``
with PPO (clipped surrogate + GAE). Rewards are shaped per-hit by default
(``MatchConfig.shaping=True``); use ``--no-shaping`` for the pure
win/lose regime (and consider ``--gamma 0.999`` there, since a ±50
terminal reward near the end of a 1200-step episode is ~0 under gamma 0.99).

Progress signal: every ``--eval-every`` iterations the policy plays
``--eval-matches`` matches against the *uniform random* policy
(fixed eval seeds) and the win rate is logged.

Usage (from project root):
    .venv/bin/python train/train_ppo.py --iters 40
    .venv/bin/python train/train_ppo.py --iters 100 --no-shaping --gamma 0.999 --name ppo-clean
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naval.config import MatchConfig
from naval.env import ACTION_SHAPE, OBS_DIM, NavalParallelEnv

N_ACT = len(ACTION_SHAPE)
AGENT_IDS = ("ship_0", "ship_1")
DEVICE = "cpu"  # network is tiny; env stepping is the bottleneck


class ActorCritic(nn.Module):
    """MLP trunk + per-dim categorical heads (MultiDiscrete) + value head."""

    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(OBS_DIM, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
            nn.LayerNorm(256),
        )
        self.policy_heads = nn.ModuleList(nn.Linear(256, n) for n in ACTION_SHAPE)
        self.value_head = nn.Linear(256, 1)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.trunk(obs)).squeeze(-1)

    def log_prob(self, obs: torch.Tensor, actions: torch.Tensor):
        """actions (B, N_ACT) long -> (logprob (B,), entropy (B,))."""
        h = self.trunk(obs)
        logprob, entropy = 0.0, 0.0
        for i, head in enumerate(self.policy_heads):
            d = torch.distributions.Categorical(logits=head(h))
            logprob = logprob + d.log_prob(actions[:, i])
            entropy = entropy + d.entropy()
        return logprob, entropy

    def sample(self, obs: torch.Tensor):
        h = self.trunk(obs)
        a_list, lp_list = [], []
        for i, head in enumerate(self.policy_heads):
            d = torch.distributions.Categorical(logits=head(h))
            a = d.sample()
            a_list.append(a)
            lp_list.append(d.log_prob(a))
        return torch.stack(a_list, 1), torch.stack(lp_list, 0).sum(0)


# ---------------------------------------------------------------------------
# rollout
# ---------------------------------------------------------------------------
def collect(envs, seed_base, policy, opponent, steps, gamma, lam):
    """Roll out ``steps`` env-steps on each env.

    ship_0 is driven by ``policy``, ship_1 by the frozen ``opponent``.
    Returns (pooled PPO arrays, rollout stats).
    """
    n_envs = len(envs)
    obs_prev = {}
    ep_seed = np.zeros(n_envs, dtype=int)
    for e, env in enumerate(envs):
        o, _ = env.reset(seed=seed_base + e)
        obs_prev[e] = np.stack([o[a] for a in AGENT_IDS]).astype(np.float32)

    obs_buf = np.zeros((n_envs, 2, steps, OBS_DIM), dtype=np.float32)
    act_buf = np.zeros((n_envs, 2, steps, N_ACT), dtype=np.int64)
    lp_buf = np.zeros((n_envs, 2, steps), dtype=np.float32)
    rew_buf = np.zeros((n_envs, 2, steps), dtype=np.float32)
    done_buf = np.zeros((n_envs, 2, steps), dtype=np.float32)
    val_buf = np.zeros((n_envs, 2, steps), dtype=np.float32)
    ep_acc = np.zeros((n_envs, 2))
    ep_rew_list = [[[] for _ in range(2)] for _ in range(n_envs)]
    ep_len = np.zeros((n_envs, 2))
    ep_win = np.zeros((n_envs, 2), dtype=int)
    ep_count = np.zeros((n_envs, 2), dtype=int)

    for t in range(steps):
        obs0 = np.stack([obs_prev[e][0] for e in range(n_envs)])
        obs1 = np.stack([obs_prev[e][1] for e in range(n_envs)])
        tobs = torch.tensor(np.concatenate([obs0, obs1]), dtype=torch.float32,
                            device=DEVICE)
        with torch.no_grad():
            a0, lp0 = policy.sample(tobs[:n_envs])          # ship_0 (live)
            a1, lp1 = opponent.sample(tobs[n_envs:])       # ship_1 (frozen)
            vals = policy.value(tobs).cpu().numpy()
        actions = np.stack([a0.cpu().numpy(), a1.cpu().numpy()], axis=1)  # (E,2,5)
        for e, env in enumerate(envs):
            obs_buf[e, 0, t] = obs0[e]
            obs_buf[e, 1, t] = obs1[e]
            act_buf[e, 0, t] = actions[e, 0]
            act_buf[e, 1, t] = actions[e, 1]
            lp_buf[e, 0, t] = lp0[e].item()
            lp_buf[e, 1, t] = lp1[e].item()
            val_buf[e, 0, t] = vals[e]
            val_buf[e, 1, t] = vals[n_envs + e]
            o, r, term, _, info = env.step(
                {AGENT_IDS[0]: actions[e, 0], AGENT_IDS[1]: actions[e, 1]}
            )
            for ai, a in enumerate(AGENT_IDS):
                rew_buf[e, ai, t] = r[a]
                done_buf[e, ai, t] = bool(term[a])
                ep_acc[e, ai] += r[a]
            if bool(term[AGENT_IDS[0]]):
                winner = info[AGENT_IDS[0]].get("winner")
                for ai, a in enumerate(AGENT_IDS):
                    ep_rew_list[e][ai].append(ep_acc[e, ai])
                    ep_acc[e, ai] = 0.0
                    ep_len[e, ai] += env._step_count
                    ep_count[e, ai] += 1
                    ep_win[e, ai] += int(winner == a)
                o, _ = env.reset(seed=seed_base + e + ep_seed[e] + 1)
                ep_seed[e] += 1
            obs_prev[e] = np.stack([o[a] for a in AGENT_IDS]).astype(np.float32)

    # bootstrap value for the last decision obs (0 where the last step ended)
    last0 = np.stack([obs_prev[e][0] for e in range(n_envs)])
    last1 = np.stack([obs_prev[e][1] for e in range(n_envs)])
    with torch.no_grad():
        last_vals = policy.value(
            torch.tensor(np.concatenate([last0, last1]), dtype=torch.float32,
                         device=DEVICE)
        ).cpu().numpy()

    # GAE per (env, agent) trajectory
    adv = np.zeros_like(rew_buf)
    ret = np.zeros_like(rew_buf)
    for e in range(n_envs):
        for ai in range(2):
            r, v, d = rew_buf[e, ai], val_buf[e, ai], done_buf[e, ai]
            last_v = 0.0 if d[-1] else (last_vals[e] if ai == 0 else last_vals[n_envs + e])
            running = 0.0
            for t2 in range(steps - 1, -1, -1):
                if d[t2]:
                    running = r[t2] - v[t2]
                else:
                    nv = v[t2 + 1] if t2 + 1 < steps else last_v
                    running = (r[t2] + gamma * nv - v[t2]
                               + gamma * lam * running)
                adv[e, ai, t2] = running
                ret[e, ai, t2] = running + v[t2]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    pool = {
        "obs": obs_buf.reshape(-1, OBS_DIM),
        "act": act_buf.reshape(-1, N_ACT),
        "lp": lp_buf.reshape(-1),
        "adv": adv.reshape(-1),
        "ret": ret.reshape(-1),
    }

    pol_eps = [x for e in range(n_envs) for x in ep_rew_list[e][0]]
    opp_eps = [x for e in range(n_envs) for x in ep_rew_list[e][1]]
    stats = {
        "episodes": int(ep_count.sum()),
        "mean_ep_reward_policy": float(np.mean(pol_eps)) if pol_eps else 0.0,
        "mean_ep_reward_opp": float(np.mean(opp_eps)) if opp_eps else 0.0,
        "policy_win_rate": float(ep_win[:, 0].sum()) / max(1, int(ep_count[:, 0].sum())),
        "opp_win_rate": float(ep_win[:, 1].sum()) / max(1, int(ep_count[:, 1].sum())),
        "mean_ep_len": float(ep_len[:, 0].mean()) if ep_count[:, 0].sum() else float(steps),
    }
    return pool, stats


# ---------------------------------------------------------------------------
# evaluation vs uniform-random policy
# ---------------------------------------------------------------------------
def evaluate_vs_random(policy, cfg, n_matches, seed_base):
    policy.eval()
    wins, ep_rews = 0, []
    for i in range(n_matches):
        seed = seed_base + i
        env = NavalParallelEnv(cfg, record_replays=False)
        env.reset(seed=seed)
        rng = np.random.default_rng(seed ^ 0x9E3779B9)
        total = 0.0
        while env.agents:
            obs = {a: env._obs_cache[a] for a in AGENT_IDS}
            tobs = torch.tensor(np.stack([obs[a] for a in AGENT_IDS]),
                                dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                a0, _ = policy.sample(tobs[:1])
            a1 = rng.integers(0, ACTION_SHAPE, size=N_ACT, dtype=np.int64)
            _, r, _, _, info = env.step({AGENT_IDS[0]: a0.cpu().numpy()[0],
                                         AGENT_IDS[1]: a1})
            total += r[AGENT_IDS[0]]
            if not env.agents:
                wins += int(info[AGENT_IDS[0]].get("winner") == AGENT_IDS[0])
        ep_rews.append(total)
    policy.train()
    return wins / max(1, n_matches), float(np.mean(ep_rews))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="PPO self-play for naval combat")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--steps-per-env", type=int, default=1024,
                    help="should exceed the match timeout (in ticks) so every "
                         "rollout contains complete episodes")
    ap.add_argument("--timeout", type=float, default=120.0,
                    help="match clock in seconds (episode horizon)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=512)
    ap.add_argument("--entropy-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--lag", type=int, default=1,
                    help="refresh opponent from policy every N iterations")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-matches", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--no-shaping", action="store_true",
                    help="pure terminal ±50 rewards (phase-out regime)")
    ap.add_argument("--islands", action="store_true")
    ap.add_argument("--name", default="ppo")
    args = ap.parse_args()

    cfg = MatchConfig(shaping=not args.no_shaping,
                      timeout_s=args.timeout,
                      islands=((500.0, 500.0, 90.0),) if args.islands else ())
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    policy = ActorCritic()
    opponent = ActorCritic()
    opponent.load_state_dict(policy.state_dict())
    opponent.eval()
    for m in (policy, opponent):
        m.to(DEVICE)

    envs = [NavalParallelEnv(cfg, record_replays=False) for _ in range(args.n_envs)]
    seed_base = args.seed + 10_000

    ckpt_dir = ROOT / "train" / "checkpoints" / args.name
    log_path = ROOT / "train" / "logs" / f"{args.name}.jsonl"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(entry: dict):
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        print(json.dumps(entry), flush=True)

    log({"iter": 0, "event": "start", "args": vars(args),
         "match": {"shaping": cfg.shaping, "islands": bool(cfg.islands)}})

    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)

    for it in range(1, args.iters + 1):
        t0 = time.time()
        pool, rstats = collect(envs, seed_base, policy, opponent,
                               args.steps_per_env, args.gamma, args.lam)
        seed_base += args.n_envs * 1000

        obs_t = torch.tensor(pool["obs"], dtype=torch.float32)
        act_t = torch.tensor(pool["act"], dtype=torch.long)
        lp_t = torch.tensor(pool["lp"], dtype=torch.float32)
        adv_t = torch.tensor(pool["adv"], dtype=torch.float32)
        ret_t = torch.tensor(pool["ret"], dtype=torch.float32)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        n = len(pool["obs"])
        kl, pol_losses, val_losses, ratios = [], [], [], []
        for _ in range(args.epochs):
            idx = torch.randperm(n)
            for s in range(0, n, args.minibatch):
                mb = idx[s:s + args.minibatch]
                lp, ent = policy.log_prob(obs_t[mb], act_t[mb])
                ratio = torch.exp(lp - lp_t[mb])
                surr1 = ratio * adv_t[mb]
                surr2 = torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv_t[mb]
                pol = -torch.min(surr1, surr2).mean()
                v = policy.value(obs_t[mb])
                vloss = F.mse_loss(v, ret_t[mb])
                loss = pol + args.vf_coef * vloss - args.entropy_coef * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()
                kl.append(F.kl_div(lp, lp_t[mb], reduction="mean", log_target=True).item())
                pol_losses.append(pol.item())
                val_losses.append(vloss.item())
                ratios.append(ratio.mean().item())

        if it % args.lag == 0:
            opponent.load_state_dict(policy.state_dict())
            opponent.eval()

        entry = {
            "iter": it,
            "time_s": round(time.time() - t0, 2),
            "kl": float(np.mean(kl)),
            "pol_loss": float(np.mean(pol_losses)),
            "val_loss": float(np.mean(val_losses)),
            "ratio_mean": float(np.mean(ratios)),
            **{k: v for k, v in rstats.items()},
        }
        if it % args.eval_every == 0:
            wr, mep = evaluate_vs_random(policy, cfg, args.eval_matches, 90_000)
            entry["vs_random_win_rate"] = wr
            entry["vs_random_mean_ep_reward"] = mep
        if it % args.save_every == 0:
            torch.save({"policy": policy.state_dict(), "iter": it,
                        "args": vars(args),
                        "cfg": {"shaping": cfg.shaping,
                                "islands": bool(cfg.islands)}},
                       ckpt_dir / f"iter_{it:04d}.pt")
        log(entry)

    torch.save({"policy": policy.state_dict(), "iter": args.iters,
                "args": vars(args),
                "cfg": {"shaping": cfg.shaping, "islands": bool(cfg.islands)}},
               ckpt_dir / "final.pt")
    log({"iter": args.iters, "event": "done",
         "checkpoint": str(ckpt_dir / "final.pt")})
    print(f"\nfinal checkpoint: {ckpt_dir / 'final.pt'}")
    print(f"eval: .venv/bin/python scripts/eval_policy.py "
          f"--ckpt {ckpt_dir / 'final.pt'} --against random --matches 32")


if __name__ == "__main__":
    main()
