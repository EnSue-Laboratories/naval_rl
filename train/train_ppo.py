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
import dataclasses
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
from naval.world import HOLD_ACTION
from naval.scripted import scripted_env

N_ACT = len(ACTION_SHAPE)
AGENT_IDS = ("ship_0", "ship_1")
DEVICE = "cpu"  # network is tiny; env stepping is the bottleneck
REWARD_SCALE = 0.1  # env rewards are multiplied by this for PPO (value targets ~±5)


def _mlp() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(OBS_DIM, 256), nn.Tanh(),
        nn.Linear(256, 256), nn.Tanh(),
        nn.LayerNorm(256),
    )


class ActorCritic(nn.Module):
    """Separate actor / critic MLPs + per-dim categorical heads (MultiDiscrete).

    The critic has its own trunk: with ±50 terminal rewards its value-loss
    gradients are orders of magnitude larger than the policy gradient and,
    through a shared trunk, drown it out (the policy stayed ~uniform).
    Returns are also scaled by REWARD_SCALE inside PPO for the same reason.
    """

    def __init__(self):
        super().__init__()
        self.trunk = _mlp()          # actor
        self.v_trunk = _mlp()        # critic
        self.policy_heads = nn.ModuleList(nn.Linear(256, n) for n in ACTION_SHAPE)
        self.value_head = nn.Linear(256, 1)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.v_trunk(obs)).squeeze(-1)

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


#: bias of a newly added launch head: start almost always on "hold" (p ~ 2 %)
NEW_HEAD_BIAS = (2.0, -2.0)


def adapt_state_dict(src: dict, dst: dict):
    """Make an older checkpoint's ``src`` state dict fit the current network
    ``dst`` (both plain ``{name: tensor}``). Returns (fitted dict, notes).

    * observation grew (new inputs appended at the end): first-layer weights
      are padded with zero columns, so the new inputs change nothing at first;
    * action vector grew (new dims appended, e.g. the torpedo launch): the
      missing ``policy_heads.<i>`` get zero weights and a bias that starts
      them on action 0 ("hold") — ``NEW_HEAD_BIAS`` for 2-way heads.
    Any other missing / unexpected key or shape mismatch raises ValueError.
    """
    import re
    out, notes = dict(src), []
    for k, v in src.items():
        if k not in dst:
            raise ValueError(f"checkpoint has unexpected key {k!r}")
        d = dst[k]
        if d.shape == v.shape:
            continue
        if (v.dim() == 2 and d.dim() == 2 and d.shape[0] == v.shape[0]
                and d.shape[1] > v.shape[1]):
            w = torch.zeros_like(d)
            w[:, :v.shape[1]] = v
            out[k] = w
            notes.append(f"padded {k} {tuple(v.shape)} -> {tuple(w.shape)}")
        elif (k.startswith("policy_heads.") and d.shape[0] > v.shape[0]
              and d.shape[1:] == v.shape[1:]):
            # a head gained options (e.g. missile launch 2 -> 5 salvo sizes):
            # keep the old rows; new options get zero weights and a bias one
            # below the old last option, so behaviour barely changes at first
            w = torch.zeros_like(d)
            w[:v.shape[0]] = v
            if v.dim() == 1:
                w[v.shape[0]:] = v[-1] - 1.0
            out[k] = w
            notes.append(f"grew head {k} {tuple(v.shape)} -> {tuple(w.shape)}")
        else:
            raise ValueError(f"shape mismatch for {k}: {tuple(v.shape)} vs {tuple(d.shape)}")
    head = re.compile(r"policy_heads\.(\d+)\.(weight|bias)$")
    old_heads = {int(m.group(1)) for k in src for m in [head.match(k)] if m}
    for k, d in dst.items():
        if k in out:
            continue
        m = head.match(k)
        if not m or not old_heads or int(m.group(1)) <= max(old_heads):
            raise ValueError(f"checkpoint is missing {k!r}")
        if m.group(2) == "weight":
            out[k] = torch.zeros_like(d)
        else:
            b = torch.full_like(d, -2.0)
            b[0] = 2.0
            if d.shape[0] > 2:   # keep P(hold) ~0.98 however many launch options
                import math as _m
                b[1:] = -2.0 - _m.log(d.shape[0] - 1)
            if d.shape[0] == len(NEW_HEAD_BIAS):
                b = torch.tensor(NEW_HEAD_BIAS, dtype=d.dtype)
            out[k] = b
            notes.append(f"new head {k[:-len('.bias')]} ({d.shape[0]} actions): "
                         f"zero weights, bias {[round(x, 2) for x in b.tolist()]} (hold)")
    return out, notes


def load_compatible(model: nn.Module, src: dict, verbose: bool = True):
    """``model.load_state_dict`` that accepts checkpoints from before the
    observation / action vector grew (see ``adapt_state_dict``)."""
    fitted, notes = adapt_state_dict(src, model.state_dict())
    model.load_state_dict(fitted)
    if verbose:
        for n in notes:
            print(f"--init: {n}")
    return notes


GAPS = None   # --gaps: per-match spawn gaps cycled by seed (e.g. 400 / 800)


def side_opts(reset_opts, seed):
    """Alternate spawn sides by seed parity: with ship_0 always in the west the
    policy only learned that side (as ship_1 in the east it circled in place).
    With ``--gaps`` the spawn gap also cycles through the given values."""
    opts = dict(reset_opts or {})
    opts["swap_sides"] = bool(seed % 2)
    if GAPS:
        opts["gap"] = GAPS[(seed // 2) % len(GAPS)]
    return opts


def torpedo_decided(event_log, winner) -> bool:
    """True if ``winner`` sank the enemy with a torpedo hit (the warhead
    itself or the magazine detonation it set off); fire / flooding sinks
    are credited to whatever caused them, not counted here."""
    return any(ev["type"] == "sink" and ev.get("by") == winner
               and ev.get("weapon") == "torpedo" for ev in event_log)


# ---------------------------------------------------------------------------
# rollout
# ---------------------------------------------------------------------------
def collect(envs, seed_base, policy, opponent, steps, gamma, lam, static_opp=False,
            reset_opts=None, random_envs=0, scripted_envs=0, exclude_opp=False,
            mix=None):
    """Roll out ``steps`` env-steps on each env.

    ship_0 is driven by ``policy``, ship_1 by the frozen ``opponent`` — or,
    with ``static_opp``, ship_1 is a target ship that never moves or fires
    (its transitions are then left out of the PPO batch).
    The first ``random_envs`` envs face a uniform-random ship_1, the next
    ``scripted_envs`` the scripted steam captain (both left out of the
    batch); ``exclude_opp`` also leaves out ship_1 of the remaining envs
    (a fixed ``--fixed-opp`` checkpoint, not the policy itself).
    ``mix`` (``--opp-mix``): one ``(reset_opts, opponent)`` per env, where
    the opponent is a fixed network or ``"random"``; overrides the above and
    ship_1 is never trained on.
    Returns (pooled PPO arrays, rollout stats).
    """
    n_envs = len(envs)
    env_opts = [m[0] for m in mix] if mix else [reset_opts] * n_envs
    obs_prev = {}
    ep_seed = np.zeros(n_envs, dtype=int)
    memos = [dict() for _ in range(n_envs)]     # scripted captains' memory
    for e, env in enumerate(envs):
        o, _ = env.reset(seed=seed_base + e, options=side_opts(env_opts[e], seed_base + e))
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
    by_opp = {}                          # opponent class -> [episodes, policy wins, draws]
    side_n = np.zeros(2, dtype=int)      # policy (ship_0) episodes started west / east
    side_win = np.zeros(2, dtype=int)
    shots = np.zeros(2, dtype=int)
    hits = np.zeros(2, dtype=int)
    torps = np.zeros(2, dtype=int)
    torp_hits = np.zeros(2, dtype=int)
    torp_wins = np.zeros(2, dtype=int)   # matches won with a torpedo in the final blow
    msls = np.zeros(2, dtype=int)
    msl_hits = np.zeros(2, dtype=int)
    kills = np.zeros(2, dtype=int)       # enemy missiles shot down by own interceptors

    for t in range(steps):
        obs0 = np.stack([obs_prev[e][0] for e in range(n_envs)])
        obs1 = np.stack([obs_prev[e][1] for e in range(n_envs)])
        tobs = torch.tensor(np.concatenate([obs0, obs1]), dtype=torch.float32,
                            device=DEVICE)
        with torch.no_grad():
            a0, lp0 = policy.sample(tobs[:n_envs])          # ship_0 (live)
            a1, lp1 = opponent.sample(tobs[n_envs:])       # ship_1 (frozen)
            vals = policy.value(tobs).cpu().numpy()
        a1 = a1.cpu().numpy()
        if static_opp:
            a1[:] = HOLD_ACTION
        for e in range(random_envs):     # these envs face a uniform-random opponent
            a1[e] = np.random.randint(0, ACTION_SHAPE)
        for e in range(random_envs, min(n_envs, random_envs + scripted_envs)):
            a1[e] = scripted_env(envs[e], AGENT_IDS[1], memos[e])
        if mix:
            groups = {}
            for e, (_, opp) in enumerate(mix):
                groups.setdefault(id(opp), (opp, []))[1].append(e)
            for opp, idx in groups.values():
                if opp == "scripted":                 # the steam captain
                    for e in idx:
                        a1[e] = scripted_env(envs[e], AGENT_IDS[1], memos[e])
                elif isinstance(opp, str):            # "random"
                    for e in idx:
                        a1[e] = np.random.randint(0, ACTION_SHAPE)
                else:
                    with torch.no_grad():
                        ax, _ = opp.sample(torch.tensor(obs1[idx], dtype=torch.float32))
                    a1[idx] = ax.cpu().numpy()
        actions = np.stack([a0.cpu().numpy(), a1], axis=1)  # (E,2,5)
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
                rew_buf[e, ai, t] = r[a] * REWARD_SCALE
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
                side = int(bool(env._mirror.get(AGENT_IDS[0])))   # 0 = west, 1 = east
                side_n[side] += 1
                side_win[side] += int(winner == AGENT_IDS[0])
                oc = env._classes.get(AGENT_IDS[1], "?")
                rec = by_opp.setdefault(oc, [0, 0, 0])
                rec[0] += 1
                rec[1] += int(winner == AGENT_IDS[0])
                rec[2] += int(winner is None)
                for ev in env._world.event_log:
                    if ev["type"] == "fire":
                        shots[AGENT_IDS.index(ev["agent"])] += 1
                    elif ev["type"] == "hit":
                        hits[AGENT_IDS.index(ev["by"])] += 1
                    elif ev["type"] == "torpedo_launch":
                        torps[AGENT_IDS.index(ev["agent"])] += 1
                    elif ev["type"] == "torpedo_hit":
                        torp_hits[AGENT_IDS.index(ev["agent"])] += 1
                    elif ev["type"] == "missile_launch":
                        msls[AGENT_IDS.index(ev["agent"])] += 1
                    elif ev["type"] == "missile_hit":
                        msl_hits[AGENT_IDS.index(ev["agent"])] += 1
                    elif ev["type"] == "intercept_kill":
                        kills[AGENT_IDS.index(ev["agent"])] += 1
                if winner in AGENT_IDS and torpedo_decided(env._world.event_log, winner):
                    torp_wins[AGENT_IDS.index(winner)] += 1
                s_ = seed_base + e + ep_seed[e] + 1
                o, _ = env.reset(seed=s_, options=side_opts(env_opts[e], s_))
                memos[e] = {}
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
    # transitions that train the policy: ship_0 everywhere; ship_1 only where
    # it was played by the (frozen copy of the) policy itself
    sel = np.zeros((n_envs, 2), dtype=bool)
    sel[:, 0] = True
    if not static_opp and not exclude_opp and not mix:
        sel[random_envs + scripted_envs:, 1] = True
    adv = adv[sel]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    pool = {
        "obs": obs_buf[sel].reshape(-1, OBS_DIM),
        "act": act_buf[sel].reshape(-1, N_ACT),
        "lp": lp_buf[sel].reshape(-1),
        "adv": adv.reshape(-1),
        "ret": ret[sel].reshape(-1),
    }

    pol_eps = [x for e in range(n_envs) for x in ep_rew_list[e][0]]
    opp_eps = [x for e in range(n_envs) for x in ep_rew_list[e][1]]
    stats = {
        "episodes": int(ep_count.sum()),
        "mean_ep_reward_policy": float(np.mean(pol_eps)) if pol_eps else 0.0,
        "mean_ep_reward_opp": float(np.mean(opp_eps)) if opp_eps else 0.0,
        "policy_win_rate": float(ep_win[:, 0].sum()) / max(1, int(ep_count[:, 0].sum())),
        "opp_win_rate": float(ep_win[:, 1].sum()) / max(1, int(ep_count[:, 1].sum())),
        # direction balance: policy win rate by starting side (west = left)
        "policy_win_rate_west": float(side_win[0]) / max(1, int(side_n[0])),
        "policy_win_rate_east": float(side_win[1]) / max(1, int(side_n[1])),
        "win_by_opp": {k: round(v[1] / max(1, v[0]), 3) for k, v in sorted(by_opp.items())},
        "draw_by_opp": {k: round(v[2] / max(1, v[0]), 3) for k, v in sorted(by_opp.items())},
        "episodes_west": int(side_n[0]),
        "episodes_east": int(side_n[1]),
        "shots_per_ep_policy": float(shots[0]) / max(1, int(ep_count[:, 0].sum())),
        "hits_per_ep_policy": float(hits[0]) / max(1, int(ep_count[:, 0].sum())),
        "torps_per_ep_policy": float(torps[0]) / max(1, int(ep_count[:, 0].sum())),
        "torp_hits_per_ep_policy": float(torp_hits[0]) / max(1, int(ep_count[:, 0].sum())),
        "torp_wins_policy": int(torp_wins[0]),
        "missiles_per_ep_policy": float(msls[0]) / max(1, int(ep_count[:, 0].sum())),
        "missile_hits_per_ep_policy": float(msl_hits[0]) / max(1, int(ep_count[:, 0].sum())),
        "intercepts_per_ep_policy": float(kills[0]) / max(1, int(ep_count[:, 0].sum())),
        "mean_ep_len": float(ep_len[:, 0].mean()) if ep_count[:, 0].sum() else float(steps),
    }
    return pool, stats


# ---------------------------------------------------------------------------
# evaluation vs uniform-random policy
# ---------------------------------------------------------------------------
def evaluate_vs_random(policy, cfg, n_matches, seed_base, static=False, reset_opts=None):
    """Win rate vs the uniform-random policy (or, with ``static``, vs a
    target ship that never moves or fires)."""
    policy.eval()
    wins, ep_rews = 0, []
    for i in range(n_matches):
        seed = seed_base + i
        env = NavalParallelEnv(cfg, record_replays=False)
        env.reset(seed=seed, options=side_opts(reset_opts, seed))
        rng = np.random.default_rng(seed ^ 0x9E3779B9)
        total = 0.0
        while env.agents:
            obs = {a: env._obs_cache[a] for a in AGENT_IDS}
            tobs = torch.tensor(np.stack([obs[a] for a in AGENT_IDS]),
                                dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                a0, _ = policy.sample(tobs[:1])
            a1 = (np.array(HOLD_ACTION, dtype=np.int64) if static
                  else rng.integers(0, ACTION_SHAPE, size=N_ACT, dtype=np.int64))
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
    ap.add_argument("--steps-per-env", type=int, default=600,
                    help="decisions per env per iteration; should exceed one match "
                         "(timeout ticks / action repeat) so rollouts contain "
                         "complete episodes")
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
    ap.add_argument("--spawn-margin", type=float, default=None,
                    help="fixed spawn margin (gap = map_size - 2*margin); "
                         "default: the config value (100 -> gap 800)")
    ap.add_argument("--curriculum", default=None, metavar="M1,M2,...",
                    help="spawn-margin stages, closest first, e.g. "
                         "'380,330,280,230,180,140,100'. Training moves to the "
                         "next stage once the vs-random win rate at the current "
                         "stage reaches --advance-at")
    ap.add_argument("--action-repeat", type=int, default=5,
                    help="ticks per decision (5 = 2 decisions/s); fewer, coarser "
                         "decisions make credit assignment much easier")
    ap.add_argument("--win-reward", type=float, default=10.0,
                    help="terminal ± reward. Keep it small while shaping is on: a big "
                         "win/lose reward decided by one lucky hit is pure noise that "
                         "drowns the aiming signal. Raise it (e.g. 50) with --no-shaping")
    ap.add_argument("--random-opp", type=float, default=0.5,
                    help="fraction of envs whose opponent plays uniformly at random "
                         "instead of self-play. Pure self-play on the full map drifts "
                         "into both ships avoiding each other; a share of random "
                         "opponents keeps the policy hunting. 0 = pure self-play")
    ap.add_argument("--draw-penalty", type=float, default=5.0,
                    help="both sides lose this on a timeout draw. Without it, self-play "
                         "on the full map settles into both ships avoiding each other "
                         "(every match a draw); 0 disables")
    ap.add_argument("--no-part-damage", action="store_true",
                    help="turn off engine/rudder/turret/radar/flooding damage")
    ap.add_argument("--blind-fire-penalty", type=float, default=0.5,
                    help="penalty per salvo (and per torpedo) fired while no enemy is "
                         "in sight (radar / visual / satellite): teaches the policy "
                         "to hold fire until it finds the enemy. 0 disables")
    ap.add_argument("--torpedo-cost", type=float, default=0.3,
                    help="shaping: cost per torpedo launched (discourages spamming); "
                         "0 disables")
    ap.add_argument("--missile-cost", type=float, default=0.5,
                    help="shaping: cost per missile launched (discourages spamming); "
                         "0 disables")
    ap.add_argument("--aim-reward", type=float, default=0.02,
                    help="per-tick aiming shaping at the start (0 to disable); "
                         "ignored with --no-shaping")
    ap.add_argument("--aim-anneal-iters", type=int, default=150,
                    help="linearly fade the aim reward to 0 over this many iterations "
                         "(0 = never fade). Left on, the policy farms it: it keeps the "
                         "turret on the enemy and stops caring whether shells land")
    ap.add_argument("--hit-reward", type=float, default=0.2,
                    help="reward per damage point dealt (minus per point taken); "
                         "0.2 = +6 per 30-damage hit, the signal that has to win "
                         "once the aim reward is gone")
    ap.add_argument("--approach-reward", type=float, default=1.0,
                    help="potential-based reward per 100 px of closing in while the "
                         "enemy is farther than engage distance (searching); 0 disables")
    ap.add_argument("--static-until", type=float, default=0.7,
                    help="target-practice phase: start against a target ship that "
                         "never moves or fires (at the first curriculum distance) and "
                         "switch to self-play once the policy sinks it at this rate. "
                         "0 = skip the phase")
    ap.add_argument("--static-max-iters", type=int, default=300,
                    help="leave the target-practice phase after this many iterations "
                         "even if --static-until was not reached")
    ap.add_argument("--advance-at", type=float, default=0.3,
                    help="vs-random win rate needed to leave a curriculum stage")
    ap.add_argument("--min-stage-iters", type=int, default=5,
                    help="minimum iterations spent in each curriculum stage")
    ap.add_argument("--loadout", default=None,
                    help="train one ship: fix ship_0's loadout to a preset (e.g. "
                         "'goz') or 'armor=40,speed=10,turret=10,range=30,reload=10'; "
                         "the opponent stays random. Default: random every match")
    ap.add_argument("--ship-class", default="patrol",
                    help="ship_0's class (naval/ships.py: patrol, supply, cruiser, battleship)")
    ap.add_argument("--opp-class", default=None,
                    help="ship_1's class (self-play, random and target opponents); "
                         "default: same as --ship-class (mirror match)")
    ap.add_argument("--engage-dist", type=float, default=None,
                    help="approach shaping is flat inside this distance; default: "
                         "300 px, or 150 px for classes without radar (they must "
                         "close to the 200 px visual range to see anything)")
    ap.add_argument("--fixed-opp", default=None, metavar="CKPT",
                    help="ship_1 is this fixed checkpoint instead of lagged self-play "
                         "(its transitions are not trained on; use with --opp-class)")
    ap.add_argument("--scripted-opp", type=float, default=0.0,
                    help="fraction of envs where ship_1 is the scripted steam captain "
                         "(naval/scripted.py; use with --opp-class steam)")
    ap.add_argument("--opp-mix", default=None, metavar="SPEC",
                    help="mixed fixed opponents, one group per comma: "
                         "'class[@loadout]=CKPT|random:N_ENVS', e.g. 'battleship="
                         "models/battleship4.pt:6,cruiser=models/cruiser6.pt:6,"
                         "patrol@goz=models/goz3.pt:4,steam=scripted:2' (scripted = the steam "
                         "captain; N_ENVS must add up to --n-envs; "
                         "ship_1 is never trained on)")
    ap.add_argument("--shaping-norm", choices=("raw", "hp"), default="raw",
                    help="damage shaping: 'raw' = --hit-reward per HP (old); 'hp' = "
                         "--shaping-hp-scale x fraction of max HP dealt / taken")
    ap.add_argument("--shaping-hp-scale", type=float, default=10.0)
    ap.add_argument("--gaps", default=None,
                    help="comma list of spawn gaps cycled per match, e.g. '400,800'")
    ap.add_argument("--search-reward", type=float, default=0.0,
                    help="shaping: + per new map cell entered while no enemy is in sight")
    ap.add_argument("--idle-penalty", type=float, default=0.0,
                    help="shaping: - per tick nearly stopped while no enemy is in sight")
    ap.add_argument("--sub-start-surfaced", action="store_true",
                    help="v1 scenario: submarines start the match surfaced "
                         "(default: they start submerged)")
    ap.add_argument("--init", default=None, metavar="CKPT",
                    help="start from this checkpoint's weights (fine-tune), e.g. a "
                         "general model before training a --loadout specialist")
    args = ap.parse_args()
    global GAPS
    GAPS = [float(x) for x in args.gaps.split(",")] if args.gaps else None
    from naval.ships import get_class
    ship_cls = get_class(args.ship_class)
    opp_cls = get_class(args.opp_class or args.ship_class)
    args.ship_class, args.opp_class = ship_cls.name, opp_cls.name
    reset_opts = None
    if args.loadout:
        if not ship_cls.uses_loadout:
            ap.error(f"--loadout only applies to the patrol class, not {ship_cls.name!r}")
        from naval.loadout import parse_loadout
        lo_name, lo_pts = parse_loadout(args.loadout)
        reset_opts = {"loadouts": {"ship_0": lo_pts},
                      "names": {"ship_0": lo_name} if lo_name else {}}
    if ship_cls.name != "patrol" or opp_cls.name != "patrol":
        reset_opts = dict(reset_opts or {})
        reset_opts["classes"] = {"ship_0": ship_cls.name, "ship_1": opp_cls.name}
    if args.curriculum and args.spawn_margin is not None:
        ap.error("use either --curriculum or --spawn-margin, not both")

    base_cfg = MatchConfig(shaping=not args.no_shaping,
                           timeout_s=args.timeout,
                           action_repeat=args.action_repeat,
                           reward_win=args.win_reward,
                           reward_lose=-args.win_reward,
                           aim_reward=args.aim_reward,
                           blind_fire_penalty=args.blind_fire_penalty,
                           torpedo_cost=args.torpedo_cost,
                           missile_cost=args.missile_cost,
                           draw_penalty=args.draw_penalty,
                           part_damage=not args.no_part_damage,
                           hit_reward_per_damage=args.hit_reward,
                           shaping_norm=args.shaping_norm,
                           shaping_hp_scale=args.shaping_hp_scale,
                           search_reward=args.search_reward,
                           idle_penalty=args.idle_penalty,
                           sub_start_submerged=not args.sub_start_surfaced,
                           approach_reward=args.approach_reward,
                           engage_dist=(args.engage_dist if args.engage_dist is not None
                                        else MatchConfig.engage_dist if ship_cls.has_radar
                                        else 0.75 * MatchConfig.visual_range),
                           islands=((500.0, 500.0, 90.0),) if args.islands else ())
    if args.curriculum:
        stages = [float(x) for x in args.curriculum.split(",") if x.strip()]
    elif args.spawn_margin is not None:
        stages = [args.spawn_margin]
    else:
        stages = [base_cfg.spawn_margin]
    full_cfg = base_cfg   # the real game, always evaluated for reference
    stage = 0
    stage_start = 1

    def aim_at(it: int) -> float:
        if args.aim_anneal_iters <= 0:
            return args.aim_reward
        return args.aim_reward * max(0.0, 1.0 - (it - 1) / args.aim_anneal_iters)

    def stage_cfg(i: int, it: int = 1) -> MatchConfig:
        return dataclasses.replace(base_cfg, spawn_margin=stages[i],
                                   aim_reward=aim_at(it))

    cfg = stage_cfg(stage)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    policy = ActorCritic()
    if args.init:
        # observation / action vector may have grown since that checkpoint:
        # pad new inputs with zero weights, start new action heads on "hold"
        src = torch.load(args.init, map_location="cpu", weights_only=True)["policy"]
        load_compatible(policy, src)
    opponent = ActorCritic()
    opponent.load_state_dict(policy.state_dict())
    if args.fixed_opp:
        # a fixed checkpoint drives ship_1 (e.g. a battleship model while
        # training the steam class); it never learns and is never refreshed
        load_compatible(opponent, torch.load(args.fixed_opp, map_location="cpu",
                                             weights_only=True)["policy"])
    opponent.eval()
    for m in (policy, opponent):
        m.to(DEVICE)

    mix = None
    if args.opp_mix:
        mix, nets = [], {}
        for part in args.opp_mix.split(","):
            spec, n = part.rsplit(":", 1)
            cls_lo, src = spec.split("=", 1)
            cls_name, _, lo = cls_lo.partition("@")
            opts = dict(reset_opts or {})
            opts["classes"] = {"ship_0": ship_cls.name, "ship_1": get_class(cls_name).name}
            if lo:
                from naval.loadout import parse_loadout
                opts["loadouts"] = {"ship_1": parse_loadout(lo)[1]}
            if src in ("random", "scripted"):     # scripted = steam captain (naval/scripted.py)
                opp_e = src
            else:
                if src not in nets:
                    net = ActorCritic()
                    load_compatible(net, torch.load(src, map_location="cpu",
                                                    weights_only=True)["policy"])
                    net.eval()
                    nets[src] = net
                opp_e = nets[src]
            mix += [(opts, opp_e)] * int(n)
        if len(mix) != args.n_envs:
            ap.error(f"--opp-mix covers {len(mix)} envs, --n-envs is {args.n_envs}")
        reset_opts = mix[0][0]          # evaluation vs random uses the first class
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

    def gap(c: MatchConfig) -> float:
        return c.map_size - 2.0 * c.spawn_margin

    log({"iter": 0, "event": "start", "args": vars(args),
         "match": {"shaping": cfg.shaping, "islands": bool(cfg.islands)},
         "stages": stages, "stage": stage, "spawn_gap": gap(cfg)})

    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    static_phase = args.static_until > 0

    for it in range(1, args.iters + 1):
        t0 = time.time()
        if args.aim_anneal_iters > 0 and it <= args.aim_anneal_iters + 1:
            cfg = stage_cfg(stage, it)
            for env in envs:
                env.cfg = cfg   # takes effect at the next reset
        pool, rstats = collect(envs, seed_base, policy, opponent,
                               args.steps_per_env, args.gamma, args.lam,
                               static_opp=static_phase, reset_opts=reset_opts,
                               random_envs=int(round(args.random_opp * args.n_envs)),
                               scripted_envs=int(round(args.scripted_opp * args.n_envs)),
                               exclude_opp=bool(args.fixed_opp), mix=mix)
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

        if it % args.lag == 0 and not args.fixed_opp:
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
        entry["phase"] = "target" if static_phase else "selfplay"
        entry["stage"] = stage
        entry["aim_reward"] = round(cfg.aim_reward, 5)
        entry["spawn_gap"] = gap(cfg)
        if static_phase and it % args.eval_every == 0:
            wr, mep = evaluate_vs_random(policy, cfg, args.eval_matches, 90_000, static=True,
                                         reset_opts=reset_opts)
            entry["vs_target_win_rate"] = wr
            entry["vs_target_mean_ep_reward"] = mep
            if wr >= args.static_until or it >= args.static_max_iters:
                static_phase = False
                opponent.load_state_dict(policy.state_dict())
                entry["event"] = "targets_done"
        elif it % args.eval_every == 0:
            wr, mep = evaluate_vs_random(policy, cfg, args.eval_matches, 90_000,
                                         reset_opts=reset_opts)
            entry["vs_random_win_rate"] = wr
            entry["vs_random_mean_ep_reward"] = mep
            if len(stages) > 1 and cfg.spawn_margin != full_cfg.spawn_margin:
                fwr, _ = evaluate_vs_random(policy, full_cfg, args.eval_matches, 90_000,
                                            reset_opts=reset_opts)
                entry["vs_random_win_rate_full_game"] = fwr
            if (stage + 1 < len(stages) and wr >= args.advance_at
                    and it - stage_start + 1 >= args.min_stage_iters):
                stage += 1
                stage_start = it + 1
                cfg = stage_cfg(stage, it + 1)
                for env in envs:
                    env.cfg = cfg   # takes effect at the next reset
                entry["event"] = "advance"
                entry["next_stage"] = stage
                entry["next_spawn_gap"] = gap(cfg)
        if it % args.save_every == 0:
            torch.save({"policy": policy.state_dict(), "iter": it,
                        "args": vars(args),
                        "cfg": {"shaping": cfg.shaping,
                                "islands": bool(cfg.islands),
                                "spawn_margin": cfg.spawn_margin,
                                "action_repeat": cfg.action_repeat,
                                "stage": stage, "loadout": args.loadout,
                                "ship_class": args.ship_class,
                                "opp_class": args.opp_class}},
                       ckpt_dir / f"iter_{it:04d}.pt")
        log(entry)

    torch.save({"policy": policy.state_dict(), "iter": args.iters,
                "args": vars(args),
                "cfg": {"shaping": cfg.shaping, "islands": bool(cfg.islands),
                        "spawn_margin": cfg.spawn_margin,
                        "action_repeat": cfg.action_repeat, "stage": stage,
                        "loadout": args.loadout, "ship_class": args.ship_class,
                        "opp_class": args.opp_class}},
               ckpt_dir / "final.pt")
    log({"iter": args.iters, "event": "done",
         "checkpoint": str(ckpt_dir / "final.pt")})
    print(f"\nfinal checkpoint: {ckpt_dir / 'final.pt'}")
    print(f"eval: .venv/bin/python scripts/eval_policy.py "
          f"--ckpt {ckpt_dir / 'final.pt'} --against random --matches 32")


if __name__ == "__main__":
    main()
