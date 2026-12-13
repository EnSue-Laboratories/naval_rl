#!/usr/bin/env python
"""Fleet-aware multi-agent PPO (舰队配合训练).

One policy per ship class (parameter sharing: every ship of a class uses and
trains the same network), the defending fleet (team 0) against waves of
frozen attackers (goz3 patrol boats; optionally scripted enemy submarines so
the destroyer has ASW work). Rewards are computed here from the world's
events (the env runs with ``shaping=False``):

* team: +0.3 to every fleet ship per enemy sunk, +1 per wave cleared,
  +5 for clearing every wave / -2 otherwise, -1 when a fleet ship sinks
* own: +1 x damage dealt to enemies / target max HP, +1 per own kill,
  -0.5 x damage taken / own max HP, -2 when sunk
* friendly fire: -3 per 100 HP dealt to allies (friendly fire stays ON — wpd)
* gun discipline (wpd: 小狗子号在乱射): per main-battery shell aimed more
  than 80 px from every visible enemy (or with no enemy in sight): cruiser
  -0.3, battleship -0.03 (12-shell salvos), others -0.05
* launches: -0.02 per missile / torpedo (no spamming)
* supply: +0.01 per HP healed, a penalty for being within 250 px of a
  visible enemy and a small bonus for keeping station behind the fleet

Example::

    python train/train_fleet.py --name fleet1 --iters 300 \\
        --init battleship=models/battleship4.pt cruiser=models/cruiser6.pt \\
               destroyer=models/destroyer1.pt supply=models/supply2.pt \\
               submarine=models/submarine3.pt --opp models/goz3.pt

The old 1v1 trainer (train/train_ppo.py) is unchanged.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naval.config import MatchConfig
from naval.env import ACTION_SHAPE, NavalParallelEnv
from naval.loadout import parse_loadout
from naval.scripted import scripted_env
from train.train_ppo import ActorCritic, adapt_state_dict

FLEET_CLASSES = ("battleship", "cruiser", "destroyer", "supply", "submarine")
#: friendly fire: reward -FF_PENALTY per 100 HP dealt to allies (wpd: 误伤开着)
FF_PENALTY = 3.0
#: gun discipline: per main-battery shell aimed > 80 px from every visible
#: enemy (wpd: 小狗子号在乱射 — the 0.5 s 76 mm sprayed at 700 px)
BAD_SHELL = {"cruiser": 0.3, "battleship": 0.03, "supply": 0.05, "patrol": 0.05}
HOLD = np.array([1, 1, 1] + [0] * (len(ACTION_SHAPE) - 3), dtype=np.int64)


def load_net(path: str) -> ActorCritic:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = ActorCritic()
    fitted, _ = adapt_state_dict(ck["policy"], net.state_dict())
    net.load_state_dict(fitted)
    return net


# --------------------------------------------------------------------------
# environment setup
# --------------------------------------------------------------------------
def make_env(fleet, wave_size, record=False, replays_dir="replays/fleet"):
    agents = [f"f{i}" for i in range(len(fleet))] + [f"w{i}" for i in range(wave_size)]
    cfg = MatchConfig(shaping=False, action_repeat=5, timeout_s=600.0, friendly_fire=True)
    return NavalParallelEnv(cfg, record_replays=record, replays_dir=replays_dir,
                            agents=agents)


def reset_opts(fleet, wave_size, waves, enemy_subs=0, steam=0, pirates=False,
               escort=False, skiffs=0):
    """Fleet f0.. (team 0) vs wave slots w0.. (team 1): patrol boats (goz
    loadout); the last ``enemy_subs`` / ``steam`` slots are scripted enemy
    submarines / steam battleships (they respawn as the same class).
    ``pirates``: every wave slot is a scripted pirate (骷髅狗号) and the wind
    blows from their (east) side (+-60 deg), so they come in upwind.
    ``escort``: the fleet list contains a ``freighter`` that must reach the
    port on the far (east) edge. ``skiffs``: with ``pirates``, the last
    ``skiffs`` slots of every wave are pirate skiffs (海盗快艇) instead."""
    classes, teams, loadouts = {}, {}, {}
    for i, c in enumerate(fleet):
        classes[f"f{i}"], teams[f"f{i}"] = c, 0
    goz = parse_loadout("goz")[1]
    if pirates:
        for i in range(wave_size):
            classes[f"w{i}"] = "skiff" if i >= wave_size - skiffs else "pirate"
            teams[f"w{i}"] = 1
        opts = {"classes": classes, "teams": teams, "loadouts": loadouts,
                "wind_cone": (math.pi, math.radians(60.0)),
                "waves": {"team": 1, "size": wave_size, "count": waves, "mode": "wave"}}
        if escort:
            fa = next(f"f{i}" for i, c in enumerate(fleet) if c == "freighter")
            opts["escort"] = {"freighter": fa}
        return opts
    for i in range(wave_size):
        a = f"w{i}"
        teams[a] = 1
        if i >= wave_size - enemy_subs:
            classes[a] = "submarine"
        elif i >= wave_size - enemy_subs - steam:
            classes[a] = "steam"
        else:
            classes[a], loadouts[a] = "patrol", goz
    mixed = enemy_subs or steam
    return {"classes": classes, "teams": teams, "loadouts": loadouts,
            "waves": {"team": 1, "size": wave_size, "count": waves, "mode": "wave",
                      "cls": None if mixed else "patrol", "loadout": goz}}


class Episode:
    """Per-env bookkeeping between steps (events cursor, metrics)."""

    def __init__(self):
        self.ev_i = 0
        self.healed = 0.0
        self.kills_by_class = defaultdict(int)
        self.shells_bad = defaultdict(int)
        self.shells = defaultdict(int)


def step_rewards(env, ep: Episode, fleet_agents, cls_of, ended: bool):
    """Rewards for every fleet agent from the events since the last step."""
    w = env._world
    log = w.event_log
    evs = log[ep.ev_i:]
    ep.ev_i = len(log)
    r = {a: 0.0 for a in fleet_agents}
    ships = w.ships
    fleet_team = 0
    live = [a for a in fleet_agents if not ships[a].dead]
    vis_enemies = None

    def visible():
        nonlocal vis_enemies
        if vis_enemies is None:
            vis_enemies = []
            for k, o in ships.items():
                if o.dead or o.team == fleet_team:
                    continue
                for a in live:
                    s = ships[a]
                    rng_ = s.sonar_range if o.submerged else s.sight(w.cfg)
                    if math.hypot(o.x - s.x, o.y - s.y) <= rng_:
                        vis_enemies.append(o)
                        break
        return vis_enemies

    for ev in evs:
        t = ev["type"]
        if t == "hit":
            by, on, dmg = ev.get("by"), ev.get("on"), float(ev.get("damage", 0.0))
            if on in ships and on in r:
                r[on] -= 0.5 * dmg / ships[on].max_hp
            if by in r and on in ships and on != by:
                if ships[on].team == fleet_team:
                    r[by] -= FF_PENALTY * dmg / 100.0             # friendly fire
                else:
                    r[by] += 1.0 * dmg / ships[on].max_hp
        elif t == "sink":
            v = ev.get("agent")
            by = ev.get("by")
            if v in ships and ships[v].team == fleet_team:
                for a in fleet_agents:
                    r[a] -= 1.0
                if v in r:
                    r[v] -= 2.0
            else:
                for a in live:
                    r[a] += 0.3
                if by in r:
                    r[by] += 1.0
                    ep.kills_by_class[cls_of[by]] += 1
        elif t == "wave":
            for a in live:
                r[a] += 1.0
        elif t == "fire" and ev.get("agent") in r and "battery" not in ev:
            a = ev["agent"]
            ep.shells[cls_of[a]] += 1
            tx, ty = ev.get("tx"), ev.get("ty")
            ok = tx is not None and any(
                math.hypot(o.x - tx, o.y - ty) <= 80.0 for o in visible())
            if not ok:
                r[a] -= BAD_SHELL.get(cls_of[a], 0.05)
                ep.shells_bad[cls_of[a]] += 1
        elif t in ("missile_launch", "torpedo_launch") and ev.get("agent") in r:
            r[ev["agent"]] -= 0.02
    # supply: healing done + stay behind the fleet, away from enemies
    mt = env._metrics
    if mt is not None:
        healed = mt["fleet_healed"] - ep.healed
        ep.healed = mt["fleet_healed"]
    else:
        healed = 0.0
    sup = [a for a in live if cls_of[a] == "supply"]
    if sup:
        for a in sup:
            r[a] += 0.01 * healed / len(sup)
        others = [ships[a] for a in live if cls_of[a] != "supply"]
        foes = visible()
        for a in sup:
            s = ships[a]
            if foes:
                d = min(math.hypot(o.x - s.x, o.y - s.y) for o in foes)
                if d < 250.0:
                    r[a] -= 0.05 * (250.0 - d) / 250.0
                if others:
                    cx = sum(o.x for o in others) / len(others)
                    cy = sum(o.y for o in others) / len(others)
                    fx = sum(o.x for o in foes) / len(foes)
                    fy = sum(o.y for o in foes) / len(foes)
                    ux, uy = fx - cx, fy - cy
                    n = math.hypot(ux, uy) or 1.0
                    proj = ((s.x - cx) * ux + (s.y - cy) * uy) / n
                    dc = math.hypot(s.x - cx, s.y - cy)
                    if proj < -30.0 and dc < 250.0:
                        r[a] += 0.01
    if ended:
        res = env._result or {}
        cleared = bool(((res.get("metrics") or {}).get("waves") or {}).get("cleared"))
        for a in fleet_agents:
            r[a] += 5.0 if cleared else -2.0
    return r


# --------------------------------------------------------------------------
def gae(seq, gamma, lam):
    """seq: list of dicts (val, rew, done, next_val) in time order ->
    (advantages, returns)."""
    adv = np.zeros(len(seq), np.float32)
    last = 0.0
    for i in reversed(range(len(seq))):
        e = seq[i]
        nv = 0.0 if e["done"] else e["next_val"]
        delta = e["rew"] + gamma * nv - e["val"]
        last = delta + gamma * lam * (0.0 if e["done"] else 1.0) * last
        adv[i] = last
    ret = adv + np.array([e["val"] for e in seq], np.float32)
    return adv, ret


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="fleet")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=256, help="decisions per env per iter")
    ap.add_argument("--fleet", nargs="+", default=list(FLEET_CLASSES))
    ap.add_argument("--init", nargs="+", required=True, help="class=ckpt ...")
    ap.add_argument("--scripted", nargs="*", default=[],
                    help="classes played by their scripted captain (not trained)")
    ap.add_argument("--opp", required=True, help="patrol-boat attacker checkpoint")
    ap.add_argument("--frozen", nargs="*", default=[],
                    help="classes played by their --init checkpoint but not trained")
    ap.add_argument("--pirate-mix", type=float, default=0.0,
                    help="share of episodes against scripted pirate waves")
    ap.add_argument("--skiffs", type=int, default=0,
                    help="pirate episodes: skiffs per wave (the rest are galleons)")
    ap.add_argument("--wave-size", type=int, default=10)
    ap.add_argument("--waves", type=int, default=4)
    ap.add_argument("--sub-mix", type=float, default=0.3,
                    help="share of episodes whose waves include 2 scripted enemy subs")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--ent", type=float, default=0.003)
    ap.add_argument("--critic-warmup", type=int, default=3)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    inits = dict(s.split("=", 1) for s in args.init)
    fleet = list(args.fleet)
    learn = [c for c in dict.fromkeys(fleet)
             if c not in args.scripted and c not in args.frozen]
    nets = {c: load_net(inits[c]) for c in learn}
    frozen = {c: load_net(inits[c]).eval() for c in dict.fromkeys(args.frozen)}
    opts = {c: torch.optim.Adam(nets[c].parameters(), lr=args.lr) for c in learn}
    opp = load_net(args.opp)
    opp.eval()
    out = ROOT / "train" / "checkpoints" / args.name
    out.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / "train" / "logs" / f"{args.name}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "a")

    def log(d):
        logf.write(json.dumps(d) + "\n")
        logf.flush()
        print(json.dumps(d), flush=True)

    log({"iter": 0, "event": "start", "args": vars(args)})
    fleet_agents = [f"f{i}" for i in range(len(fleet))]
    cls_of = {f"f{i}": c for i, c in enumerate(fleet)}
    envs = [make_env(fleet, args.wave_size) for _ in range(args.n_envs)]
    seed_ctr = [args.seed * 100000]

    def new_episode(i):
        seed_ctr[0] += 1
        if rng.random() < args.pirate_mix:
            o = reset_opts(fleet, args.wave_size, args.waves, pirates=True,
                           skiffs=args.skiffs)
        else:
            subs = 2 if rng.random() < args.sub_mix else 0
            o = reset_opts(fleet, args.wave_size, args.waves, enemy_subs=subs)
        obs, _ = envs[i].reset(seed=seed_ctr[0], options=o)
        memos[i] = defaultdict(dict)
        eps[i] = Episode()
        return obs

    memos = [None] * args.n_envs
    eps = [None] * args.n_envs
    obs_all = [new_episode(i) for i in range(args.n_envs)]
    t_start = time.time()

    for it in range(1, args.iters + 1):
        t0 = time.time()
        buf = defaultdict(list)          # (env, agent) -> list of step dicts
        done_eps = []
        for c in learn:
            nets[c].eval()
        for _ in range(args.steps):
            acts = [dict() for _ in envs]
            # batched fleet decisions per class
            groups = defaultdict(list)
            for i, env in enumerate(envs):
                w = env._world
                for a in env.possible_agents:
                    if w.ships[a].dead:
                        continue
                    if a in cls_of:
                        c = cls_of[a]
                        if c in nets:
                            groups[c].append((i, a))
                        elif c in frozen:
                            groups["__frozen_" + c].append((i, a))
                        else:
                            acts[i][a] = scripted_env(env, a, memos[i][a])
                    else:
                        cl = w.ships[a].ship_class
                        if cl == "patrol":
                            groups["__opp"].append((i, a))
                        else:
                            acts[i][a] = scripted_env(env, a, memos[i][a])
            for c, members in groups.items():
                x = torch.as_tensor(np.stack([obs_all[i][a] for i, a in members]),
                                    dtype=torch.float32)
                with torch.no_grad():
                    if c == "__opp" or c.startswith("__frozen_"):
                        net_ = opp if c == "__opp" else frozen[c[len("__frozen_"):]]
                        at, _ = net_.sample(x)
                        for (i, a), row in zip(members, at.numpy()):
                            acts[i][a] = row
                        continue
                    net = nets[c]
                    at, lp = net.sample(x)
                    v = net.value(x)
                for k, (i, a) in enumerate(members):
                    acts[i][a] = at[k].numpy()
                    buf[(i, a)].append({"cls": c, "obs": x[k].numpy(), "act": at[k].numpy(),
                                        "lp": float(lp[k]), "val": float(v[k]),
                                        "rew": 0.0, "done": False, "next_val": 0.0})
            for i, env in enumerate(envs):
                obs, _, _, _, info = env.step(acts[i])
                ended = not env.agents
                r = step_rewards(env, eps[i], fleet_agents, cls_of, ended)
                for a in fleet_agents:
                    seq = buf.get((i, a))
                    if not seq or seq[-1].get("_closed"):
                        continue
                    seq[-1]["rew"] += r[a]
                    if ended or env._world.ships[a].dead:
                        seq[-1]["done"] = True
                        seq[-1]["_closed"] = True
                if ended:
                    res = env._result or {}
                    m = res.get("metrics") or {}
                    done_eps.append({"cleared": bool((m.get("waves") or {}).get("cleared")),
                                     "kills": m.get("kills", 0),
                                     "ff": m.get("friendly_fire", 0.0),
                                     "healed": m.get("fleet_healed", 0.0),
                                     "lost": m.get("fleet_lost", 0),
                                     "time": m.get("time_s", 0.0),
                                     "shots": m.get("shots_total", 0),
                                     "kbc": dict(eps[i].kills_by_class),
                                     "shells": dict(eps[i].shells),
                                     "bad": dict(eps[i].shells_bad),
                                     "subs": any(env._classes.get(f"w{k}") == "submarine"
                                                 for k in range(args.wave_size))})
                    obs = new_episode(i)
                    # sequences of the finished episode are closed already
                    for a in fleet_agents:
                        seq = buf.get((i, a))
                        if seq:
                            seq[-1]["_closed"] = True
                obs_all[i] = obs
        # bootstrap the open sequences
        for (i, a), seq in buf.items():
            last = seq[-1]
            if not last["done"]:
                x = torch.as_tensor(obs_all[i][a][None], dtype=torch.float32)
                with torch.no_grad():
                    last["next_val"] = float(nets[last["cls"]].value(x)[0])
            for k in range(len(seq) - 1):
                if not seq[k]["done"]:
                    seq[k]["next_val"] = seq[k + 1]["val"]
        # PPO per class
        stats = {}
        for c in learn:
            obs_l, act_l, lp_l, adv_l, ret_l, rew_sum = [], [], [], [], [], 0.0
            for (i, a), seq in buf.items():
                if seq[0]["cls"] != c:
                    continue
                # split at done cuts (GAE handles cuts via done flags)
                adv, ret = gae(seq, args.gamma, args.lam)
                obs_l += [e["obs"] for e in seq]
                act_l += [e["act"] for e in seq]
                lp_l += [e["lp"] for e in seq]
                adv_l.append(adv)
                ret_l.append(ret)
                rew_sum += sum(e["rew"] for e in seq)
            if not obs_l:
                continue
            net, opt = nets[c], opts[c]
            net.train()
            O = torch.as_tensor(np.stack(obs_l), dtype=torch.float32)
            A = torch.as_tensor(np.stack(act_l), dtype=torch.long)
            LP = torch.as_tensor(np.array(lp_l), dtype=torch.float32)
            ADV = torch.as_tensor(np.concatenate(adv_l))
            RET = torch.as_tensor(np.concatenate(ret_l))
            ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
            n = len(O)
            pl, vl, ent_m = 0.0, 0.0, 0.0
            nb = 0
            for _ in range(args.epochs):
                perm = torch.randperm(n)
                for s0 in range(0, n, args.minibatch):
                    idx = perm[s0:s0 + args.minibatch]
                    new_lp, ent = net.log_prob(O[idx], A[idx])
                    ratio = torch.exp(new_lp - LP[idx])
                    s1 = ratio * ADV[idx]
                    s2 = torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * ADV[idx]
                    p_loss = -torch.min(s1, s2).mean()
                    v_loss = F.mse_loss(net.value(O[idx]), RET[idx])
                    if it <= args.critic_warmup:
                        loss = 0.5 * v_loss
                    else:
                        loss = p_loss + 0.5 * v_loss - args.ent * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
                    pl += float(p_loss)
                    vl += float(v_loss)
                    ent_m += float(ent.mean())
                    nb += 1
            stats[c] = {"n": n, "rew": round(rew_sum / max(1, n), 4),
                        "pol_loss": round(pl / nb, 4), "val_loss": round(vl / nb, 4),
                        "entropy": round(ent_m / nb, 3)}
        entry = {"iter": it, "time_s": round(time.time() - t0, 1),
                 "elapsed_min": round((time.time() - t_start) / 60, 1), "classes": stats,
                 "episodes": len(done_eps)}
        if done_eps:
            def mean(k):
                return round(float(np.mean([e[k] for e in done_eps])), 3)
            entry.update({"clear_rate": mean("cleared"), "kills": mean("kills"),
                          "friendly_fire": mean("ff"), "healed": mean("healed"),
                          "fleet_lost": mean("lost"), "ep_time": mean("time"),
                          "shots_per_kill": round(sum(e["shots"] for e in done_eps)
                                                  / max(1, sum(e["kills"] for e in done_eps)), 2)})
            kbc = defaultdict(int)
            sh, bad = defaultdict(int), defaultdict(int)
            for e in done_eps:
                for k, v in e["kbc"].items():
                    kbc[k] += v
                for k, v in e["shells"].items():
                    sh[k] += v
                for k, v in e["bad"].items():
                    bad[k] += v
            entry["kills_by_class"] = {k: round(v / len(done_eps), 2) for k, v in kbc.items()}
            entry["bad_shell_share"] = {k: round(bad[k] / max(1, sh[k]), 3) for k in sh}
        log(entry)
        if it % args.save_every == 0 or it == args.iters:
            for c in learn:
                tag = "final" if it == args.iters else f"iter_{it:04d}"
                torch.save({"policy": nets[c].state_dict(), "iter": it, "args": vars(args),
                            "cfg": {"ship_class": c, "fleet": fleet, "action_repeat": 5}},
                           out / f"{c}_{tag}.pt")
    log({"iter": args.iters, "event": "done"})


if __name__ == "__main__":
    main()
