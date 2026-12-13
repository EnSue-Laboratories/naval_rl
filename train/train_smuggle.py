#!/usr/bin/env python
"""Fleet training for 缉私 (smuggle) mode: 狗子号 (battleship) and 小狗子号
(cruisers) learn to stop smuggling motherships before they reach the zone.

Fleet as in scripts/smuggler_eval.py: battleship, 2 cruisers, 2 destroyers
(柯基号), submarine (猫猫号), 2 supply (狗粮袋子号, scripted). Trained classes
start from --init; --frozen classes play their checkpoint unchanged.

Rewards (per fleet ship): damage to a mothership (+3 x share of its HP),
mothership sunk (+2 to the shooter, +1 to every live ship), skiff damage /
sinks (small), a leak (-2 to everyone), friendly fire (-FF_PENALTY per 100
HP), own damage / loss, bad shells (main battery aimed far from any visible
enemy), and the result (+5 win / -3 loss).

Forward shaping (opt-in, --forward-bonus / --loiter-penalty, off by default;
wpd 2026-12-13: 猫猫号 waits at home instead of using its long sonar):
for the --shape-classes ships only, damage / kill rewards on enemies get an
extra x(bonus x f), f = 0 at the zone edge rising linearly to 1 at
--forward-span px beyond it (where the target was hit), and every decision
spent within --loiter-radius px of the zone centre costs --loiter-penalty.
Shaping only: no orders, the policy decides where to go.

Curriculum: mothership HP starts at --hp-start and goes up by --hp-step
whenever the win rate of the last --window episodes at that HP is at least
--advance (up to --hp-max).

    python train/train_smuggle.py --name smug1 --iters 300 \\
        --init battleship=BB.pt cruiser=CR.pt destroyer=DD.pt submarine=SS.pt \\
        --frozen destroyer submarine
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from naval import ships as ships_mod  # noqa: E402
from naval.scripted import scripted_env  # noqa: E402
from smuggler_eval import build, options, schedule  # noqa: E402
from train.train_fleet import BAD_SHELL, gae, load_net  # noqa: E402

FLEET = ["battleship", "cruiser", "cruiser", "destroyer", "destroyer", "submarine",
         "supply", "supply"]
FF_PENALTY = 6.0          # per 100 HP to an ally (fleet training: 3.0)
LEAK_PENALTY = 2.0
WIN_REWARD, LOSE_REWARD = 5.0, -3.0


@dataclasses.dataclass
class Shaping:
    """Forward-interception shaping (all zero = off, the original rewards)."""
    classes: tuple = ("submarine",)
    forward_bonus: float = 0.0     # extra share of the hit/kill reward at full range
    forward_span: float = 1000.0   # px beyond the zone edge where the bonus is full
    loiter_penalty: float = 0.0    # per decision near home
    loiter_radius: float = 700.0   # px from the zone centre

    def active(self) -> bool:
        return self.forward_bonus > 0.0 or self.loiter_penalty > 0.0

    def forward(self, zone, x, y) -> float:
        """1 + bonus x (0..1 by distance of (x, y) beyond the zone edge)."""
        cx, cy, r = zone
        f = (math.hypot(x - cx, y - cy) - r) / max(1.0, self.forward_span)
        return 1.0 + self.forward_bonus * min(1.0, max(0.0, f))


def set_hp(hp: float) -> None:
    sm = ships_mod.SHIP_CLASSES["smuggler"]
    ships_mod.SHIP_CLASSES["smuggler"] = dataclasses.replace(sm, max_hp=float(hp))


class Episode:
    def __init__(self):
        self.ev_i = 0
        self.moth_dmg = defaultdict(float)
        self.moth_kills = defaultdict(int)


def step_rewards(env, ep, fleet_agents, cls_of, ended, shaping=None):
    w = env._world
    log = w.event_log
    evs = log[ep.ev_i:]
    ep.ev_i = len(log)
    r = {a: 0.0 for a in fleet_agents}
    ships = w.ships
    sm = env._smuggle
    moth = set(sm["ships"])
    live = [a for a in fleet_agents if not ships[a].dead]
    vis = None
    shape = shaping if shaping is not None and shaping.active() else None
    zone = sm["zone"]

    def fwd(by, x, y):
        if shape is None or cls_of.get(by) not in shape.classes:
            return 1.0
        return shape.forward(zone, x, y)

    def visible():
        nonlocal vis
        if vis is None:
            vis = []
            for o in ships.values():
                if o.dead or o.team == 0:
                    continue
                for a in live:
                    s = ships[a]
                    rng_ = s.sonar_range if o.submerged else s.sight(w.cfg)
                    if math.hypot(o.x - s.x, o.y - s.y) <= rng_:
                        vis.append(o)
                        break
        return vis

    for ev in evs:
        t = ev["type"]
        if t == "hit":
            by, on, dmg = ev.get("by"), ev.get("on"), float(ev.get("damage", 0.0))
            if on in r:
                r[on] -= 0.5 * dmg / ships[on].max_hp
            if by in r and on in ships and on != by:
                if ships[on].team == 0:
                    r[by] -= FF_PENALTY * dmg / 100.0
                elif on in moth:
                    r[by] += 3.0 * dmg / ships[on].max_hp * fwd(by, ships[on].x, ships[on].y)
                    ep.moth_dmg[cls_of[by]] += dmg
                else:
                    r[by] += 0.3 * dmg / ships[on].max_hp * fwd(by, ships[on].x, ships[on].y)
        elif t == "sink":
            v, by = ev.get("agent"), ev.get("by")
            if v in r:
                r[v] -= 2.0
                for a in fleet_agents:
                    r[a] -= 0.5
            elif v in moth:
                for a in live:
                    r[a] += 1.0
                if by in r:
                    r[by] += 2.0 * fwd(by, ev.get("x", ships[v].x), ev.get("y", ships[v].y))
                    ep.moth_kills[cls_of[by]] += 1
            elif by in r:
                r[by] += 0.2 * fwd(by, ev.get("x", ships[v].x), ev.get("y", ships[v].y))
        elif t == "leak":
            for a in fleet_agents:
                r[a] -= LEAK_PENALTY
        elif t == "fire" and ev.get("agent") in r and "battery" not in ev:
            a = ev["agent"]
            tx, ty = ev.get("tx"), ev.get("ty")
            ok = tx is not None and any(math.hypot(o.x - tx, o.y - ty) <= 80.0
                                        for o in visible())
            if not ok:
                r[a] -= BAD_SHELL.get(cls_of[a], 0.05)
        elif t in ("missile_launch", "torpedo_launch") and ev.get("agent") in r:
            r[ev["agent"]] -= 0.02
    if shape is not None and shape.loiter_penalty > 0.0:
        cx, cy, _ = zone
        for a in live:
            s = ships[a]
            if (cls_of[a] in shape.classes
                    and math.hypot(s.x - cx, s.y - cy) < shape.loiter_radius):
                r[a] -= shape.loiter_penalty
    if ended:
        win = (env._result or {}).get("winner") == "team_0"
        for a in fleet_agents:
            r[a] += WIN_REWARD if win else LOSE_REWARD
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="smug")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=192, help="decisions per env per iter")
    ap.add_argument("--init", nargs="+", required=True, help="class=ckpt ...")
    ap.add_argument("--frozen", nargs="*", default=["destroyer", "submarine"])
    ap.add_argument("--priority-mix", type=float, default=0.5,
                    help="share of episodes with the mothership target hint on")
    ap.add_argument("--hp-start", type=float, default=3000.0)
    ap.add_argument("--hp-step", type=float, default=1000.0)
    ap.add_argument("--hp-max", type=float, default=11500.0)
    ap.add_argument("--advance", type=float, default=0.6)
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--ent", type=float, default=0.003)
    ap.add_argument("--critic-warmup", type=int, default=3)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--motherships", type=int, default=10)
    ap.add_argument("--wave-every", type=float, default=50.0)
    ap.add_argument("--skiffs", type=int, default=30, help="skiff slots")
    ap.add_argument("--max-leaks", type=int, default=None,
                    help="leaks allowed (default 3 per 10 motherships)")
    ap.add_argument("--forward-bonus", type=float, default=0.0,
                    help="opt-in shaping: extra share of hit/kill reward far from the zone")
    ap.add_argument("--forward-span", type=float, default=1000.0)
    ap.add_argument("--loiter-penalty", type=float, default=0.0,
                    help="opt-in shaping: per-decision cost within --loiter-radius of the zone")
    ap.add_argument("--loiter-radius", type=float, default=700.0)
    ap.add_argument("--shape-classes", nargs="+", default=["submarine"])
    ap.add_argument("--end-when-learners-dead", action="store_true",
                    help="restart an env once every trained ship is sunk (their "
                         "episodes are over; saves samples when training one ship)")
    ap.add_argument("--out-dir", default=None, help="checkpoints/logs root (default train/)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)
    inits = dict(s.split("=", 1) for s in args.init)
    learn = [c for c in dict.fromkeys(FLEET) if c in inits and c not in args.frozen]
    nets = {c: load_net(inits[c]) for c in learn}
    frozen = {c: load_net(inits[c]).eval() for c in args.frozen}
    opts = {c: torch.optim.Adam(nets[c].parameters(), lr=args.lr) for c in learn}
    root = Path(args.out_dir) if args.out_dir else ROOT / "train"
    out = root / "checkpoints" / args.name
    out.mkdir(parents=True, exist_ok=True)
    log_path = root / "logs" / f"{args.name}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "a")

    def log(d):
        logf.write(json.dumps(d, ensure_ascii=False) + "\n")
        logf.flush()
        print(json.dumps(d, ensure_ascii=False), flush=True)

    log({"iter": 0, "event": "start", "args": vars(args), "learn": learn})
    fleet_agents = [f"f{i}" for i in range(len(FLEET))]
    cls_of = {f"f{i}": c for i, c in enumerate(FLEET)}
    shaping = Shaping(tuple(args.shape_classes), args.forward_bonus, args.forward_span,
                      args.loiter_penalty, args.loiter_radius)
    if args.max_leaks is None:
        args.max_leaks = max(1, round(3 * args.motherships / 10))
    eargs = argparse.Namespace(screen=250.0, launch_every=30.0, launch_n=3, launch_cap=9,
                               no_priority=False, motherships=args.motherships,
                               wave_every=args.wave_every, wave_min=3, wave_max=5,
                               max_leaks=args.max_leaks)
    timeout = 600.0
    if args.motherships != 10:      # as scripts/smuggler_eval.py
        timeout = max(600.0, args.wave_every * len(schedule(args.motherships, 0,
                                                             args.wave_every)) + 400.0)
    envs = [build(FLEET, 2000.0, args.skiffs, False, "replays/x", timeout,
                  n_ships=args.motherships) for _ in range(args.n_envs)]
    zone = (300.0, 1000.0, 170.0)
    hp = [args.hp_start]
    set_hp(hp[0])
    recent = deque(maxlen=args.window)
    seed_ctr = [args.seed * 100000 + 500000]
    memos = [None] * args.n_envs
    eps = [None] * args.n_envs

    def new_episode(i):
        seed_ctr[0] += 1
        eargs.no_priority = bool(rng.random() >= args.priority_mix)
        o = options(envs[i], FLEET, seed_ctr[0], zone, eargs)
        obs, _ = envs[i].reset(seed=seed_ctr[0], options=o)
        memos[i] = defaultdict(dict)
        eps[i] = Episode()
        eps[i].hp = hp[0]
        return obs

    obs_all = [new_episode(i) for i in range(args.n_envs)]
    t_start = time.time()
    for it in range(1, args.iters + 1):
        t0 = time.time()
        buf = defaultdict(list)
        done_eps = []
        n_cut, cut_t = 0, []
        for c in learn:
            nets[c].eval()
        for _ in range(args.steps):
            acts = [dict() for _ in envs]
            groups = defaultdict(list)
            for i, env in enumerate(envs):
                w = env._world
                for a in env.possible_agents:
                    if w.ships[a].dead:
                        continue
                    c = cls_of.get(a)
                    if c in nets:
                        groups[c].append((i, a))
                    elif c in frozen:
                        groups["__f_" + c].append((i, a))
                    else:
                        acts[i][a] = scripted_env(env, a, memos[i][a])
            for c, members in groups.items():
                x = torch.as_tensor(np.stack([obs_all[i][a] for i, a in members]),
                                    dtype=torch.float32)
                with torch.no_grad():
                    if c.startswith("__f_"):
                        at, _ = frozen[c[4:]].sample(x)
                        for (i, a), row in zip(members, at.numpy()):
                            acts[i][a] = row
                        continue
                    at, lp = nets[c].sample(x)
                    v = nets[c].value(x)
                for k, (i, a) in enumerate(members):
                    acts[i][a] = at[k].numpy()
                    buf[(i, a)].append({"cls": c, "obs": x[k].numpy(), "act": at[k].numpy(),
                                        "lp": float(lp[k]), "val": float(v[k]), "rew": 0.0,
                                        "done": False, "next_val": 0.0})
            for i, env in enumerate(envs):
                obs, _, _, _, _ = env.step(acts[i])
                ended = not env.agents
                cut = (not ended and args.end_when_learners_dead
                       and all(env._world.ships[a].dead for a in fleet_agents
                               if cls_of[a] in nets))
                r = step_rewards(env, eps[i], fleet_agents, cls_of, ended, shaping)
                for a in fleet_agents:
                    seq = buf.get((i, a))
                    if not seq or seq[-1].get("_closed"):
                        continue
                    seq[-1]["rew"] += r[a]
                    if ended or env._world.ships[a].dead:
                        seq[-1]["done"] = True
                        seq[-1]["_closed"] = True
                if cut:
                    n_cut += 1
                    cut_t.append(env._world.t)
                    obs = new_episode(i)
                elif ended:
                    res = env._result or {}
                    m = res.get("metrics") or {}
                    sm = m.get("smuggle") or {}
                    win = res.get("winner") == "team_0"
                    done_eps.append({"win": win, "hp": eps[i].hp, "leaks": sm.get("leaks", 0),
                                     "stopped": sm.get("intercepted", 0),
                                     "ff": m.get("friendly_fire", 0.0),
                                     "lost": m.get("fleet_lost", 0),
                                     "prio": not eargs.no_priority,
                                     "dmg": dict(eps[i].moth_dmg),
                                     "kills": dict(eps[i].moth_kills)})
                    if eps[i].hp == hp[0]:
                        recent.append(win)
                    obs = new_episode(i)
                    for a in fleet_agents:
                        seq = buf.get((i, a))
                        if seq:
                            seq[-1]["_closed"] = True
                obs_all[i] = obs
        for (i, a), seq in buf.items():
            last = seq[-1]
            if not last["done"]:
                x = torch.as_tensor(obs_all[i][a][None], dtype=torch.float32)
                with torch.no_grad():
                    last["next_val"] = float(nets[last["cls"]].value(x)[0])
            for k in range(len(seq) - 1):
                if not seq[k]["done"]:
                    seq[k]["next_val"] = seq[k + 1]["val"]
        stats = {}
        for c in learn:
            obs_l, act_l, lp_l, adv_l, ret_l, rs = [], [], [], [], [], 0.0
            for (i, a), seq in buf.items():
                if seq[0]["cls"] != c:
                    continue
                adv, ret = gae(seq, args.gamma, args.lam)
                obs_l += [e["obs"] for e in seq]
                act_l += [e["act"] for e in seq]
                lp_l += [e["lp"] for e in seq]
                adv_l.append(adv)
                ret_l.append(ret)
                rs += sum(e["rew"] for e in seq)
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
            pl = vl = em = 0.0
            nb = 0
            for _ in range(args.epochs):
                perm = torch.randperm(n)
                for s0 in range(0, n, args.minibatch):
                    idx = perm[s0:s0 + args.minibatch]
                    new_lp, ent = net.log_prob(O[idx], A[idx])
                    ratio = torch.exp(new_lp - LP[idx])
                    p_loss = -torch.min(ratio * ADV[idx],
                                        torch.clamp(ratio, 1 - args.clip, 1 + args.clip)
                                        * ADV[idx]).mean()
                    v_loss = F.mse_loss(net.value(O[idx]), RET[idx])
                    loss = (0.5 * v_loss if it <= args.critic_warmup
                            else p_loss + 0.5 * v_loss - args.ent * ent.mean())
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
                    pl += float(p_loss)
                    vl += float(v_loss)
                    em += float(ent.mean())
                    nb += 1
            stats[c] = {"n": n, "rew": round(rs / n, 4), "pol": round(pl / nb, 4),
                        "val": round(vl / nb, 4), "ent": round(em / nb, 3)}
        entry = {"iter": it, "time_s": round(time.time() - t0, 1),
                 "elapsed_min": round((time.time() - t_start) / 60, 1), "hp": hp[0],
                 "classes": stats, "episodes": len(done_eps)}
        if done_eps:
            entry.update({
                "win_rate": round(float(np.mean([e["win"] for e in done_eps])), 3),
                "leaks": round(float(np.mean([e["leaks"] for e in done_eps])), 2),
                "stopped": round(float(np.mean([e["stopped"] for e in done_eps])), 2),
                "ff": round(float(np.mean([e["ff"] for e in done_eps])), 1),
                "lost": round(float(np.mean([e["lost"] for e in done_eps])), 2)})
        if n_cut:
            entry.update({"cut": n_cut, "cut_t": round(float(np.mean(cut_t)), 1)})
        entry["recent_win"] = round(float(np.mean(recent)), 3) if recent else None
        log(entry)
        # curriculum
        if (len(recent) >= args.window and np.mean(recent) >= args.advance
                and hp[0] < args.hp_max):
            hp[0] = min(args.hp_max, hp[0] + args.hp_step)
            set_hp(hp[0])
            recent.clear()
            log({"iter": it, "event": "hp_up", "hp": hp[0]})
        if it % args.save_every == 0 or it == args.iters:
            for c in learn:
                tag = "final" if it == args.iters else f"iter_{it:04d}"
                torch.save({"policy": nets[c].state_dict(), "iter": it, "hp": hp[0],
                            "args": vars(args), "cfg": {"ship_class": c, "fleet": FLEET,
                                                        "action_repeat": 5}},
                           out / f"{c}_{tag}.pt")
    log({"iter": args.iters, "event": "done", "hp": hp[0]})


if __name__ == "__main__":
    main()
