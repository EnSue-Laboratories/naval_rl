"""Scripted fleet captains: one Python module commands a whole side.

A captain module exposes ``class Captain`` (see CAPTAIN_SPEC.md)::

    class Captain:
        def __init__(self, side: int, ship_ids: list[str], rng, info: dict): ...
        def act(self, obs_by_ship: dict[str, np.ndarray]) -> dict[str, array-like]: ...

It sees only the per-ship observations a policy gets (``naval.env.OBS_DOC``),
for its own live ships. ``run_match`` plays one fleet-vs-fleet match between
two captains with identical fleets, timing every call: a captain that raises,
returns a malformed action, or overruns its time budget forfeits that step
(every ship gets a no-op) and the incident is logged.
"""
from __future__ import annotations

import importlib
import importlib.util
import math
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .config import MatchConfig
from .env import ACTION_SHAPE, NavalParallelEnv
from . import ships as ships_mod

# one side's fleet, in spawn order (spread north -> south along the side's edge)
FLEET: tuple = ("destroyer", "cruiser", "supply", "battleship", "submarine",
                "cruiser", "destroyer")
NAMES = {"battleship": "狗子号", "cruiser": "小狗子号", "destroyer": "柯基号",
         "supply": "狗粮袋子号", "submarine": "猫猫号"}
MAP_SIZE = 2000.0
TIMEOUT_S = 600.0
ACTION_REPEAT = 5            # one decision = 5 ticks x 0.1 s = 0.5 s
BUDGET_S = 0.050             # average seconds per act() call
GRACE_S = 2.0                # one-off slack on top of the running budget
HARD_CALL_S = 1.0            # a single act() longer than this: its actions are dropped
DRAW_MARGIN = 0.02           # timeout: score gap below this = draw


def load_captain_module(spec: str):
    """``spec`` = dotted module name (``captains.baseline``) or a .py path."""
    if spec.endswith(".py") or "/" in spec:
        p = Path(spec).resolve()
        name = f"_captain_{p.stem}_{abs(hash(str(p))) % 10**8}"
        mod_spec = importlib.util.spec_from_file_location(name, p)
        mod = importlib.util.module_from_spec(mod_spec)
        sys.modules[name] = mod
        mod_spec.loader.exec_module(mod)
        return mod
    return importlib.import_module(spec)


def noop_action(cls: str, last: Optional[np.ndarray]) -> np.ndarray:
    """Hold course / speed / turret, fire nothing. A submarine keeps its
    current dive order (fire input = "be submerged")."""
    a = np.array([1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    if last is not None:
        lv = int(last[3])
        a[3] = 0 if (cls == "submarine" and lv == 4) else lv   # never the nuke key
        if cls == "submarine":
            a[4] = int(last[4])
    elif cls == "submarine":
        a[4] = 1
    return a


def _valid(act) -> Optional[np.ndarray]:
    try:
        a = np.asarray(act).astype(np.int64).reshape(-1)
    except Exception:
        return None
    if a.shape[0] != len(ACTION_SHAPE):
        return None
    if np.any(a < 0) or np.any(a >= np.asarray(ACTION_SHAPE)):
        return None
    return a


@dataclass
class CaptainRunner:
    """Wraps one captain instance: timing budget, exceptions, validation."""
    label: str
    side: int
    ship_ids: List[str]
    classes: Dict[str, str]
    mod: object
    seed: int
    info: dict
    used_s: float = 0.0
    calls: int = 0
    steps: int = 0
    forfeits: int = 0
    incidents: List[dict] = field(default_factory=list)
    last: Dict[str, np.ndarray] = field(default_factory=dict)
    inst: object = None
    init_s: float = 0.0

    def __post_init__(self):
        t0 = time.perf_counter()
        try:
            self.inst = self.mod.Captain(self.side, list(self.ship_ids),
                                         np.random.default_rng(self.seed), dict(self.info))
        except Exception:
            self.inst = None
            self._log("init_exception", traceback.format_exc(limit=3))
        self.init_s = time.perf_counter() - t0

    def _log(self, kind: str, detail: str = ""):
        if len(self.incidents) < 50:
            self.incidents.append({"step": self.steps, "kind": kind,
                                   "detail": str(detail)[-400:]})

    def _noops(self, live) -> Dict[str, np.ndarray]:
        return {a: noop_action(self.classes[a], self.last.get(a)) for a in live}

    def act(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        live = list(obs)
        self.steps += 1
        if self.inst is None:
            self.forfeits += 1
            return self._noops(live)
        allowed = BUDGET_S * self.steps + GRACE_S
        if self.used_s > allowed:          # over budget: skip this call entirely
            self.forfeits += 1
            self._log("budget_skip", f"used {self.used_s:.2f}s > {allowed:.2f}s")
            return self._noops(live)
        view = {a: o.copy() for a, o in obs.items()}
        t0 = time.perf_counter()
        try:
            out = self.inst.act(view)
            err = None
        except Exception:
            out, err = None, traceback.format_exc(limit=3)
        dt = time.perf_counter() - t0
        self.used_s += dt
        self.calls += 1
        if err is not None:
            self.forfeits += 1
            self._log("exception", err)
            return self._noops(live)
        if dt > HARD_CALL_S:
            self.forfeits += 1
            self._log("slow_call", f"{dt:.2f}s")
            return self._noops(live)
        if not isinstance(out, dict):
            self.forfeits += 1
            self._log("bad_return", type(out).__name__)
            return self._noops(live)
        acts = {}
        for a in live:
            v = _valid(out.get(a)) if a in out else None
            if v is None:
                if a in out:
                    self._log("bad_action", f"{a}: {out.get(a)!r}"[:200])
                v = noop_action(self.classes[a], self.last.get(a))
            else:
                self.last[a] = v
            acts[a] = v
        return acts


class CaptainEnv(NavalParallelEnv):
    """The fleet env plus per-side tallies (damage, friendly fire, kills)."""

    def reset(self, seed=None, options=None, return_options=None):
        out = super().reset(seed=seed, options=options)
        self.side_stats = {t: {"damage_dealt": 0.0, "damage_taken": 0.0,
                               "friendly_fire": 0.0, "kills": 0, "kills_by_weapon": {}}
                           for t in (0, 1)}
        self.sink_log = []
        return out

    def _update_metrics(self, res):
        super()._update_metrics(res)
        w = self._world
        st = self.side_stats
        for a, d in res["damage_taken"].items():
            st[w.ships[a].team]["damage_taken"] += d
        for ev in res["events"]:
            t = ev["type"]
            if t == "hit":
                by, on = ev.get("by"), ev.get("on")
                if by in w.ships and on in w.ships:
                    tb, to = w.ships[by].team, w.ships[on].team
                    if tb == to:
                        if by != on:
                            st[tb]["friendly_fire"] += ev.get("damage", 0.0)
                    else:
                        st[tb]["damage_dealt"] += ev.get("damage", 0.0)
            elif t == "sink":
                ag = ev.get("agent")
                if ag not in w.ships:
                    continue
                victim = w.ships[ag].team
                k = ev.get("weapon") or ev.get("battery") or ev.get("cause") or "main"
                by = ev.get("by")
                killer_team = w.ships[by].team if by in w.ships else 1 - victim
                self.sink_log.append({"t": round(w.t, 1), "ship": ag,
                                      "class": w.ships[ag].ship_class, "by": by,
                                      "how": k, "own_goal": killer_team == victim})
                if killer_team != victim:
                    st[killer_team]["kills"] += 1
                    kb = st[killer_team]["kills_by_weapon"]
                    kb[k] = kb.get(k, 0) + 1


def make_env(record: bool = False, replays_dir: str = "replays/captains") -> CaptainEnv:
    ships_mod.set_refit(True)
    cfg = MatchConfig(shaping=False, action_repeat=ACTION_REPEAT, timeout_s=TIMEOUT_S,
                      friendly_fire=True, map_size=MAP_SIZE)
    agents = [f"a{i}" for i in range(len(FLEET))] + [f"b{i}" for i in range(len(FLEET))]
    return CaptainEnv(cfg, record_replays=record, replays_dir=replays_dir, agents=agents)


def side_score(env, team: int) -> float:
    """Mean hull-HP fraction over the side's ships (a sunk ship counts 0)."""
    sh = [s for s in env._world.ships.values() if s.team == team]
    return sum(0.0 if s.dead else max(0.0, s.hp) / s.max_hp for s in sh) / len(sh)


def run_match(mod_a, mod_b, seed: int, swap: bool = False, record: bool = False,
              replays_dir: str = "replays/captains", env: Optional[CaptainEnv] = None,
              labels=("A", "B"), timeout_s: Optional[float] = None) -> dict:
    """Play captain A vs captain B. ``swap=False``: A is team 0 (listed first,
    west edge), B team 1 (east). ``swap=True``: B takes team 0 / the west
    edge and the first slot in the processing order. Each side's own view is
    mirrored so that both always see themselves "starting west"."""
    env = env or make_env(record, replays_dir)
    if timeout_s is not None:
        import dataclasses
        env.cfg = dataclasses.replace(env.cfg, timeout_s=float(timeout_s))
    n = len(FLEET)
    # team 0 always gets the a* agents (listed first, west); swap decides who drives them
    drivers = {0: (mod_b, labels[1]), 1: (mod_a, labels[0])} if swap else \
              {0: (mod_a, labels[0]), 1: (mod_b, labels[1])}
    ids = {0: [f"a{i}" for i in range(n)], 1: [f"b{i}" for i in range(n)]}
    classes = {a: FLEET[i] for t in (0, 1) for i, a in enumerate(ids[t])}
    teams = {a: t for t in (0, 1) for a in ids[t]}
    names = {}
    for t in (0, 1):
        cnt = {}
        for a in ids[t]:
            c = classes[a]
            cnt[c] = cnt.get(c, 0) + 1
            same = FLEET.count(c)
            names[a] = f"{drivers[t][1]}·{NAMES[c]}" + (f"{cnt[c]}" if same > 1 else "")
    obs, _ = env.reset(seed=seed, options={"classes": classes, "teams": teams,
                                           "names": names})
    info = {"map_size": MAP_SIZE, "timeout_s": env.cfg.timeout_s,
            "decision_dt": env.cfg.dt * env.cfg.action_repeat,
            "action_shape": tuple(ACTION_SHAPE), "fleet": list(FLEET)}
    runners = {}
    for t in (0, 1):
        mod, lab = drivers[t]
        inf = dict(info, classes={a: classes[a] for a in ids[t]})
        runners[t] = CaptainRunner(lab, t, ids[t], {a: classes[a] for a in ids[t]}, mod,
                                   seed * 2 + t + 7919, inf)
    w = env._world
    t0 = time.perf_counter()
    steps = 0
    while env.agents:
        acts = {}
        for t in (0, 1):
            mine = {a: obs[a] for a in ids[t] if not w.ships[a].dead}
            if mine:
                acts.update(runners[t].act(mine))
        obs, _, _, _, _ = env.step(acts)
        steps += 1
    wall = time.perf_counter() - t0
    alive = {t: sum(not w.ships[a].dead for a in ids[t]) for t in (0, 1)}
    score = {t: side_score(env, t) for t in (0, 1)}
    if alive[0] == 0 and alive[1] == 0:
        win_team, reason = None, "mutual_annihilation"
    elif alive[0] == 0 or alive[1] == 0:
        win_team, reason = (1 if alive[0] == 0 else 0), "annihilation"
    elif abs(score[0] - score[1]) < DRAW_MARGIN:
        win_team, reason = None, "timeout_draw"
    else:
        win_team, reason = (0 if score[0] > score[1] else 1), "timeout_score"
    who = {t: drivers[t][1] for t in (0, 1)}
    sides = {}
    for t in (0, 1):
        r = runners[t]
        st = env.side_stats[t]
        sides[who[t]] = {
            "team": t, "spawn": "west" if t == 0 else "east",
            "alive": alive[t], "lost": len(FLEET) - alive[t],
            "lost_classes": [classes[a] for a in ids[t] if w.ships[a].dead],
            "score": round(score[t], 3),
            "damage_dealt": round(st["damage_dealt"], 1),
            "damage_taken": round(st["damage_taken"], 1),
            "friendly_fire": round(st["friendly_fire"], 1),
            "kills": st["kills"], "kills_by_weapon": st["kills_by_weapon"],
            "own_goals": sum(1 for s in env.sink_log if s["own_goal"]
                             and teams[s["ship"]] == t),
            "ms_per_step": round(1000 * r.used_s / max(1, r.calls), 2),
            "init_s": round(r.init_s, 3),
            "forfeits": r.forfeits, "incidents": r.incidents[:10],
        }
    return {"seed": seed, "swap": swap,
            "winner": who[win_team] if win_team is not None else None,
            "reason": reason, "time_s": round(w.t, 1), "steps": steps,
            "wall_s": round(wall, 1), "sides": sides, "sinks": env.sink_log,
            "replay": env.last_replay_path}
