"""Fleet-vs-fleet where BLUE (the 'f' side) has a human/LLM admiral.
The sim pauses every CHK sim-seconds, writes DIR/state_K.json and waits for DIR/orders_K.json.
orders_K.json: {"obey": 0.6,
                "orders": [{"who": "DD" | "CR" | "BB" | "SS" | "SP" | "ALL" | "DD3", "do": "move", "x": .., "y": ..},
                           {"who": "CR", "do": "free"}],
                "radio": ["line", ...]}
Each ship rolls once per order whether it obeys (prob obey); obeyers steer to the waypoint
(guns stay with the PPO captain), the rest keep doing whatever PPO wants.
usage: admiral.py TIMEOUT SEED   env FORMJ MAP RD DIR CHK A SUBM"""
import sys, os, math, json, time, random
import numpy as np, torch
sys.path.insert(0, 'naval_close'); sys.path.insert(0, 'naval_close/scripts')
import naval.env as E
from naval.config import MatchConfig
from naval.scripted import scripted_env, _steer
from train.train_fleet import load_net

M = "naval_sc/models/"
P = os.environ.get("A", "x7")
CK = {"battleship": M + "battleship_v2b.pt", "cruiser": M + P + "_cruiser.pt", "destroyer": M + P + "_destroyer.pt",
      "submarine": M + (os.environ.get("SUBM") or P + "_submarine.pt"), "supply": "scripted"}
FORM = json.loads(open(os.environ["FORMJ"]).read()) if os.environ.get("FORMJ") else json.load(open("form50.json"))
SQ = {"battleship": "BB", "cruiser": "CR", "destroyer": "DD", "submarine": "SS", "supply": "SP"}


def spawns(cfg, agents, teams, swap=False):
    m = cfg.map_size; out = {}
    for a in agents:
        _, fx, fy = FORM[int(a[1:])]
        east = (a[0] == "e") != swap
        out[a] = ((m - fx, m - fy) if east else (fx, fy), math.pi if east else 0.0)
    return out


E.fleet_spawns = spawns
n = len(FORM)
agents = [f"f{i}" for i in range(n)] + [f"e{i}" for i in range(n)]
MAP = float(os.environ.get("MAP", "1000"))
cfg = MatchConfig(shaping=False, action_repeat=5, timeout_s=float(sys.argv[1]), friendly_fire=True, map_size=MAP)
env = E.NavalParallelEnv(cfg, record_replays=True, replays_dir=os.environ.get("RD", "rep_adm"), agents=agents)
classes = {a: FORM[int(a[1:])][0] for a in agents}
teams = {a: (0 if a[0] == "f" else 1) for a in agents}
# labels: BB1, CR1.., DD1.. per side
label, cnt = {}, {}
for a in agents:
    k = (a[0], SQ[classes[a]]); cnt[k] = cnt.get(k, 0) + 1; label[a] = f"{k[1]}{cnt[k]}"
nets = {a: load_net(CK[c]).eval() for a, c in classes.items() if CK[c] != "scripted"}
memo = {a: {} for a in agents}
seed = int(sys.argv[2]); torch.manual_seed(seed); rng = random.Random(seed)
D = os.environ.get("DIR", "adm"); os.makedirs(D, exist_ok=True)
CHK = float(os.environ.get("CHK", "12"))
obs, _ = env.reset(seed=seed, options={"classes": classes, "teams": teams, "swap_sides": bool(seed % 2)})
blue = [a for a in agents if a[0] == "f"]; red = [a for a in agents if a[0] == "e"]
order_of = {}          # agent -> (tx, ty) while obeying
assigned = {}          # agent -> (tx, ty) ordered (obeying or not)
log = {"labels": {a: label[a] for a in blue}, "checkpoints": []}
next_ck = 0.0; k = 0; ev_since = []; seen_ticks = 0


def squad_members(who):
    if who == "ALL": return [a for a in blue]
    if who in SQ.values(): return [a for a in blue if SQ[classes[a]] == who]
    return [a for a in blue if label[a] == who]


def summary(w):
    def ships(side):
        out = {}
        for a in side:
            s = w.ships[a]
            if s.dead: continue
            out.setdefault(SQ[classes[a]], []).append(s)
        res = {}
        for q, l in out.items():
            res[q] = {"alive": len(l), "cx": round(sum(s.x for s in l) / len(l)), "cy": round(sum(s.y for s in l) / len(l)),
                      "hp%": round(100 * sum(s.hp / s.max_hp for s in l) / len(l)),
                      "spread": round(max(math.hypot(s.x - sum(t.x for t in l) / len(l), s.y - sum(t.y for t in l) / len(l)) for s in l))}
        return res
    # red clusters on a 250-unit grid
    g = {}
    for a in red:
        s = w.ships[a]
        if s.dead: continue
        key = (int(s.x // 250), int(s.y // 250)); g.setdefault(key, []).append(s)
    clusters = sorted(({"x": round(sum(s.x for s in l) / len(l)), "y": round(sum(s.y for s in l) / len(l)), "n": len(l),
                        "types": {q: sum(1 for s in l if SQ[s.ship_class] == q) for q in set(SQ[s.ship_class] for s in l)}}
                       for l in g.values()), key=lambda c: -c["n"])
    # obedience report for the last orders
    rep = {}
    for a, (tx, ty) in assigned.items():
        s = w.ships[a]
        rep.setdefault("obeyed" if a in order_of else "ignored", []).append(
            {"ship": label[a], "dead": bool(s.dead), "dist_to_wp": None if s.dead else round(math.hypot(tx - s.x, ty - s.y))})
    sinks = {"blue_lost": sum(1 for e in ev_since if e["type"] == "sink" and e.get("agent", "")[:1] == "f"),
             "red_lost": sum(1 for e in ev_since if e["type"] == "sink" and e.get("agent", "")[:1] == "e"),
             "nukes": [(e.get("agent"), round(e.get("x", 0)), round(e.get("y", 0))) for e in ev_since if e["type"] in ("nuke_launch", "nuke_detonation")]}
    return {"t": round(w.t), "map": MAP, "blue_side": "east" if seed % 2 else "west",
            "blue": ships(blue), "red": ships(red), "red_clusters": clusters[:6],
            "since_last": sinks, "obedience": rep}


def write_state(w):
    global k, ev_since
    st = summary(w); st["k"] = k
    json.dump(st, open(f"{D}/state_{k}.json", "w"), ensure_ascii=False, indent=1)
    path = f"{D}/orders_{k}.json"; t0 = time.time()
    while not os.path.exists(path) and time.time() - t0 < float(os.environ.get("WAITMAX", "900")):
        time.sleep(0.5)
    od = json.load(open(path)) if os.path.exists(path) else {"orders": [], "radio": []}
    obey = float(od.get("obey", 0.6))
    for o in od.get("orders", []):
        for a in squad_members(o["who"]):
            if w.ships[a].dead: continue
            if o["do"] == "free":
                order_of.pop(a, None); assigned.pop(a, None)
            elif o["do"] == "move":
                tgt = (float(o["x"]), float(o["y"])); assigned[a] = tgt
                if rng.random() < obey: order_of[a] = tgt
                else: order_of.pop(a, None)
    log["checkpoints"].append({"k": k, "t": w.t, "orders": od.get("orders", []), "radio": od.get("radio", []),
                               "state": st})
    json.dump(log, open(f"{D}/log.json", "w"), ensure_ascii=False, indent=1)
    k += 1; ev_since = []


while env.agents:
    w = env._world
    if w.t >= next_ck:
        write_state(w); next_ck += CHK
    acts = {}
    for a in env.possible_agents:
        s = w.ships[a]
        if s.dead: continue
        if a not in nets:
            acts[a] = scripted_env(env, a, memo[a])
        else:
            with torch.no_grad():
                acts[a] = nets[a].sample(torch.as_tensor(obs[a][None], dtype=torch.float32))[0].numpy()[0]
        if a in order_of:
            tx, ty = order_of[a]
            if math.hypot(tx - s.x, ty - s.y) < 60:
                order_of.pop(a)            # arrived: back to free hunting
            else:
                thr, turn = _steer(s, tx, ty, stop_r=50)
                act = np.array(acts[a]).copy(); act[0] = thr
                act[1] = (2 - turn) if env._mirror.get(a) else turn
                acts[a] = act
    obs, _, _, _, _ = env.step(acts)
    tk = (env._replay or {}).get("ticks", [])
    for t in tk[seen_ticks:]:
        ev_since += t.get("events", [])
    seen_ticks = len(tk)
w = env._world
res = {"t": round(w.t), "blue_alive": sum(1 for a in blue if not w.ships[a].dead),
       "red_alive": sum(1 for a in red if not w.ships[a].dead), "replay": env._last_replay_path}
log["result"] = res; json.dump(log, open(f"{D}/log.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res), flush=True)
