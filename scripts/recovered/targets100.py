import sys, os, math, dataclasses, torch, numpy as np
sys.path.insert(0, 'naval_close'); sys.path.insert(0, 'naval_close/scripts')
import naval.ships as S
S.SHIP_CLASSES["target"] = dataclasses.replace(S.TARGET, max_hp=10_000.0, top_speed_kn=0.01, turn_rate=0.0,
    hull_half_len=16.0, hull_beam=7.0, draw_half_len=16.0, draw_beam=7.0)
NT = int(os.environ.get("NT", 100))
import naval.env as E
from naval.config import MatchConfig
from naval.scripted import scripted_env
from train.train_fleet import load_net
GAP = float(os.environ.get("GAP", 400))
def spawns(cfg, agents, teams, swap=False):
    m = cfg.map_size; out = {}; fl = [a for a in agents if teams[a] == 0]
    for i, a in enumerate(fl):
        out[a] = ((m/2 - GAP/2 - 60, m/2 + (i - (len(fl)-1)/2) * 60), 0.0)
    tg = [a for a in agents if teams[a] != 0]
    for k, a in enumerate(tg):
        nc = 10 if len(tg) >= 50 else 2
        r, c = divmod(k, nc); nr = (len(tg) + nc - 1) // nc
        out[a] = ((m/2 + GAP/2 + c * 42, m/2 + (r - (nr - 1) / 2) * 80), math.pi / 2)
    return out
E.fleet_spawns = spawns
M = "naval_sc/models/"
fleet = [("battleship", M+"battleship_v2b.pt"), ("cruiser", M+os.environ.get("CR","fleet3_cruiser.pt")),
         ("destroyer", M+os.environ.get("DD","fleet3_destroyer.pt")), ("submarine", M+os.environ.get("SS","fleet3_submarine.pt"))]
agents = [f"f{i}" for i in range(4)] + [f"w{k}" for k in range(NT)]
cfg = MatchConfig(shaping=False, action_repeat=5, timeout_s=float(sys.argv[1]), friendly_fire=True)
env = E.NavalParallelEnv(cfg, record_replays=True, replays_dir=os.environ.get("RD", "rep_buoy4"), agents=agents)
nets = {f"f{i}": load_net(p).eval() for i, (c, p) in enumerate(fleet)}
classes = {f"f{i}": c for i, (c, _) in enumerate(fleet)}; classes.update({f"w{k}": "target" for k in range(NT)})
teams = {a: (1 if a.startswith("w") else 0) for a in agents}
seed = int(sys.argv[2]); torch.manual_seed(seed)
obs, _ = env.reset(seed=seed, options={"classes": classes, "teams": teams})
memo = {a: {} for a in agents}
while env.agents:
    w = env._world; acts = {}
    for a in env.possible_agents:
        if w.ships[a].dead: continue
        if a in nets:
            with torch.no_grad():
                acts[a] = nets[a].sample(torch.as_tensor(obs[a][None], dtype=torch.float32))[0].numpy()[0]
        else:
            acts[a] = scripted_env(env, a, memo[a])
    obs, _, _, _, _ = env.step(acts)
w = env._world
print("targets left", sum(not w.ships[f"w{k}"].dead for k in range(NT)), "t", round(w.t, 1), {a: round(w.ships[a].hp) for a in nets})
