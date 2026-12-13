import sys, os, math, dataclasses, torch, numpy as np, collections
sys.path.insert(0, 'naval_close'); sys.path.insert(0, 'naval_close/scripts')
import naval.env as E
from naval.config import MatchConfig
from naval.scripted import scripted_env
from train.train_fleet import load_net
M = "naval_sc/models/"
def fl(pfx):
    return [("battleship", M+"battleship_v2b.pt"), ("cruiser", M+pfx+"_cruiser.pt"),
            ("destroyer", M+pfx+"_destroyer.pt"), ("submarine", M+(os.environ.get("SUBM") or pfx+"_submarine.pt")),
            ("supply", "scripted"), ("supply", "scripted")]
A, B = fl(os.environ.get("A", "fleet3")), fl(os.environ.get("B", "fleet3"))
# formation (x forward from own edge, y): BB, CR, DD, SS, SP, SP
FORM = {"0": (180, 500), "1": (150, 420), "2": (270, 500), "3": (300, 370), "4": (80, 460), "5": (80, 540)}
def spawns(cfg, agents, teams, swap=False):
    m = cfg.map_size; out = {}
    for a in agents:
        fx, fy = FORM[a[1]]
        east = (a[0] == "e") != swap
        out[a] = ((m - fx, m - fy) if east else (fx, fy), math.pi if east else 0.0)
    return out
if os.environ.get("FORM", "1") == "1":
    E.fleet_spawns = spawns
agents = [f"f{i}" for i in range(6)] + [f"e{i}" for i in range(6)]
cfg = MatchConfig(shaping=False, action_repeat=5, timeout_s=float(sys.argv[1]), friendly_fire=True)
env = E.NavalParallelEnv(cfg, record_replays=True, replays_dir=os.environ.get("RD", "rep_fvf"), agents=agents)
spec = {f"f{i}": x for i, x in enumerate(A)} | {f"e{i}": x for i, x in enumerate(B)}
nets = {a: load_net(p).eval() for a, (c, p) in spec.items() if p != "scripted"}
memo = {a: {} for a in agents}
classes = {a: c for a, (c, _) in spec.items()}
teams = {a: (0 if a[0] == "f" else 1) for a in agents}
seed = int(sys.argv[2]); torch.manual_seed(seed)
obs, _ = env.reset(seed=seed, options={"classes": classes, "teams": teams, "swap_sides": bool(seed % 2)})
while env.agents:
    w = env._world; acts = {}
    for a in env.possible_agents:
        if w.ships[a].dead: continue
        if a not in nets:
            acts[a] = scripted_env(env, a, memo[a]); continue
        with torch.no_grad():
            acts[a] = nets[a].sample(torch.as_tensor(obs[a][None], dtype=torch.float32))[0].numpy()[0]
    obs, _, _, _, _ = env.step(acts)
w = env._world
names = {'supply': 'SP', 'battleship': 'BB', 'cruiser': 'CR', 'destroyer': 'DD', 'submarine': 'SS'}
sunk = []; wep = collections.Counter(); ff = 0
for t in env._replay['ticks'] if hasattr(env, '_replay') else []:
    pass
print(seed, "t", round(w.t), "blue", {names[classes[a]]+a[1:]: round(w.ships[a].hp) for a in agents if a[0]=='f'},
      "red", {names[classes[a]]+a[1:]: round(w.ships[a].hp) for a in agents if a[0]=='e'}, flush=True)
