import sys, os, math, torch
sys.path.insert(0, 'naval_close'); sys.path.insert(0, 'naval_close/scripts')
import naval.env as E
from naval.config import MatchConfig
from naval.scripted import scripted_env
from train.train_fleet import load_net
M = "naval_sc/models/"
P = os.environ.get("A", "x7")
CK = {"battleship": M+"battleship_v2b.pt", "cruiser": M+P+"_cruiser.pt", "destroyer": M+P+"_destroyer.pt",
      "submarine": M+(os.environ.get("SUBM") or P+"_submarine.pt"), "supply": "scripted"}
# (class, x forward from own edge, y)
import json as _j
FORM = _j.loads(os.environ["FORMJ"]) if os.environ.get("FORMJ") else [("battleship", 170, 500), ("cruiser", 200, 340), ("cruiser", 200, 660),
        ("destroyer", 250, 420), ("destroyer", 250, 580), ("submarine", 100, 330),
        ("supply", 70, 460), ("supply", 70, 560)]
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
cfg = MatchConfig(shaping=False, action_repeat=5, timeout_s=float(sys.argv[1]), friendly_fire=True, map_size=float(os.environ.get("MAP", "1000")))
env = E.NavalParallelEnv(cfg, record_replays=True, replays_dir=os.environ.get("RD", "rep_fvf8"), agents=agents)
classes = {a: FORM[int(a[1:])][0] for a in agents}
teams = {a: (0 if a[0] == "f" else 1) for a in agents}
nets = {a: load_net(CK[c]).eval() for a, c in classes.items() if CK[c] != "scripted"}
memo = {a: {} for a in agents}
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
print(seed, round(env._world.t), flush=True)
