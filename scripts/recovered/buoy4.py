import sys, os, math, dataclasses, torch, numpy as np
sys.path.insert(0, 'naval_close'); sys.path.insert(0, 'naval_close/scripts')
import naval.ships as S
S.SHIP_CLASSES["target"] = dataclasses.replace(S.TARGET, max_hp=1_000_000.0, top_speed_kn=0.01, turn_rate=0.0,
    display_name="浮标靶", en_name="Buoy", hull_half_len=20.0, hull_beam=12.0, draw_half_len=20.0, draw_beam=12.0)
import naval.env as E
from naval.config import MatchConfig
from naval.scripted import scripted_env
from train.train_fleet import load_net
GAP = float(os.environ.get("GAP", 400))
def spawns(cfg, agents, teams, swap=False):
    m = cfg.map_size; out = {}; fl = [a for a in agents if teams[a] == 0]
    for i, a in enumerate(fl):
        out[a] = ((m/2 - GAP/2, m/2 + (i - (len(fl)-1)/2) * 60), 0.0)
    for a in agents:
        if teams[a] != 0: out[a] = ((m/2 + GAP/2, m/2), math.pi)
    return out
E.fleet_spawns = spawns
M = "naval_sc/models/"
fleet = [("battleship", M+"battleship_v2b.pt"), ("cruiser", M+os.environ.get("CR","fleet3_cruiser.pt")),
         ("destroyer", M+os.environ.get("DD","fleet3_destroyer.pt")), ("submarine", M+os.environ.get("SS","fleet3_submarine.pt"))]
agents = [f"f{i}" for i in range(4)] + ["w0"]
cfg = MatchConfig(shaping=False, action_repeat=5, timeout_s=float(sys.argv[1]), friendly_fire=True)
env = E.NavalParallelEnv(cfg, record_replays=True, replays_dir=os.environ.get("RD", "rep_buoy4"), agents=agents)
nets = {f"f{i}": load_net(p).eval() for i, (c, p) in enumerate(fleet)}
classes = {f"f{i}": c for i, (c, _) in enumerate(fleet)}; classes["w0"] = "target"
teams = {a: (1 if a == "w0" else 0) for a in agents}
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
print("buoy hp", round(w.ships["w0"].hp), "t", round(w.t, 1), {a: round(w.ships[a].hp) for a in nets})
