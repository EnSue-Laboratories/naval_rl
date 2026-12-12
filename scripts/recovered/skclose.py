import sys, math, numpy as np
sys.path.insert(0, sys.argv[1])
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
from naval.scripted import scripted_env
ag = ["b"] + [f"k{i}" for i in range(6)]
cls = {"b": "battleship", **{f"k{i}": "skiff" for i in range(6)}}
teams = {"b": 0, **{f"k{i}": 1 for i in range(6)}}
sp = {"b": ((500.0, 500.0), 0.0)}
for i in range(6):
    a = i * math.pi / 3
    sp[f"k{i}"] = ((500 + 260 * math.cos(a), 500 + 260 * math.sin(a)), a + math.pi)
env = NavalParallelEnv(MatchConfig(timeout_s=40.0), record_replays=True, replays_dir=sys.argv[2], agents=ag)
env.reset(seed=1, options={"classes": cls, "teams": teams, "spawns": sp, "wind": 0.0})
memo = {a: {} for a in ag}
H = np.array([1, 1, 1, 0, 0, 0, 0])
for _ in range(400):
    acts = {a: (H if a == "b" else scripted_env(env, a, memo[a])) for a in env.agents}
    env._tick(acts)
    if not env.agents: break
print(env._world.ships["b"].hp, [env._world.ships[f"k{i}"].dead for i in range(6)])
