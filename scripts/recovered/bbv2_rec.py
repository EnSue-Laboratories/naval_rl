import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
env = NavalParallelEnv(MatchConfig(timeout_s=40.0), record_replays=True, replays_dir=sys.argv[2])
env.reset(seed=5, options={"classes": {"ship_0": "battleship", "ship_1": "target"}, "gap": 600.0})
H = np.array([1, 1, 1, 0, 0, 0, 0])
for i in range(400):
    a0 = H.copy()
    if i == 2: a0[6] = 6
    if i == 5: a0[6] = 3; a0[4] = 1; a0[4] = 1
    if i == 20: a0[6] = 7
    a1 = H.copy(); a1[6] = 2 if i in (30, 100) else 0
    env.step({"ship_0": a0, "ship_1": a1})
    if not env.agents: break
