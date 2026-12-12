import sys, math, numpy as np
sys.path.insert(0, '.')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
hits = []; 
for seed in range(40):
    env = NavalParallelEnv(MatchConfig(shaping=False), record_replays=False)
    env.reset(seed=seed, options={"classes": {"ship_0": "battleship", "ship_1": "cruiser"}})
    w = env._world; s0 = w.ships["ship_0"]; s0.reload_t = s0.reload_time
    mv = int(sys.argv[1])
    for k in range(30):
        a0 = np.array([1,1,1,0,1 if k==0 else 0,0,0]); a1 = np.array([2 if mv else 1, 0 if mv else 1,1,0,0,0,0])
        env.step({"ship_0": a0, "ship_1": a1})
    hits.append(sum(1 for e in w.event_log if e["type"]=="hit" and e["by"]=="ship_0" and "battery" not in e))
print("moving" if mv else "still", "mean hits/12:", np.mean(hits), "P(>=1):", np.mean(np.array(hits)>0), "P(>=3):", np.mean(np.array(hits)>=3))
