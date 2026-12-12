import sys, json, hashlib
sys.path.insert(0, sys.argv[1])
import numpy as np
from naval.env import NavalParallelEnv, ACTION_SHAPE
from naval.config import MatchConfig
out=[]
for seed in range(12):
    env=NavalParallelEnv(MatchConfig(spawn_margin=330, timeout_s=300), record_replays=False)
    env.reset(seed=seed)
    rng=np.random.default_rng(seed+1)
    while env.agents:
        o,r,t,_,info=env.step({a: np.array([1,1,1,2,1]) for a in env.possible_agents})
    w=env._world
    out.append((info['ship_0'].get('winner'), env._step_count, [ (round(s.x,9),round(s.y,9),round(s.hp,9)) for s in w.ships.values()], len(w.event_log), float(o['ship_0'].sum())))
print(hashlib.md5(json.dumps(out).encode()).hexdigest(), sum(1 for x in out if x[0]))
