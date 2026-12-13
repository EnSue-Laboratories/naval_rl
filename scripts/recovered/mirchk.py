import sys, numpy as np
sys.path.insert(0,'.')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
cls=sys.argv[1] if len(sys.argv)>1 else 'battleship'
cfg=MatchConfig(fire_chance=0.0, detonation_chance=0.0, part_damage=False, spawn_margin=300.0, intercept_p=1.0)
env=NavalParallelEnv(cfg, record_replays=False)
obs,_=env.reset(seed=3, options={"classes":{"ship_0":cls,"ship_1":cls}})
rng=np.random.default_rng(0)
from naval.env import ACTION_SHAPE
for t in range(300):
    a=rng.integers(0,ACTION_SHAPE)
    obs,*_=env.step({"ship_0":a,"ship_1":a})
    if not env.agents: print('ended',t); break
    d=np.abs(obs["ship_0"]-obs["ship_1"])
    if d.max()>1e-3:
        idx=np.where(d>1e-3)[0]
        print('t',t,'diff idx',idx[:20], obs["ship_0"][idx[:8]], obs["ship_1"][idx[:8]]); break
else: print('symmetric 300 steps')
