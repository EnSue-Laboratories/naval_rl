import sys, math, numpy as np
sys.path.insert(0, 'naval_sc')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
for seed in range(4):
    env = NavalParallelEnv(MatchConfig(shaping=False), record_replays=False)
    env.reset(seed=seed, options={"classes": {"ship_0": "battleship", "ship_1": "cruiser"}})
    w = env._world; s0 = w.ships['ship_0']; e = w.ships['ship_1']
    print('reload_t', s0.reload_t, 'reload', s0.reload_time, 'dist', math.hypot(e.x-s0.x, e.y-s0.y), 'turret', s0.turret, s0.heading)
    for k in range(20):
        env.step({"ship_0": np.array([1,1,1,0,1,0,0]), "ship_1": np.array([1,1,1,0,0,0,0])})
    print([ (ev['type'], round(ev.get('miss_dist') or 0)) for ev in w.event_log if ev['type'] in ('hit','miss','ciws_kill')][:14], 'first fire tick', next((i for i,ev in enumerate(w.event_log) if ev['type']=='fire'), None))
