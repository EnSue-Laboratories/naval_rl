"""Random-vs-random match with part damage forced up for a viewer check."""
import os, sys, json
sys.path.insert(0, 'naval_rl')
import numpy as np, dataclasses
import naval.world as W
from naval.config import MatchConfig
from naval.env import NavalParallelEnv, ACTION_SHAPE
for k in W.PART_CHANCE: W.PART_CHANCE[k] = 0.4
cfg = dataclasses.replace(MatchConfig(), spawn_margin=330, action_repeat=5)
env = NavalParallelEnv(cfg, record_replays=True, replays_dir='recs_pd'); env.reset(seed=4)
rng = np.random.default_rng(4)
def aim(me):
    w = env._world; s = w.ships[me]; e = next(x for k, x in w.ships.items() if k != me)
    import math
    d = math.hypot(e.x-s.x, e.y-s.y); want = math.atan2(e.y-s.y, e.x-s.x)
    diff = (want - s.turret + math.pi) % (2*math.pi) - math.pi
    lv = int(np.argmin([abs(r-d) for r in s.shell_ranges]))
    return np.array([1, 1, 0 if diff > 0.05 else (2 if diff < -0.05 else 1), lv, 1])
while env.agents:
    env.step({'ship_0': aim('ship_0'), 'ship_1': aim('ship_1')})
print(env.last_replay_path)
