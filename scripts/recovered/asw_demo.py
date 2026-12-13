import sys, math, glob, numpy as np
sys.path.insert(0, 'naval_close')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
from naval.scripted import asw_hunter_env, scripted_env
env = NavalParallelEnv(MatchConfig(spawn_margin=100.0, action_repeat=1), record_replays=True, replays_dir="rep_asw_demo")
env.reset(seed=5, options={"classes": {"ship_0": "destroyer", "ship_1": "submarine"}})
w = env._world; d, sub = w.ships["ship_0"], w.ships["ship_1"]
m0 = {}; k = 0
HOLD = np.array([1,1,1,0,0,0,0]); SUBH = np.array([1,1,1,0,1,0,0])
while env.agents:
    a0 = asw_hunter_env(env, "ship_0", m0)
    # demo: at t>25 s, steer straight over the sub and drop charges
    if w.t > 25:
        a0 = a0.copy()
        bx = math.atan2(sub.y - d.y, sub.x - d.x); dh = (bx - d.heading + math.pi) % (2*math.pi) - math.pi
        a0[1] = 0 if dh > 0.05 else (2 if dh < -0.05 else 1)
        if env._mirror.get("ship_0"): a0[1] = 2 - a0[1]
        sx = d.x - math.cos(d.heading) * d.hull_half_len; sy = d.y - math.sin(d.heading) * d.hull_half_len
        a0[6] = 2 if math.hypot(sub.x - sx, sub.y - sy) < 60 else a0[6]
    env.step({"ship_0": a0, "ship_1": SUBH}); k += 1
print(k, [(e['type']) for e in w.event_log if e['type'] in ('ping','asw_rocket','depth_charge','depth_charge_burst','asw_rocket_burst')][:30])
env.close() if hasattr(env, "close") else None
