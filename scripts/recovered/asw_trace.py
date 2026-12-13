import sys, math
sys.path.insert(0, 'naval_close')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
from naval.scripted import asw_hunter_env, scripted_env
gap=float(sys.argv[1]) if len(sys.argv)>1 else 400
env = NavalParallelEnv(MatchConfig(spawn_margin=(1000-gap)/2), record_replays=False)
env.reset(seed=70000, options={"classes": {"ship_0": "destroyer", "ship_1": "submarine"}})
w=env._world; m0, m1 = {}, {}
k=0
while env.agents:
    a0 = asw_hunter_env(env, "ship_0", m0); a1 = scripted_env(env, "ship_1", m1)
    env.step({"ship_0": a0, "ship_1": a1}); k+=1
    d, s = w.ships["ship_0"], w.ships["ship_1"]
    if k % 10 == 0:
        print(f"t={w.t:5.1f} d={math.hypot(d.x-s.x,d.y-s.y):6.1f} hp {d.hp:5.0f}/{s.hp:5.0f} see={w.can_see('ship_0','ship_1')} a0={list(a0)} torps={len(w.torpedoes)} sub={s.submerged}")
for e in w.event_log:
    if e['type'] in ('hit','sink','ping','depth_charge','asw_rocket','torpedo_launch'): print(round(e.get('t',0),1), e)
