import sys; sys.path.insert(0, sys.argv[1])
import numpy as np
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
H=np.array([1,1,1,0,0,0,0])
env=NavalParallelEnv(MatchConfig(fire_chance=0,detonation_chance=0,part_damage=False,ciws_surface_range=0.0,ciws_p=1.0),record_replays=False,agents=["k","c"])
env.reset(seed=3,options={"classes":{"k":"skiff","c":"cruiser"},"teams":{"k":1,"c":0},"spawns":{"k":((500.0,500.0),0.0),"c":((500.0,610.0),0.0)},"wind":0.0})
w=env._world; w.ships["k"].ak_t=-1e9
for i in range(20):
    env._tick({"k":H,"c":H})
    for sh in w.shells: print(i, sh.battery, round(sh.x),round(sh.y), round(sh.tx),round(sh.ty), sh.ciws_engaged)
print([e for e in w.event_log if e["type"] not in ("fire",)][:6], w.ships["c"].ciws_left)
