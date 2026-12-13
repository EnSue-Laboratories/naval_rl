import sys, importlib.util, numpy as np
sys.path.insert(0,'.')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
spec=importlib.util.spec_from_file_location("ep","scripts/eval_policy.py"); ep=importlib.util.module_from_spec(spec); spec.loader.exec_module(ep)
for swap in (False,True):
    env=NavalParallelEnv(MatchConfig(spawn_margin=350.0),record_replays=False)
    env.reset(seed=0,options={"classes":{"ship_0":"patrol","ship_1":"steam"},"swap_sides":swap})
    memo={}; hold=np.array([1,1,1,0,0,0,0])
    for k in range(100):
        if not env.agents: break
        a=ep.steam_captain_env(env,"ship_1",memo); env.step({"ship_0":hold,"ship_1":a})
        s=env._world.ships['ship_1']; e=env._world.ships['ship_0']
        if k%20==0: print(swap,k,a, round(s.x),round(s.y),round(s.heading,2),round(s.turret,2), 'reload',round(s.reload_t,1), 'd',round(np.hypot(e.x-s.x,e.y-s.y)))
    print('fires',sum(1 for e in env._world.event_log if e['type']=='fire' and e['agent']=='ship_1'))
