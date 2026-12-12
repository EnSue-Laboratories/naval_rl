import sys, math, dataclasses, numpy as np
sys.path.insert(0, '.')
sys.argv=[sys.argv[0]]+sys.argv[1:]
from naval.config import MatchConfig
from naval.env import NavalParallelEnv, ACTION_SHAPE
from naval.world import HOLD_ACTION
exec(open('../scripted.py').read().split('for margin')[0].split('from naval.env')[1].split('\n',1)[1])
def run(rep, opp, n=20, hold=1, sp=180, spl=20, margin=380, th=120, tp=4):
    cfg=dataclasses.replace(MatchConfig(), spawn_margin=margin, action_repeat=rep, shell_speed=sp, splash_radius=spl, base_thrust=th, thrust_per_speed_pt=tp)
    w=0; hits=fires=0; spd=[]
    for seed in range(n):
        env=NavalParallelEnv(cfg,record_replays=False); env.reset(seed=seed); rng=np.random.default_rng(seed+7)
        k=0
        while env.agents:
            if k%hold==0: a1=rng.integers(0,ACTION_SHAPE)
            k+=1
            if opp=='static': a1=np.array(HOLD_ACTION)
            if opp=='drift': a1[4]=0
            _,_,_,_,info=env.step({'ship_0':scripted(env._world,'ship_0'),'ship_1':a1})
            e=env._world.ships['ship_1']; spd.append(math.hypot(e.vx,e.vy))
        w+=info['ship_0']['winner']=='ship_0'
        for ev in env._world.event_log:
            if ev['type']=='fire' and ev['agent']=='ship_0': fires+=1
            if ev['type']=='hit' and ev['by']=='ship_0': hits+=1
    print('thrust',th,tp,'margin',margin,'sp',sp,'splash',spl,'hold',hold,'wins',w,'/',n,'fires',fires,'hits',hits,'opp mean speed',round(np.mean(spd),1))
for m in (380,100): run(5,'random',sp=500,spl=25,margin=m,th=90,tp=3)
