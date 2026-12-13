import sys, math, dataclasses, numpy as np, torch
sys.path.insert(0,'naval_main')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv, ACTION_SHAPE
from train.train_ppo import ActorCritic
pol=ActorCritic(); pol.load_state_dict(torch.load(sys.argv[1],weights_only=True)['policy']); pol.eval()
cfg=dataclasses.replace(MatchConfig(), action_repeat=5)
blind=seen=0
for seed in range(24):
    env=NavalParallelEnv(cfg,record_replays=False); env.reset(seed=70000+seed); rng=np.random.default_rng(seed); torch.manual_seed(seed)
    while env.agents:
        o=env._obs_cache['ship_0']; vis=o[12]>0
        with torch.no_grad(): a0=pol.sample(torch.tensor(o[None]))[0].numpy()[0]
        n0=sum(1 for e in env._world.event_log if e['type']=='fire' and e['agent']=='ship_0')
        env.step({'ship_0':a0,'ship_1':rng.integers(0,ACTION_SHAPE)})
        n1=sum(1 for e in env._world.event_log if e['type']=='fire' and e['agent']=='ship_0')
        if n1>n0:
            if vis: seen+=1
            else: blind+=1
print('salvos with enemy in sight',seen//2 if False else seen,'blind',blind,'blind share',round(blind/max(1,blind+seen),3))
