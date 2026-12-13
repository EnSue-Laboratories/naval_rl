import sys, dataclasses, numpy as np, torch
sys.path.insert(0,'naval_rl')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv, ACTION_SHAPE
from naval.world import HOLD_ACTION
from train.train_ppo import ActorCritic
pol=ActorCritic(); pol.load_state_dict(torch.load(sys.argv[1],weights_only=True)['policy']); pol.eval()
cfg=dataclasses.replace(MatchConfig(), spawn_margin=380, action_repeat=5)
for opp in ('static','drift','random'):
    fires=hits=wins=0; md=[]
    for seed in range(16):
        env=NavalParallelEnv(cfg,record_replays=False); env.reset(seed=seed); rng=np.random.default_rng(seed)
        while env.agents:
            with torch.no_grad(): a0,_=pol.sample(torch.tensor(env._obs_cache['ship_0'][None]))
            a1=rng.integers(0,ACTION_SHAPE)
            if opp=='static': a1=np.array(HOLD_ACTION)
            if opp=='drift': a1[4]=0
            _,_,_,_,info=env.step({'ship_0':a0.numpy()[0],'ship_1':a1})
        wins+=info['ship_0'].get('winner')=='ship_0'
        for e in env._world.event_log:
            if e.get('agent')=='ship_0' and e['type']=='fire': fires+=1
            if e['type']=='hit' and e['by']=='ship_0': hits+=1
            if e['type']=='miss' and e.get('agent')=='ship_0' and e.get('miss_dist') is not None: md.append(e['miss_dist'])
    print(sys.argv[1][-12:],opp,'wins',wins,'/16 fires',fires,'hits',hits,'median miss',round(float(np.median(md)),1) if md else None)
