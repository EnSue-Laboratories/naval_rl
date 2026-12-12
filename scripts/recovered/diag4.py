import sys, math, dataclasses, numpy as np, torch
sys.path.insert(0,'naval_rl')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv, ACTION_SHAPE
from train.train_ppo import ActorCritic
pol=ActorCritic(); pol.load_state_dict(torch.load(sys.argv[1],weights_only=True)['policy']); pol.eval()
cfg=dataclasses.replace(MatchConfig(), action_repeat=5)
rows=[]
for seed in range(48):
    env=NavalParallelEnv(cfg,record_replays=False); env.reset(seed=90000+seed); rng=np.random.default_rng(seed); torch.manual_seed(seed)
    first_det=None; det=0; n=0; dists=[]
    while env.agents:
        o=env._obs_cache['ship_0']
        if o[12]>0 and first_det is None: first_det=env._world.t
        det+=o[12]>0; n+=1
        s,e=env._world.ships['ship_0'],env._world.ships['ship_1']; dists.append(math.hypot(e.x-s.x,e.y-s.y))
        with torch.no_grad(): a0=pol.sample(torch.tensor(o[None]))[0].numpy()[0]
        _,_,_,_,info=env.step({'ship_0':a0,'ship_1':rng.integers(0,ACTION_SHAPE)})
    w=env._world
    fires=sum(1 for e in w.event_log if e['type']=='fire' and e['agent']=='ship_0')
    hits=sum(1 for e in w.event_log if e['type']=='hit' and e['by']=='ship_0')
    md=[e['miss_dist'] for e in w.event_log if e['type']=='miss' and e.get('agent')=='ship_0' and e.get('miss_dist') is not None]
    lo=env._loadouts['ship_0'].as_dict(); hp1=w.ships['ship_1'].max_hp
    rows.append((info['ship_0'].get('winner')=='ship_0', first_det, det/n, fires, hits, np.median(md) if md else -1, min(dists), lo['range'], lo['speed'], hp1))
import collections
for win in (True, False):
    r=[x for x in rows if x[0]==win]
    if not r: continue
    print('WIN' if win else 'DRAW', len(r))
    print('  first detect s: median', np.median([x[1] if x[1] is not None else 999 for x in r]), ' never', sum(x[1] is None for x in r))
    print('  frac time detected', round(np.mean([x[2] for x in r]),2), ' fires', round(np.mean([x[3] for x in r]),1), ' hits', round(np.mean([x[4] for x in r]),1), ' median miss', round(np.median([x[5] for x in r if x[5]>=0]),1))
    print('  min dist', round(np.median([x[6] for x in r]),1), ' range pts', round(np.mean([x[7] for x in r]),1), ' speed pts', round(np.mean([x[8] for x in r]),1), ' enemy maxhp', round(np.mean([x[9] for x in r]),1))
