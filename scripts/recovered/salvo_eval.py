"""cruiser vs cruiser duel stats with a salvo size override."""
import sys, dataclasses, numpy as np, torch
sys.path.insert(0, 'naval_sc')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
from train.train_ppo import ActorCritic, load_compatible
ck, salvo, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
pol = ActorCritic(); load_compatible(pol, torch.load(ck, map_location='cpu', weights_only=True)['policy']); pol.eval()
cfg = dataclasses.replace(MatchConfig(), action_repeat=5, missile_salvo=salvo, vls_interval=2.5 * salvo, intercept_cooldown=float(sys.argv[4]), salvo_ripple=float(sys.argv[5]) if len(sys.argv) > 5 else 0.5)
res = {'ship_0': 0, 'ship_1': 0, None: 0}; L = []; H = []; IK = []; IL = []
for s in range(n):
    env = NavalParallelEnv(cfg, record_replays=False)
    env.reset(seed=60000 + s, options={'classes': {'ship_0': 'cruiser', 'ship_1': 'cruiser'}, 'swap_sides': bool(s % 2)})
    torch.manual_seed(s)
    while env.agents:
        o = env._obs_cache
        with torch.no_grad():
            a = {k: pol.sample(torch.tensor(o[k][None]))[0].numpy()[0] for k in ('ship_0', 'ship_1')}
        _, _, _, _, info = env.step(a)
    ev = env._world.event_log
    res[info['ship_0'].get('winner')] += 1
    L.append(sum(e['type'] == 'missile_launch' for e in ev)); H.append(sum(e['type'] == 'missile_hit' for e in ev))
    IK.append(sum(e['type'] == 'intercept_kill' for e in ev)); IL.append(sum(e['type'] == 'intercept_launch' for e in ev))
    L[-1] = (L[-1], env._step_count)
print(f'salvo {salvo}: {res}  missiles/match {np.mean([l for l,_ in L]):.1f}  hits {np.mean(H):.1f}  '
      f'interceptors {np.mean(IL):.1f} kills {np.mean(IK):.1f}  match length {np.mean([t for _,t in L])/10:.1f}s')
