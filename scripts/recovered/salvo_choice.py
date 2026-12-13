"""Which salvo sizes does a cruiser policy choose? (vs a patrol model or itself)"""
import sys, collections, numpy as np, torch, dataclasses
sys.path.insert(0, 'naval_sc')
from naval.config import MatchConfig, SALVO_OPTIONS
from naval.env import NavalParallelEnv
from train.train_ppo import ActorCritic, load_compatible
def load(p):
    m = ActorCritic(); load_compatible(m, torch.load(p, map_location='cpu', weights_only=True)['policy'], verbose=False); m.eval(); return m
pol = load(sys.argv[1]); opp_cls = sys.argv[2]; opp = load(sys.argv[3]); n = int(sys.argv[4])
cfg = dataclasses.replace(MatchConfig(), action_repeat=5)
choice = collections.Counter(); res = collections.Counter(); length = []
for s in range(n):
    env = NavalParallelEnv(cfg, record_replays=False)
    lo = {'ship_1': dict(armor=40, speed=10, turret=10, range=30, reload=10)} if opp_cls == 'patrol' else {}
    env.reset(seed=70000 + s, options={'classes': {'ship_0': 'cruiser', 'ship_1': opp_cls}, 'loadouts': lo, 'swap_sides': bool(s % 2)})
    torch.manual_seed(s)
    while env.agents:
        o = env._obs_cache
        with torch.no_grad():
            a0 = pol.sample(torch.tensor(o['ship_0'][None]))[0].numpy()[0]
            a1 = opp.sample(torch.tensor(o['ship_1'][None]))[0].numpy()[0]
        sh = env._world.ships['ship_0']
        if a0[6] > 0 and sh.vls_left <= 0 and sh.salvo_left == 0 and env._world.lock_target('ship_0'):
            choice[SALVO_OPTIONS[a0[6] - 1]] += 1
        _, _, _, _, info = env.step({'ship_0': a0, 'ship_1': a1})
    res[info['ship_0'].get('winner')] += 1; length.append(env._step_count / 10)
print('result', dict(res), 'avg length %.1fs' % np.mean(length))
print('salvo choices', dict(sorted(choice.items())))
