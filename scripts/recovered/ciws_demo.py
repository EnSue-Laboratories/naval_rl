"""Find seeds where the cruiser's CIWS kills shells: cruiser model vs a patrol model.
usage: python ciws_demo.py CRUISER.pt PATROL.pt N [--no-missiles] [--margin M] [--out DIR]"""
import sys, json, argparse, collections, numpy as np, torch, dataclasses
sys.path.insert(0, 'naval_sc')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
from train.train_ppo import ActorCritic, load_compatible
ap = argparse.ArgumentParser(); ap.add_argument('cru'); ap.add_argument('pat'); ap.add_argument('n', type=int)
ap.add_argument('--no-missiles', action='store_true'); ap.add_argument('--margin', type=float, default=100.0)
ap.add_argument('--out', default='rep_demo'); ap.add_argument('--seed-base', type=int, default=80000)
a = ap.parse_args()
def load(p):
    ck = torch.load(p, map_location='cpu', weights_only=True)
    m = ActorCritic(); load_compatible(m, ck['policy'], verbose=False); m.eval(); return m, ck
pol, _ = load(a.cru); opp, ock = load(a.pat)
lo = (ock.get('config') or ock.get('args') or {}).get('loadout') if isinstance(ock, dict) else None
cfg = dataclasses.replace(MatchConfig(), action_repeat=5, spawn_margin=a.margin)
tot = collections.Counter()
for s in range(a.n):
    seed = a.seed_base + s
    env = NavalParallelEnv(cfg, record_replays=True, replays_dir=a.out)
    env.reset(seed=seed, options={'classes': {'ship_0': 'cruiser', 'ship_1': 'patrol'},
              'loadouts': {'ship_1': dict(armor=40, speed=10, turret=10, range=30, reload=10)},
              'names': {'ship_1': 'goz3'}})
    torch.manual_seed(seed)
    while env.agents:
        o = env._obs_cache
        with torch.no_grad():
            a0 = pol.sample(torch.tensor(o['ship_0'][None]))[0].numpy()[0]
            a1 = opp.sample(torch.tensor(o['ship_1'][None]))[0].numpy()[0]
        if a.no_missiles: a0[6] = 0
        _, _, _, _, info = env.step({'ship_0': a0, 'ship_1': a1})
    ev = env._world.event_log
    c = collections.Counter(e['type'] for e in ev)
    p1shells = sum(e['type'] == 'fire' and e['agent'] == 'ship_1' for e in ev)
    tot.update({'shells_by_patrol': p1shells, 'ciws_fire': c['ciws_fire'], 'ciws_kill': c['ciws_kill']})
    print(seed, info['ship_0'].get('winner'), info['ship_0'].get('reason'), f"{env._world.t:.1f}s",
          'patrol shells', p1shells, 'ciws', c['ciws_fire'], c['ciws_kill'], 'missiles', c['missile_launch'])
print(dict(tot))
