"""Scripted 狗子号 (perfect turret tracking, fire when aligned) vs random /
cruiser6 cruiser: the ceiling a trained policy could reach.
usage: bb_script.py OPP(random|ckpt) N [key=val cfg/class overrides]"""
import sys, math, dataclasses, numpy as np, torch
sys.path.insert(0, 'naval_sc')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv, ACTION_SHAPE
import naval.ships as ships
sys.argv.pop(0); opp = sys.argv.pop(0); N = int(sys.argv.pop(0))
over = dict(kv.split('=') for kv in sys.argv)
bb = ships.BATTLESHIP
if 'reload' in over:
    bb = dataclasses.replace(bb, gun=dataclasses.replace(bb.gun, reload_s=float(over['reload'])))
ships.SHIP_CLASSES['battleship'] = bb
cfg = MatchConfig(shaping=False, action_repeat=1)
pol = None
if opp != 'random':
    sys.path.insert(0, 'naval_sc/scripts'); from eval_policy import load_policy
    pol = load_policy(opp)
def scripted(w):
    s = w.ships['ship_0']; e = w.ships['ship_1']
    b = math.atan2(e.y - s.y, e.x - s.x)
    d = (b - s.turret + math.pi) % (2 * math.pi) - math.pi
    tin = 1 if abs(d) < s.turret_rate * cfg.dt else (0 if d > 0 else 2)
    fire = 1 if abs(d) < 0.03 else 0
    # sail broadside-ish: keep the enemy ~70 deg off the bow
    hd = (b - s.heading + math.pi) % (2 * math.pi) - math.pi
    turn = 1 if abs(abs(hd) - 1.2) < 0.1 else (0 if (hd > 0) == (abs(hd) > 1.2) else 2)
    return np.array([2, turn, tin, 0, fire, 1, 2])
wins = {"ship_0": 0, "ship_1": 0, None: 0}; hits = []
for seed in range(N):
    env = NavalParallelEnv(cfg, record_replays=False)
    env.reset(seed=seed, options={"classes": {"ship_0": "battleship", "ship_1": "cruiser"}})
    rng = np.random.default_rng(seed + 99); k = 0; a1 = None
    while env.agents:
        if k % 5 == 0:
            if pol is None: a1 = rng.integers(0, ACTION_SHAPE)
            else:
                with torch.no_grad():
                    a, _ = pol.sample(torch.tensor(env._obs_cache['ship_1'][None], dtype=torch.float32))
                a1 = a.numpy()[0]
        k += 1
        _, _, _, _, info = env.step({'ship_0': scripted(env._world), 'ship_1': a1})
    wins[info['ship_0']['winner']] += 1
    hits.append(sum(e['type'] == 'hit' and e['by'] == 'ship_0' and 'battery' not in e and not e.get('weapon') for e in env._world.event_log))
print(opp.split('/')[-1], over, 'BB wins', wins['ship_0'], 'cruiser', wins['ship_1'], 'draw', wins[None], '| main hits/match', np.mean(hits))
