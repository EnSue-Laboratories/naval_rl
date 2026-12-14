import sys, numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "duel")
import kite_bc as K
import scripts.duel_match as M
torch.set_num_threads(1)
bb = sys.argv[1]
tally = {}
for seed in range(4000, 4006):
  for swap in (False, True):
    env = M.make_env()
    side = M.load_side(bb, "battleship", np.random.default_rng(seed))
    obs, _ = env.reset(seed=seed, options={"classes": dict(M.CLS), "swap_sides": swap, "gap": 600})
    memo = {}; k = 0; acts = {}
    while env.agents:
        if k % 5 == 0:
            if "ship_0" in env.agents: acts["ship_0"] = K.kite_env(env, "ship_0", memo)
            if "ship_1" in env.agents: acts["ship_1"] = side.act(obs["ship_1"])
        obs, *_ = env.step({a: acts[a] for a in env.agents}); k += 1
    s0, s1 = env._world.ships["ship_0"], env._world.ships["ship_1"]
    print(seed, swap, round(env._world.t), "sub", round(s0.hp), "bb", round(s1.hp), flush=True)
