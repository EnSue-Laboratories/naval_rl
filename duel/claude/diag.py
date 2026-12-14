import sys, math, numpy as np, torch
sys.path.insert(0, ".")
import scripts.duel_match as M
torch.set_num_threads(1)
sub, bb = sys.argv[1], sys.argv[2]
for seed in (5, 6):
    env = M.make_env()
    sides = {"ship_0": M.load_side(sub, "submarine", np.random.default_rng(seed)),
             "ship_1": M.load_side(bb, "battleship", np.random.default_rng(seed + 1))}
    obs, _ = env.reset(seed=seed, options={"classes": dict(M.CLS), "swap_sides": False, "gap": 600})
    k = 0; acts = {}
    while env.agents:
        if k % 5 == 0:
            for a in env.agents:
                acts[a] = sides[a].act(obs[a]) if sides[a] != "scripted" else None
        obs, *_ = env.step({a: acts[a] for a in env.agents}); k += 1
        if k % 30 == 0:
            s0, s1 = env._world.ships["ship_0"], env._world.ships["ship_1"]
            print(seed, round(env._world.t), "d", round(math.hypot(s0.x-s1.x, s0.y-s1.y)),
                  "sub", round(s0.hp), getattr(s0, "submerged", "?"), round(s0.speed, 1) if hasattr(s0, "speed") else "", "bb", round(s1.hp), "acts", acts.get("ship_0"))
