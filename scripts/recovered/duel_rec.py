import sys, dataclasses, torch, numpy as np
sys.path.insert(0, 'naval_close'); sys.path.insert(0, 'naval_close/scripts')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
import class_matrix as CM
import os
OC=os.environ.get("OPP_CLS","battleship")
bb = {"src": os.environ.get("OPP","naval_sc/models/battleship_v2b.pt"), "cls": OC, "lo": None}
sb = {"src": os.environ.get("SUB","naval_sc/models/x7_submarine.pt"), "cls": "submarine", "lo": None}
gap, timeout = float(sys.argv[1]), float(sys.argv[2])
for k in range(int(sys.argv[3])):
    seed, swap = 95000 + k, bool(k % 2)
    cfg = dataclasses.replace(MatchConfig(), timeout_s=timeout)
    env = NavalParallelEnv(cfg, record_replays=True, replays_dir=os.environ.get("RD","rep_duel"))
    sp = {"ship_0": bb, "ship_1": sb}
    torch.manual_seed(seed * 2 + int(swap)); rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed, options={"classes": {"ship_0": OC, "ship_1": "submarine"}, "swap_sides": swap, "gap": gap})
    memos = {"ship_0": {}, "ship_1": {}}
    while env.agents:
        acts = {a: CM._act(env, a, sp[a], obs, memos[a], rng) for a in sp}
        obs, _, _, _, info = env.step(acts)
    print(seed, info["ship_0"].get("winner"), round(env._world.t, 1), flush=True)
