import sys, os, dataclasses, torch, numpy as np, json, glob
sys.path.insert(0, 'naval_close'); sys.path.insert(0, 'naval_close/scripts')
import naval.ships as S
S.SHIP_CLASSES["target"] = dataclasses.replace(S.TARGET, max_hp=1_000_000.0, top_speed_kn=0.01, turn_rate=0.0,
    display_name="浮标靶", en_name="Buoy", hull_half_len=20.0, hull_beam=12.0, draw_half_len=20.0, draw_beam=12.0)
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
import class_matrix as CM
cls, src, gap, timeout, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
RD = os.environ.get("RD", "rep_buoy") + "/" + cls
cfg = dataclasses.replace(MatchConfig(), timeout_s=timeout)
env = NavalParallelEnv(cfg, record_replays=True, replays_dir=RD)
sp = {"ship_0": {"src": src, "cls": cls, "lo": None}, "ship_1": {"src": "scripted", "cls": "target", "lo": None}}
torch.manual_seed(seed); rng = np.random.default_rng(seed)
obs, _ = env.reset(seed=seed, options={"classes": {"ship_0": cls, "ship_1": "target"}, "gap": gap})
memos = {"ship_0": {}, "ship_1": {}}
while env.agents:
    acts = {a: CM._act(env, a, sp[a], obs, memos[a], rng) for a in sp}
    obs, _, _, _, info = env.step(acts)
w = env._world
print(cls, "buoy hp", round(w.ships["ship_1"].hp), "dmg", round(1e6 - w.ships["ship_1"].hp), "t", round(w.t, 1))
