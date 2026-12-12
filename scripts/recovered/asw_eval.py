"""Scripted ASW hunter (ship_0 destroyer) vs an opponent; paired sides.
usage: asw_eval.py OPP(torpsub|CKPT) OPP_CLASS GAP N"""
import sys, dataclasses, collections, torch
sys.path.insert(0, 'naval_close')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
from naval.scripted import asw_hunter_env, scripted_env
from train.train_ppo import ActorCritic, load_compatible
opp, ocls, gap, n = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
net = None
if opp != "scripted":
    net = ActorCritic(); load_compatible(net, torch.load(opp, map_location="cpu", weights_only=True)["policy"], verbose=False); net.eval()
res = collections.Counter(); ev = collections.Counter()
for k in range(n):
    for swap in (False, True):
        cfg = MatchConfig(spawn_margin=(1000 - gap) / 2)
        env = NavalParallelEnv(cfg, record_replays=False)
        o, _ = env.reset(seed=70000 + k, options={"classes": {"ship_0": "destroyer", "ship_1": ocls}, "swap_sides": swap})
        torch.manual_seed(k)
        m0, m1 = {}, {}
        while env.agents:
            a0 = asw_hunter_env(env, "ship_0", m0)
            if net is None:
                a1 = scripted_env(env, "ship_1", m1)
            else:
                with torch.no_grad():
                    a1, _ = net.sample(torch.tensor(o["ship_1"][None], dtype=torch.float32))
                a1 = a1.numpy()[0]
            o, r, _, _, info = env.step({"ship_0": a0, "ship_1": a1})
        w = info["ship_0"].get("winner")
        res["win" if w == "ship_0" else ("loss" if w == "ship_1" else "draw")] += 1
        for e in env._world.event_log:
            if e["type"] in ("ping", "depth_charge", "asw_rocket", "torpedo_launch") and e["agent"] == "ship_0":
                ev[e["type"]] += 1
            if e["type"] == "hit" and e["by"] == "ship_0":
                ev["hit_" + str(e.get("weapon") or e.get("battery", "gun"))] += 1
print(opp.split('/')[-1], ocls, "gap", gap, dict(res), {k: round(v / (2 * n), 1) for k, v in ev.items()})
