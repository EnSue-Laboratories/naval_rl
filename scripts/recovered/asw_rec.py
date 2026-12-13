import sys, torch, json, glob
sys.path.insert(0, 'naval_close')
from naval.config import MatchConfig
from naval.env import NavalParallelEnv
from naval.scripted import asw_hunter_env
from train.train_ppo import ActorCritic, load_compatible
net = ActorCritic(); load_compatible(net, torch.load("naval_sc/models/submarine3.pt", map_location="cpu", weights_only=True)["policy"], verbose=False); net.eval()
for k, swap in [(0, False), (1, True), (2, False), (3, True), (4, False), (5, True)]:
    env = NavalParallelEnv(MatchConfig(spawn_margin=300.0), record_replays=True, replays_dir="rep_ddvid")
    o, _ = env.reset(seed=71000 + k, options={"classes": {"ship_0": "destroyer", "ship_1": "submarine"}, "swap_sides": swap})
    torch.manual_seed(k); m0 = {}
    while env.agents:
        a0 = asw_hunter_env(env, "ship_0", m0)
        with torch.no_grad():
            a1, _ = net.sample(torch.tensor(o["ship_1"][None], dtype=torch.float32))
        o, r, _, _, info = env.step({"ship_0": a0, "ship_1": a1.numpy()[0]})
    print(k, info["ship_0"].get("winner"), round(env._world.t, 1))
