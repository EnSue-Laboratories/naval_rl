"""Claude (Opus) sub duelist: the PPO actor network, sampled. obs -> net -> action only."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from naval.env import ACTION_SHAPE, OBS_DIM_V10 as OBS_DIM   # trained on the 245-dim obs

MODEL = Path(__file__).resolve().parent.parent / "models" / "claude_sub" / "policy.pt"


class _Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(OBS_DIM, 256), nn.Tanh(),
                                   nn.Linear(256, 256), nn.Tanh(), nn.LayerNorm(256))
        self.policy_heads = nn.ModuleList(nn.Linear(256, n) for n in ACTION_SHAPE)


class Duelist:
    def __init__(self, ship_class, rng):
        torch.set_num_threads(1)
        self.rng = rng
        self.net = _Actor()
        sd = torch.load(MODEL, map_location="cpu", weights_only=True)["policy"]
        self.net.load_state_dict({k: v for k, v in sd.items()
                                  if k.startswith(("trunk.", "policy_heads."))})
        self.net.eval()

    def act(self, obs):
        with torch.no_grad():
            h = self.net.trunk(torch.as_tensor(np.asarray(obs, np.float32)[:OBS_DIM])[None])
            out = []
            for head in self.net.policy_heads:
                p = torch.softmax(head(h)[0].double(), -1).numpy()
                out.append(self.rng.choice(len(p), p=p / p.sum()))
        return np.array(out, dtype=np.int64)
