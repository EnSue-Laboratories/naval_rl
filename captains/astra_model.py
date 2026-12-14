"""Astra fleet policy. All submodules are trained in modelwar/."""
from pathlib import Path

import numpy as np
import torch
from torch import nn


def mlp(d, out, *widths):
    layers = []
    for w in widths:
        layers.extend((nn.Linear(d, w), nn.SiLU()))
        d = w
    return nn.Sequential(*layers, nn.Linear(d, out))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        # Cross-ship attention over primary observations. Keys and values
        # are trained separately with auxiliary supervision.
        self.value = nn.Linear(14, 8)
        self.key = mlp(12, 1, 48, 48)
        self.axis = mlp(4, 2, 48, 48)
        self.route = mlp(13, 4, 128, 128, 96)
        self.station = mlp(13, 4, 80, 80)
        self.helm = mlp(13, 6, 96, 96, 64)
        self.rotate = mlp(6, 3, 48, 48)
        self.trigger = mlp(11, 9, 96, 96, 64)
        self.command = mlp(5, 8, 48, 48)
        self.local = mlp(10, 12, 64, 64)
        self.wing = mlp(2, 8, 48, 48)
        self.other = mlp(4, 8, 32)

    def forward(self, obs, clock, slot):
        # Input rows are in fixed spawn order, column 245 = alive.
        b = obs[3:4]
        o = obs[[3, 1, 5, 0, 6]]
        val = self.value(torch.cat((o[:, :4], b[:, :2].expand(5, -1),
                                    o[:, 13:19], o[:, [179, 12]]), 1))
        key = self.key(torch.cat((o[:, :2], b[:, :2].expand(5, -1),
                                  o[:, 13:15], o[:, [12, 127, 179, 171, 245, 170]]), 1))
        context = torch.softmax(key.T, 1) @ val
        axis = self.axis(b[:, [4, 5, 8, 9]])
        plan = self.route(torch.cat((context[:, :4], context[:, 6:8], axis,
                                     b[:, :2], b[:, [7, 234]], clock), 1))
        rot = self.rotate(torch.cat((axis, context[:, :2], context[:, 7:8], clock.clip(0, .5)), 1))
        shot = self.trigger(torch.cat((axis, context,
                                       b[:, 108:109]), 1))
        cmd = self.command(torch.cat((clock, b[:, [232, 233, 234, 108]]), 1))

        f = obs[[0, 1, 2, 4, 5, 6]]
        goals = self.station(torch.cat((f[:, :2], b[:, :4].expand(6, -1),
                                        b[:, 245:].expand(6, -1), slot), 1))
        motion = torch.cat((goals[:3], plan, goals[3:]), 0)
        helm = self.helm(torch.cat((motion, obs[:, 2:6], obs[:, [169, 170, 171, 172, 174]]), 1))
        loc = self.local(f[:, [19, 20, 21, 12, 127, 169, 170, 172, 174, 136]])
        wing = self.wing(torch.cat((clock.expand(2, 1), slot[[1, 4], 4:5]), 1))
        other = self.other(f[:, [169, 172, 174, 127]])
        extra = torch.cat((other[:1], wing[:1], other[2:3], cmd, other[3:4],
                           wing[1:], other[5:]), 0)
        low = torch.cat((loc[:3], torch.cat((rot, shot), 1), loc[3:]), 0)
        logits = torch.cat((helm, low, extra), 1)
        return logits


class Captain:
    def __init__(self, side, ship_ids, rng, info):
        torch.set_num_threads(1)
        self.ids = tuple(ship_ids)
        with torch.random.fork_rng(devices=[]):
            self.net = Policy()
        path = Path(__file__).resolve().parent.parent / "models" / "astra" / "fleet.pt"
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.eval()
        self.obs = np.zeros((7, 246), np.float32)
        self.slot = torch.eye(6)
        self.step = 0

    @torch.inference_mode()
    def act(self, obs_by_ship):
        self.obs.fill(0)
        for i, ship in enumerate(self.ids):
            if ship in obs_by_ship:
                self.obs[i, :245] = obs_by_ship[ship]
                self.obs[i, 245] = 1.
        t = torch.tensor([[self.step / 100.]])
        self.step += 1
        z = self.net(torch.from_numpy(self.obs), t, self.slot)
        a = torch.stack([h.argmax(1) for h in z.split((3, 3, 3, 5, 2, 2, 8), 1)], 1).tolist()
        return {s: a[i] for i, s in enumerate(self.ids) if s in obs_by_ship}
