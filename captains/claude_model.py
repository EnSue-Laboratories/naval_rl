"""Claude (Opus) model captain — MODEL_WAR_SPEC.md wrapper.

Match-time logic is only: build input tensors (raw obs, fleet stacking by
slot, own-obs history t-1 / t-3, own previous action one-hot, slot one-hot,
alive flags, time fraction), run one shared MLP per ship, take argmax per
action head. No hand-written tactics.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OBS = 245
N = 7
HEADS = (3, 3, 3, 5, 2, 2, 8)
NA = sum(HEADS)
HIST = (1, 3)                     # own-obs history offsets (calls back)
TIMEOUT_STEPS = 1200.0
IN_DIM = OBS * (1 + len(HIST)) + N * OBS + N + N + NA + 1
WDIR = Path(__file__).resolve().parent.parent / "models" / "claude"


class Net(nn.Module):
    def __init__(self, hid=512):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(IN_DIM, hid), nn.LayerNorm(hid), nn.GELU(),
            nn.Linear(hid, hid), nn.GELU(),
            nn.Linear(hid, hid), nn.GELU())
        self.pi = nn.Linear(hid, NA)
        self.v = nn.Linear(hid, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


def features(hist_obs, fleet, alive, prev_act_oh, tfrac):
    """hist_obs: list of [N,OBS] arrays for offsets (0,)+HIST; fleet: [N,OBS];
    alive: [N]; prev_act_oh: [N,NA]; tfrac: float -> [N, IN_DIM] (one row per slot)."""
    rows = [hist_obs[0]] + list(hist_obs[1:])
    flat = np.broadcast_to(fleet.reshape(1, -1), (N, N * OBS))
    al = np.broadcast_to(alive.reshape(1, -1), (N, N))
    return np.concatenate(rows + [flat, al, np.eye(N, dtype=np.float32), prev_act_oh,
                                  np.full((N, 1), tfrac, np.float32)], axis=1).astype(np.float32)


def split_argmax(logits):
    out, k = [], 0
    for h in HEADS:
        out.append(logits[..., k:k + h].argmax(-1))
        k += h
    return np.stack(out, -1)


def onehot(acts):
    """acts [N,7] ints -> [N,NA]"""
    oh = np.zeros((acts.shape[0], NA), np.float32)
    k = 0
    for j, h in enumerate(HEADS):
        oh[np.arange(acts.shape[0]), k + acts[:, j]] = 1.0
        k += h
    return oh


class Captain:
    def __init__(self, side, ship_ids, rng, info, weights=None, net=None, sample=False):
        torch.set_num_threads(1)
        self.sample = sample
        self.ids = list(ship_ids)
        self.rng = rng
        if net is None:
            net = Net()
            sd = torch.load(weights or (WDIR / "policy.pt"), map_location="cpu")
            net.load_state_dict(sd)
        self.net = net.eval()
        self.past = []                              # own fleet obs, newest last
        self.prev = np.zeros((N, 7), np.int64)
        self.prev[:, :] = (1, 1, 1, 0, 0, 0, 0)
        self.steps = 0

    def act(self, obs_by_ship):
        fleet = np.zeros((N, OBS), np.float32)
        alive = np.zeros(N, np.float32)
        for i, a in enumerate(self.ids):
            if a in obs_by_ship:
                fleet[i] = obs_by_ship[a]
                alive[i] = 1.0
        self.past.append(fleet)
        if len(self.past) > max(HIST) + 1:
            self.past.pop(0)
        hist = [self.past[max(0, len(self.past) - 1 - k)] for k in (0,) + HIST]
        x = features(hist, fleet, alive, onehot(self.prev), self.steps / TIMEOUT_STEPS)
        with torch.no_grad():
            logits, _ = self.net(torch.from_numpy(x))
        lg = logits.numpy()
        if self.sample:                              # training-time exploration only
            lg = lg + self.rng.gumbel(size=lg.shape)
        acts = split_argmax(lg)
        self.prev = acts.astype(np.int64)
        self.steps += 1
        return {a: acts[i].tolist() for i, a in enumerate(self.ids) if a in obs_by_ship}
