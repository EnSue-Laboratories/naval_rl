"""Astra bb policy. Seven categorical heads on selected raw observations."""
from pathlib import Path

import numpy as np
import torch
from torch import nn


COLUMNS = [0, 1, 2, 3, 4, 5, 7, 12, 13, 14, 19, 20, 21, 108, 127, 232, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102]
HEADS = (3, 3, 3, 5, 2, 2, 8)


class Duelist:
    def __init__(self, ship_class: str, rng: np.random.Generator):
        torch.set_num_threads(1)
        self.step = 0
        self.net = nn.Sequential(
            nn.Linear(len(COLUMNS) + 1, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, sum(HEADS)),
        )
        weights = Path(__file__).resolve().parents[1] / "models" / "astra_bb" / "policy.pt"
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.net.eval()

    @torch.inference_mode()
    def act(self, obs: np.ndarray) -> np.ndarray:
        x = np.concatenate((obs[COLUMNS], np.array([self.step / 60.0], dtype=np.float32)))
        self.step += 1
        logits = self.net(torch.from_numpy(x))
        return torch.stack([head.argmax() for head in logits.split(HEADS)]).numpy()
