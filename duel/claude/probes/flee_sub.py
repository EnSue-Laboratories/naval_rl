import numpy as np
class Duelist:
    def __init__(self, c, rng): self.k = 0
    def act(self, obs):
        self.k += 1
        return np.array([2, 0 if self.k < 12 else 1, 1, 0, 1, 0, 0])
