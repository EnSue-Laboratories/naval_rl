"""Claude duel trainer: train/train_ppo.py with the duel's timeout rule
(timeout -> higher HP fraction wins) and 2 torch threads. Usage: same
arguments as train/train_ppo.py."""
import functools
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

torch.set_num_threads(2)
import train.train_ppo as T  # noqa: E402

import dataclasses  # noqa: E402


@dataclasses.dataclass(frozen=True)
class DuelConfig(T.MatchConfig):
    timeout_hp_win: bool = True


T.MatchConfig = DuelConfig
# --- sub shaping (training only): stay outside the BB's 500 px sonar / ASW
# rocket reach, get a small per-decision survival bonus.
if os.environ.get("DUEL_SUB_SHAPE"):
    import math
    _orig_step = T.NavalParallelEnv.step
    NEAR = float(os.environ.get("DUEL_NEAR", "530"))
    NEAR_PEN = float(os.environ.get("DUEL_NEAR_PEN", "0.05"))
    ALIVE = float(os.environ.get("DUEL_ALIVE", "0.02"))

    def _step(self, actions):
        out = _orig_step(self, actions)
        obs, rew, term, trunc, info = out
        sh = self._world.ships
        s0, s1 = sh.get("ship_0"), sh.get("ship_1")
        if s0 is not None and s1 is not None and "ship_0" in rew and not s0.dead:
            d = math.hypot(s0.x - s1.x, s0.y - s1.y)
            rew["ship_0"] += ALIVE - (NEAR_PEN if d < NEAR else 0.0)
        return out
    T.NavalParallelEnv.step = _step


# --- BB sparring: "scripted" submarine opponents become the kite sub
# (duel/kite_bc.py: orbit at ~650 px, torpedoes from outside sonar range)
if os.environ.get("DUEL_KITE_OPP"):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import naval.scripted as NS
    from kite_bc import kite_env
    NS.SCRIPTED_BY_CLASS["submarine"] = kite_env


if __name__ == "__main__":
    T.main()
