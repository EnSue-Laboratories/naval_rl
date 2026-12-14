"""Training-only teacher: a 'kite' submarine (privileged world state) that
stays submerged, orbits the battleship at ~650 px (outside its 500 px sonar
/ ASW rocket reach) and fires led torpedoes from there. Behaviour-cloned
with train/bc_scripted.py (registered as --bot kite)."""
import math
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

torch.set_num_threads(2)
from naval.env import ACTION_SHAPE  # noqa: E402
from naval.scripted import _mirror_inputs, _steer, lane_clear  # noqa: E402
import train.bc_scripted as B  # noqa: E402

R = float(os.environ.get("KITE_R", "650"))


def kite(w, me, memo):
    s = w.ships[me]
    en = w.nearest_enemy(me)
    e = w.ships[en]
    n = len(ACTION_SHAPE)
    d = math.hypot(e.x - s.x, e.y - s.y)
    away = math.atan2(s.y - e.y, s.x - e.x)
    if d > R + 80:
        tx, ty = e.x, e.y
    else:
        side = memo.setdefault("side", 1.0)
        tx, ty = e.x + R * math.cos(away + 0.6 * side), e.y + R * math.sin(away + 0.6 * side)
        m = w.cfg.map_size
        if not (40 < tx < m - 40 and 40 < ty < m - 40):
            memo["side"] = -side
            tx, ty = e.x + R * math.cos(away - 0.6 * side), e.y + R * math.sin(away - 0.6 * side)
    m = w.cfg.map_size
    tx, ty = min(max(tx, 40.0), m - 40.0), min(max(ty, 40.0), m - 40.0)
    thr, turn = _steer(s, tx, ty, stop_r=10.0)
    t = d / max(w.cfg.torpedo_speed, 1e-6)
    want = math.atan2(e.y + e.vy * t - s.y, e.x + e.vx * t - s.x)
    dt_ = (want - s.turret + math.pi) % (2 * math.pi) - math.pi
    tur = 0 if dt_ > 0.03 else (2 if dt_ < -0.03 else 1)
    launch = 1 if (d < 760 and abs(dt_) < 0.15 and lane_clear(w, me, s.turret, target=en)) else 0
    return np.array([thr, turn, tur, 0, 1, launch] + [0] * (n - 6), dtype=np.int64)


def kite_env(env, me, memo):
    return _mirror_inputs(env, me, kite(env._world, me, memo))


B.BOTS["kite"] = (kite_env, "submarine")
if __name__ == "__main__":
    B.main()
