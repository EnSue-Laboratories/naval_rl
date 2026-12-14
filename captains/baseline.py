"""Baseline fleet captain (reference opponent, see CAPTAIN_SPEC.md).

Deliberately simple, per-ship rules from the observation only:
gunships close to ~80 % of gun range and shoot the primary enemy, launch
small missile salvos when locked; 柯基号 pings / rockets submerged subs;
猫猫号 stays submerged and torpedoes what it sees; 狗粮袋子号 follows the
battleship. No coordination, no nukes, no smoke.
"""
from __future__ import annotations

import math

import numpy as np

R = 450.0                      # obs distance normaliser (cfg.radar_range)
FACTORS = (0.5, 0.625, 0.75, 0.875, 1.0)
CLASSES = ("patrol", "supply", "cruiser", "battleship", "destroyer",
           "steam", "submarine", "target")
COS35 = math.cos(math.radians(35))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def steer(o, bearing, dead=0.05):
    h = math.atan2(o[4], o[5])
    d = wrap(bearing - h)
    return (0 if d > dead else 2 if d < -dead else 1), d


class Captain:
    def __init__(self, side, ship_ids, rng, info):
        self.ids = ship_ids
        self.cls = info["classes"]
        self.rng = rng
        self.t = 0

    def act(self, obs):
        self.t += 1
        out = {}
        for a, o in obs.items():
            c = self.cls[a]
            if c == "supply":
                out[a] = self.supply(o)
            elif c == "submarine":
                out[a] = self.sub(o)
            else:
                out[a] = self.gunship(o, c)
        return out

    # ------------------------------------------------------------------
    def aim(self, o, act):
        """Train the turret on the primary enemy and pick the range level."""
        s, c = o[19], o[20]
        if c < 0:
            act[2] = 0 if s >= 0 else 2
        else:
            act[2] = 0 if s > 0.02 else 2 if s < -0.02 else 1
        maxr = o[11] * R
        d = o[21] * R
        act[3] = int(np.argmin([abs(d - maxr * f) for f in FACTORS]))
        return d, maxr, abs(math.atan2(s, c))

    def gunship(self, o, c):
        act = [1, 1, 1, 0, 0, 0, 0]
        if o[12] > 0.5:                                   # enemy in sight
            d, maxr, err = self.aim(o, act)
            sub_uw = o[185] > 0.5
            bearing = math.atan2(o[14], o[13])
            want = 0.8 * maxr
            if d > want:
                act[1], _ = steer(o, bearing)
            else:                                         # broadside-ish: turn away
                act[1], _ = steer(o, bearing + math.pi / 2)
            act[0] = 2
            if not sub_uw and err < 0.05 and d <= maxr * 1.05:
                act[4] = 1
            if c == "destroyer":
                if sub_uw and o[136] <= 0.0 and d < 600:
                    act[6] = 3                            # ASW rocket
                elif o[133] <= 0.0 and self.t % 20 == 0:
                    act[6] = 1                            # ping
            elif o[108] > 0.5 and o[107] <= 0.0 and not sub_uw:
                act[6] = 2                                # 2-missile salvo
            if c == "battleship" and o[108] > 0.5 and self.t % 10 == 0:
                act[6] = 6                                # big-missile pair
            if c == "battleship" and o[89] >= COS35 and d < 500 and not sub_uw:
                act[5] = 1
        else:
            act[0] = 2
            if o[186] > 0.5:
                act[1], _ = steer(o, math.atan2(o[188], o[187]))
            else:
                act[1], _ = steer(o, 0.0)                 # sail east (own frame)
            if c == "destroyer" and o[133] <= 0.0 and self.t % 20 == 0:
                act[6] = 1
        return act

    def sub(self, o):
        act = [1, 1, 1, 0, 1, 0, 0]                       # stay submerged
        act[0] = 2
        if o[12] > 0.5:
            d, _, _ = self.aim(o, act)
            act[3] = 0
            act[1], _ = steer(o, math.atan2(o[14], o[13]))
            if d < 700 and o[89] >= COS35 and o[185] < 0.5:
                act[5] = 1
        elif o[186] > 0.5:
            act[1], _ = steer(o, math.atan2(o[188], o[187]))
        else:
            act[1], _ = steer(o, 0.0)
        return act

    def supply(self, o):
        act = [1, 1, 1, 0, 0, 0, 0]
        best = None
        for k in range(4):
            b = 140 + 7 * k
            if o[b] < 0.5 or o[b + 1] < 0.5:
                continue
            cls = int(np.argmax(o[193 + 9 * k:193 + 9 * k + 8]))
            dist = math.hypot(o[b + 2], o[b + 3])
            key = (0 if CLASSES[cls] == "battleship" else 1, dist)
            if best is None or key < best[0]:
                best = (key, o[b + 2] * R, o[b + 3] * R)
        if best is not None:
            _, dx, dy = best
            d = math.hypot(dx, dy)
            act[1], _ = steer(o, math.atan2(dy, dx))
            act[0] = 2 if d > 100 else 0
        return act
