"""Claude (Opus) fleet captain.

Doctrine: form a tight group round 狗子号 at a holding point near home
(interceptors, Phalanx and the supply ship's heal all overlap), and let the
enemy come. Cruisers open with full 90-missile ripple salvos (their satellite
locks anything on the map), 狗子号 adds big-missile pairs, medium salvos, 406s
and torpedoes. When the enemy battleship gets within 1100 px the escorts
spread out behind the flagship (406 splash; its nearest target becomes our
1500-HP flagship under the heal). Corgis ping and ASW-rocket submarines but
hold fire near our own sub; 猫猫号 lurks 280 px ahead submerged and torpedoes
whatever comes close. A nuke alert scatters the group radially and away from
the launcher.
"""
from __future__ import annotations

import math

import numpy as np

R = 450.0
FACTORS = (0.5, 0.625, 0.75, 0.875, 1.0)
CLS = ("patrol", "supply", "cruiser", "battleship", "destroyer", "steam", "submarine", "target")
COS35 = math.cos(math.radians(35))
MAP = 2000.0
SMOKE = False
SUB_AHEAD = 280.0
BATTLE_R = 1100.0
KITE_CIRCLE = False

# station offsets relative to the battleship (forward = +x own frame, left = +y)
STATIONS = {
    "destroyer": [(45.0, 105.0), (45.0, -105.0)],
    "cruiser": [(-20.0, 100.0), (-20.0, -100.0)],
    "supply": [(-75.0, 0.0)],
}
# enemy battleship close: spread out behind our battleship (406 splash, and
# its nearest target becomes our 1500-HP flagship under the supply's heal)
BATTLE = {
    "destroyer": [(-60.0, 220.0), (-60.0, -220.0)],
    "cruiser": [(-140.0, 125.0), (-140.0, -125.0)],
    "supply": [(-110.0, 0.0)],
}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Captain:
    def __init__(self, side, ship_ids, rng, info):
        self.ids = list(ship_ids)
        self.cls = dict(info["classes"])
        self.rng = rng
        self.t = 0
        self.station = {}
        self.battle_station = {}
        cnt = {}
        for a in self.ids:
            c = self.cls[a]
            lst = STATIONS.get(c)
            if lst:
                k = cnt.get(c, 0)
                cnt[c] = k + 1
                self.station[a] = lst[k % len(lst)]
                self.battle_station[a] = BATTLE[c][k % len(lst)]
        self.bb = next((a for a in self.ids if self.cls[a] == "battleship"), None)
        self.enemies = []          # fused contacts: (x, y, cls, submerged)
        self.last_enemy = None
        self.nuke = None           # (x, y) of a nuke threat
        self.nuke_t = -99
        self.anchor = None
        self.sub_state = {}
        self.hold = (420.0, 1000.0)
        self.salvo = 7

    # ------------------------------------------------------------------ utils
    @staticmethod
    def pos(o):
        return o[0] * MAP, o[1] * MAP

    @staticmethod
    def hdg(o):
        return math.atan2(o[4], o[5])

    def steer_to(self, o, tx, ty, act, stop=25.0, speed_hint=None, face=None):
        x, y = self.pos(o)
        dx, dy = tx - x, ty - y
        d = math.hypot(dx, dy)
        h = self.hdg(o)
        if d < stop and face is not None:
            want = face
        else:
            want = math.atan2(dy, dx)
        diff = wrap(want - h)
        act[1] = 0 if diff > 0.06 else 2 if diff < -0.06 else 1
        v = math.hypot(o[2], o[3]) * 1.0
        if d < stop:
            act[0] = 0 if v > 0.15 else 1
        elif abs(diff) > 1.6 and d < 120:
            act[0] = 0
        else:
            act[0] = 2
        return d

    def aim(self, o, act):
        s, c = o[19], o[20]
        if c < 0:
            act[2] = 0 if s >= 0 else 2
        else:
            act[2] = 0 if s > 0.015 else 2 if s < -0.015 else 1
        maxr = o[11] * R
        d = o[21] * R
        act[3] = int(np.argmin([abs(d - maxr * f) for f in FACTORS]))
        return d, maxr, abs(math.atan2(s, c))

    # ------------------------------------------------------- fleet picture
    def fuse(self, obs):
        cont = []
        nuke = None
        for a, o in obs.items():
            x, y = self.pos(o)
            if o[12] > 0.5:
                ex, ey = x + o[13] * R, y + o[14] * R
                ci = int(np.argmax(o[176:184])) if o[184] > 0.5 else -1
                cont.append((ex, ey, CLS[ci] if ci >= 0 else "?", o[185] > 0.5))
            for k in range(4):
                b = 140 + 7 * k
                if o[b] > 0.5 and o[b + 1] < 0.5:
                    ex, ey = x + o[b + 2] * R, y + o[b + 3] * R
                    ci = int(np.argmax(o[193 + 9 * k:201 + 9 * k]))
                    cont.append((ex, ey, CLS[ci], o[201 + 9 * k] > 0.5))
            if o[128] > 0.5 and (o[129] != 0 or o[130] != 0):
                nuke = (x + o[129] * R, y + o[130] * R)
        merged = []
        for c in cont:
            for m in merged:
                if math.hypot(m[0] - c[0], m[1] - c[1]) < 25:
                    break
            else:
                merged.append(c)
        self.enemies = merged
        if merged:
            self.last_enemy = (sum(m[0] for m in merged) / len(merged),
                               sum(m[1] for m in merged) / len(merged))
        if nuke is not None:
            self.nuke = nuke
            self.nuke_t = self.t
        elif self.t - self.nuke_t > 40:
            self.nuke = None

    # ------------------------------------------------------------------- act
    def act(self, obs):
        self.t += 1
        self.fuse(obs)
        out = {}
        # anchor = battleship (or the first live ship)
        order = {"battleship": 0, "supply": 1, "cruiser": 2, "destroyer": 3, "submarine": 9}
        lead = min(obs, key=lambda a: (order.get(self.cls[a], 5), self.ids.index(a)))
        lo = obs[lead]
        lx, ly = self.pos(lo)
        lh = self.hdg(lo)
        pts = [self.pos(o) for o in obs.values()]
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        self.subpos = next((self.pos(o) for a, o in obs.items()
                            if self.cls[a] == "submarine"), None)
        self.anchor = (lx, ly)
        bbs = [math.hypot(e[0] - lx, e[1] - ly) for e in self.enemies
               if e[2] == "battleship"]
        self.close_bb = bool(bbs) and min(bbs) < BATTLE_R
        for a, o in obs.items():
            c = self.cls[a]
            act = [1, 1, 1, 0, 0, 0, 0]
            if c == "submarine":
                out[a] = self.sub(a, o)
                continue
            # movement
            if self.nuke is not None:
                # scatter: radially out of the formation and away from the launcher
                x, y = self.pos(o)
                nx, ny = self.nuke
                d1 = math.hypot(x - cx, y - cy) or 1.0
                d2 = math.hypot(x - nx, y - ny) or 1.0
                ux = (x - cx) / d1 + 0.8 * (x - nx) / d2
                uy = (y - cy) / d1 + 0.8 * (y - ny) / d2
                if d1 < 5:
                    k = self.ids.index(a)
                    ux += math.cos(k * 2.4)
                    uy += math.sin(k * 2.4)
                tx = min(MAP - 40, max(40, x + 300 * ux))
                ty = min(MAP - 40, max(40, y + 300 * uy))
                self.steer_to(o, tx, ty, act)
                act[0] = 2
            elif a == lead:
                self.lead_move(o, act)
            elif a in self.station:
                fx, fy = (self.battle_station[a] if self.close_bb else self.station[a])
                ax_, ay_ = self.axis(lx, ly)
                c_, s_ = ax_, ay_
                tx = lx + fx * c_ - fy * s_
                ty = ly + fx * s_ + fy * c_
                tx = min(MAP - 40, max(40, tx))
                ty = min(MAP - 40, max(40, ty))
                self.steer_to(o, tx, ty, act, stop=20.0, face=lh)
            else:
                self.steer_to(o, lx - 60, ly, act)
            # weapons
            self.weapons(a, c, o, act)
            out[a] = act
        return out

    KEEP = {"battleship": 0.0, "cruiser": 0.0, "destroyer": 0.0,
            "supply": 0.0, "submarine": 0.0, "?": 0.0}

    def axis(self, x, y):
        """Unit vector from (x, y) towards the enemy centroid (else +x)."""
        if self.last_enemy is not None:
            dx, dy = self.last_enemy[0] - x, self.last_enemy[1] - y
            d = math.hypot(dx, dy)
            if d > 1:
                return dx / d, dy / d
        return 1.0, 0.0

    def lead_move(self, o, act):
        x, y = self.pos(o)
        vx = vy = 0.0
        for ex, ey, ec, uw in self.enemies:
            if uw:
                continue
            k = self.KEEP.get(ec, 600.0)
            d = math.hypot(ex - x, ey - y)
            if 1 < d < k:
                w = (k - d) / k + 0.3
                vx += (x - ex) / d * w
                vy += (y - ey) / d * w
        m = 260.0
        if x < m:
            vx += (m - x) / m * 1.5
        if x > MAP - m:
            vx -= (x - (MAP - m)) / m * 1.5
        if y < m:
            vy += (m - y) / m * 1.5
        if y > MAP - m:
            vy -= (y - (MAP - m)) / m * 1.5
        if math.hypot(vx, vy) > 0.15:
            n = math.hypot(vx, vy)
            ux, uy = vx / n, vy / n
            cx, cy = x - MAP / 2, y - MAP / 2
            rc = math.hypot(cx, cy)
            if KITE_CIRCLE and rc > 450:
                tx_, ty_ = -cy / rc, cx / rc            # tangent around the centre
                if tx_ * ux + ty_ * uy < 0:
                    tx_, ty_ = -tx_, -ty_
                w = min(1.0, (rc - 450) / 400)
                ux = ux * (1 - 0.6 * w) + tx_ * 0.6 * w - cx / rc * 0.25 * w
                uy = uy * (1 - 0.6 * w) + ty_ * 0.6 * w - cy / rc * 0.25 * w
            self.steer_to(o, x + 200 * ux, y + 200 * uy, act, stop=1.0)
            act[0] = 2
        else:
            # nothing pressing: settle at a holding point, bow towards the enemy
            ax, ay = self.axis(x, y)
            hx, hy = self.hold
            self.steer_to(o, hx, hy, act, stop=40.0, face=math.atan2(ay, ax))

    def weapons(self, a, c, o, act):
        seen = o[12] > 0.5
        sub_uw = o[185] > 0.5
        if seen:
            d, maxr, err = self.aim(o, act)
            if not sub_uw and err < 0.04 and d <= maxr * 1.03 and c != "supply":
                act[4] = 1
            if c == "supply" and not sub_uw and err < 0.06 and d <= maxr:
                act[4] = 1
        locked = o[108] > 0.5
        vls_ready = o[107] <= 0.0
        if c == "cruiser":
            if locked and vls_ready:
                act[6] = self.salvo
        elif c == "battleship":
            inbound = sum(1 for k in range(3)
                          if (o[109 + 4 * k] != 0 or o[110 + 4 * k] != 0)
                          and math.hypot(o[109 + 4 * k], o[110 + 4 * k]) * R < 450)
            if SMOKE and inbound >= 2 and o[233] > 0 and o[234] < 0.5:
                act[6] = 7
            elif locked and o[232] > 0.0:
                act[6] = 6
            elif locked and vls_ready:
                act[6] = 5
            if seen and not sub_uw and o[89] >= COS35 and 150 < o[21] * R < 700:
                act[5] = 1
        elif c == "destroyer":
            x, y = self.pos(o)
            ex, ey = x + o[13] * R, y + o[14] * R
            safe = (self.subpos is None
                    or math.hypot(self.subpos[0] - ex, self.subpos[1] - ey) > 180)
            if seen and sub_uw and o[136] <= 0.0 and o[21] * R < 620 and safe:
                act[6] = 3
            elif o[133] <= 0.0 and self.t % 16 == 0:
                act[6] = 1

    # ------------------------------------------------------------- submarine
    def sub(self, a, o):
        act = [1, 1, 1, 0, 1, 0, 0]
        x, y = self.pos(o)
        if o[12] > 0.5 and o[185] < 0.5 and o[21] * R < 650:
            d, _, err = self.aim(o, act)
            act[3] = 0
            ex, ey = x + o[13] * R, y + o[14] * R
            ang = math.atan2(ey - y, ex - x)
            self.steer_to(o, x + 100 * math.cos(ang + 1.4), y + 100 * math.sin(ang + 1.4), act)
            act[0] = 2
            if d < 600 and o[89] >= COS35 and err < 0.12:
                act[5] = 1
        else:
            if o[12] > 0.5:
                self.aim(o, act)
                act[3] = 0
            if self.anchor is not None:
                ax, ay = self.axis(*self.anchor)
                tx = min(MAP - 60, max(60, self.anchor[0] + SUB_AHEAD * ax))
                ty = min(MAP - 60, max(60, self.anchor[1] + SUB_AHEAD * ay))
                self.steer_to(o, tx, ty, act, stop=40.0)
            act[0] = 2 if act[0] == 2 else act[0]
        return act
