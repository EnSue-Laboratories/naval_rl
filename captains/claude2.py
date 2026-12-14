"""Claude (Opus) v2 fleet captain -- built on Astra's round-1 captain
(astra.py, copied in as allowed by the round-2 brief) plus a rangefinder bait.

Round-2 changes: (1) the battleship's rangefinder (and its fire-control director)
aim at the NEAREST enemy in its radar, whatever the turret points at. While
the battleships close, a destroyer (柯基号, whichever is nearer the bait spot) runs up to
~720 px from the enemy battleship, slightly off the line between the two
flagships. The enemy battleship locks it, ranges on it and shoots it; that
salvo cannot land on our flagship 100-250 px further back, and the enemy then
reloads for 15 s while our battleship snipes from the edge of its range. The
baiting destroyer is the one nearest the bait spot; the flagship holds at
930 px until the bait is >= 100 px further forward. (2) A missile wave at
any time before t = 60 s (not only at t = 0.5 s) triggers a smoke screen.

Original Astra docstring:
Astra, a coordinated fleet policy for the 2000-pixel contest map.

The flagship controls the engagement distance. The cruisers provide two
views around its smoke, while the supply ship follows in healing range.
Without a flagship the two wings fight independently.

Positions and velocities are complex vectors in the observation frame,
with positive real pointing toward the enemy spawn. Times are game seconds.
"""

import math
from cmath import phase, rect
from dataclasses import dataclass

SUPPLY, CRUISER, BB, DD, SUB = 1, 2, 3, 4, 6
CLASSES = ("patrol", "supply", "cruiser", "battleship", "destroyer", "steam", "submarine")
# Indexed by the one-hot class slots. TURN and STEP are radians per decision
# for the hull and turret respectively. The submarine stays submerged.
SPEED = (0, 9.89, 11.87, 8.71, 13.85, 0, 3.17)
TURN = (0, .6, .75, .35, .65, 0, .5)
STEP = (0, .6, .5, .2, .6, 0, .6)
HALF = (0, 27, 30, 60, 24, 0, 26)
BEAM = (0, 11, 10, 17, 6, 0, 7)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def unit(z):
    return z / abs(z) if z else 1+0j


def limit(z, r):
    return z if abs(z) <= r else unit(z) * r


def dot(a, b):
    return (a * b.conjugate()).real


def pair(o, i):
    return complex(o[i], o[i+1])


def kind(o, start):
    for i in range(1, 7):
        if o[start+i]:
            return i
    return 0


@dataclass
class Contact:
    k: int
    p: complex
    v: complex
    down: bool = False
    age: float = 0.
    heading: complex = 0j


class Ship:
    def __init__(self, i, k, o):
        self.i, self.k, self.o = i, k, o
        self.p = pair(o, 0) * 2000
        self.v = pair(o, 2) * 20
        self.h = complex(o[5], o[4])
        self.g = self.h * complex(o[9], o[8])
        self.a = [1, 1, 1, 0, int(k == SUB), 0, 0]
        self.speed = SPEED[k] * (.5 if o[83] else 1.) * (.8 if o[87] else 1.)
        self.primary = None
        if o[12]:
            delta = pair(o, 13) * 450
            # The raw offset clips before the bearing and distance helpers
            # do. If both distances saturate, use the initial column as a
            # rough lower bound for steering during the opening.
            if max(abs(o[13]), abs(o[14])) >= 3:
                d = max(o[21], o[22] + o[11] * (.5 + .5*o[10])) * 450
                if d >= 1574 and abs(delta) < d + 1:
                    d = max(d, 1900 - self.p.real)
                delta = d * self.g * complex(o[20], o[19])
            self.primary = Contact(kind(o, 176), self.p + delta, self.v + pair(o, 15)*20,
                                   bool(o[127]), heading=complex(o[18], o[17]))

    def drive(self, v):
        if abs(v) < 0.8:
            return
        error = phase(v / self.h)
        direction = 1
        if abs(error) > math.pi / 2:
            direction = -1
            error = phase(-v / self.h)
        turn = TURN[self.k]
        if abs(error) > turn * .51 and not self.o[84]:
            self.a[1] = 0 if error > 0 else 2
        h = self.h * rect(direction, turn * (1-self.a[1]) * .6)
        # Five ticks of linear drag leave .9**5 of the original velocity.
        self.a[0] = 1 + direction * clamp(round(dot(v - .59*self.v, h) / (.41*self.speed)), -1, 1)


class Captain:
    def __init__(self, side, ship_ids, rng, info):
        self.ids = tuple(ship_ids)
        self.types = [CLASSES.index(info['classes'][a]) for a in self.ids]
        self.t = -.5
        self.last = None
        self.last_sub = None
        self.last_smoke = -100.
        self.split_opening = False
        self.wave_end = -100.
        self.brace = -100.
        self.ghost = None
        self.last_shot = -100.
        self.heading = 1+0j
        self.search = 0
        self.decoy = None

    def act(self, obs_by_ship):
        self.t += .5
        self.fleet = {i: Ship(i, self.types[i], obs_by_ship[a].tolist())
                      for i, a in enumerate(self.ids) if a in obs_by_ship}
        if not self.fleet:
            return {}
        self.bb = self.fleet.get(3)
        self.observe()
        self.navigate()
        for s in self.fleet.values():
            if s.k == BB:
                self.battleship(s)
            elif s.k in (DD, CRUISER):
                self.escort(s)
            elif s.k == SUB:
                self.submarine(s)
        return {self.ids[i]: s.a for i, s in self.fleet.items()}

    def observe(self):
        # Merge the nearest contacts and the four extra slots from every
        # observer, retaining the primary reports' more detailed headings.
        self.contacts = []
        self.wakes = []
        for s in self.fleet.values():
            o = s.o
            if s.primary:
                self.report(s.primary)
            for b in range(140, 168, 7):
                if o[b] and not o[b+1]:
                    j = 193 + (b-140)//7*9
                    self.report(Contact(kind(o, j), s.p + pair(o, b+2)*450,
                                        s.v + pair(o, b+4)*20, bool(o[j+8])))
            for b in (91, 95, 99):
                if o[b] or o[b+1]:
                    pos = s.p + pair(o, b)*300
                    vel = s.v + pair(o, b+2)*20
                    if not any(abs(p-pos) < 5 and abs(v-vel) < 1 for p, v in self.wakes):
                        self.wakes.append((pos, vel))
        self.surface = [e for e in self.contacts if not e.down]
        self.sub = next((e for e in self.contacts if e.down), None)
        if self.sub:
            self.last_sub = self.sub
        elif self.last_sub:
            self.last_sub.age += .5
            self.last_sub.p += self.last_sub.v * .5
        self.lead = self.bb or next((self.fleet[i] for i in (0, 6, 1, 5, 2, 4)
                                     if i in self.fleet), None)
        self.track_bb()
        self.target = self.nearest(self.lead)
        if self.target:
            self.last = self.target
        elif self.last:
            self.last.age += .5
            if self.last.age < 12:
                self.last.p += self.last.v * .5
        self.enemy_bb = next((e for e in self.surface if e.k == BB), None)

    def track_bb(self):
        # A suddenly vanished flagship may be screened. Keep its course for a
        # short time, checking it against the range and lock indicators.
        seen = next((e for e in self.surface if e.k == BB), None)
        if seen:
            self.ghost = Contact(BB, seen.p, seen.v, heading=seen.heading)
            return
        track = self.ghost
        s = self.bb
        if not track or not s:
            return
        track.p += track.v * .5
        track.age += .5
        r = track.p - s.p
        d = abs(r)
        o = s.o
        if not o[12] and o[176+BB]:
            d = (o[229] + o[230]) * 450
            track.p = s.p + d * unit(r)
        elif (track.age > 16 or d > 1000 or (310 < d < 790 and not o[108])
              or (0 < self.t-self.last_shot < 3 and not o[108])):
            self.ghost = None
            return
        if all(abs(e.p-s.p) > d+8 for e in self.surface):
            self.surface.append(track)

    def report(self, e):
        for old in self.contacts:
            if old.k == e.k and abs(e.p - old.p) < 10:
                old.heading = old.heading or e.heading
                return
        self.contacts.append(e)

    def nearest(self, s):
        return min(self.surface, key=lambda e: abs(e.p - s.p), default=None)

    def destination(self):
        if self.target:
            return self.target
        if self.last and self.last.age < 12 and (not self.sub or self.lead.o[108]):
            return self.last
        if self.last_sub and self.last_sub.age < 35:
            return self.last_sub
        # Sweep both halves of the map. If a cruiser can't see any surface
        # ships, the last opponent is often a submerged boat near its spawn.
        route = (1750+1250j, 1740+390j, 460+390j, 450+1610j, 1550+1610j, 1000+1000j)
        if abs(self.lead.p - route[self.search]) < 200:
            self.search = (self.search + 1) % len(route)
        return Contact(0, route[self.search], 0j)

    def navigate(self):
        lead = self.lead
        e = self.destination()
        delta = e.p - lead.p
        d = abs(delta)
        u = unit(delta)
        # Slew the formation gradually when a different contact takes point.
        self.heading *= rect(1, clamp(phase(u / self.heading), -.045, .045))
        f = self.heading
        if self.bb:
            v = self.bb_velocity(lead, e, d, u)
        elif e.k == BB:
            v = self.standoff(lead, e, 990)
        elif not e.k or e.down:
            v = u * 10
        else:
            v = self.standoff(lead, e, 480)
        lead_v = limit(v, lead.speed)
        if self.decoy not in self.fleet:
            self.decoy = None
            if self.bb and e.k == BB:
                spot = lead.p + u*250
                dds = [f for f in self.fleet.values() if f.k == DD]
                if dds:
                    self.decoy = min(dds, key=lambda f: abs(f.p - spot)).i
        for s in self.fleet.values():
            if s.k == SUB:
                continue
            if s is lead:
                wish = lead_v
            else:
                flank = -1 if s.i < 3 else 1
                if s.k == SUPPLY:
                    off = -110
                elif s.k == DD:
                    off = -123 + 143j*flank
                else:
                    off = -90 + 76j*flank
                # The two satellite viewpoints must look past the edge of
                # the smoke circle while the flagship is concealed in it.
                if s.k in (CRUISER, DD) and d < 1060:
                    off = (-132 + flank*194j if s.k == DD else -107 + flank*123j)
                if self.t < 55 and d > 1040 and s.k != SUPPLY:
                    off += 112
                if not self.bb:
                    off = -130 if s.k == SUPPLY else -20 + flank*(135j if s.k == DD else 67j)
                goal = lead.p + f*off
                wish = lead_v + .42*(goal - s.p)
                if s.i == self.decoy and self.bb and e.k == BB and d < 1300:
                    # bait: the nearest enemy in its radar sets the enemy
                    # battleship's rangefinder distance and becomes its target
                    ahead = clamp(d - 720, 0, 250)
                    goal = lead.p + u*ahead + u*1j*20
                    wish = lead_v + .6*(goal - s.p)
                    self.move(s, wish)
                    continue
            if s.k != BB:
                other = self.nearest(s)
                gap = abs(other.p - s.p) if other else 1e4
                if s.k == DD and self.sub and gap > 800:
                    wish = self.line_up(s, self.sub, 375)
                elif s.k in (DD, CRUISER) and gap < (565 if self.bb else 815):
                    if other.k not in (BB, SUPPLY, SUB):
                        wish = self.line_up(s, other, 485 if dot(other.v, unit(other.p-s.p)) < -5 else 458)
                    elif other.k != BB:
                        wish = self.standoff(s, other, 320)
                if self.enemy_bb:
                    r = self.enemy_bb.p - s.p
                    if not self.bb and abs(r) < 1090:
                        wish = self.flank(s, self.enemy_bb)
                    elif abs(r) < 875:
                        wish = -unit(r)*s.speed
            if s.k == BB and e.k == BB:
                # A beam-on hull is much shorter along the opponent's
                # firing line. Turn across the line as we coast into range.
                if (868 < d < 896 and abs(phase(u/s.g)) < .032
                        and dot(e.v, u) < -3 and self.t-self.brace > 20):
                    self.brace = self.t
                if 845 < d < 905 and self.t - self.brace < 8.5:
                    yaw = phase(1j*u/s.h)
                    if abs(yaw) > math.pi/2:
                        yaw = phase(-1j*u/s.h)
                    s.a[1] = 0 if yaw > .18 else 2 if yaw < -.18 else 1
                    continue
            self.move(s, wish)

    def line_up(self, s, e, want):
        # Heading and turret both move in discrete steps. Translate sideways
        # to put the projected contact on a reachable bearing.
        delta = e.p - s.p
        lead = 1.9 if e.down else .9
        projected = delta + e.v * lead
        step = STEP[s.k]
        gun = s.g * rect(1., step * round(phase(projected/s.g) / step))
        error = projected - gun*want
        lateral = clamp(dot(error, gun*1j)*.4 + dot(e.v, gun*1j), -10., 10.)
        radial = clamp(dot(delta, gun)*.55 - want*.55 + dot(e.v, gun), -s.speed, s.speed)
        if not e.down and abs(delta) < 520:
            radial = min(radial, (abs(delta)-want)*.5)
        return gun * complex(radial, lateral)

    def flank(self, s, e):
        # Prefer courses with room to turn before the map edge. Send the
        # wings around opposite sides so one contact can't pin both.
        u = unit(e.p - s.p)
        turn = 1 if s.i > 3 else -1

        def quality(v):
            p = s.p + v*15
            x = clamp(p.real, 18, 1982)
            y = clamp(p.imag, 18, 1982)
            pos = complex(x, y)
            safety = abs(e.p + e.v*11 - pos)
            return (min(990, safety) - .55*abs(pos-p)
                    + dot(v, u*1j)*turn*2 - .07*abs(pos-(1000+1000j)))
        return max((u*rect(s.speed, j*math.pi/12) for j in range(24)), key=quality)

    def standoff(self, s, e, want):
        delta = e.p - s.p
        return e.v + unit(delta) * clamp((abs(delta)-want)*.5, -25, 25)

    def reach(self, e, u):
        # Extra room beyond the nominal range depends on the target capsule.
        return 822 + 41 * abs(dot(e.heading, u))**4

    def bb_velocity(self, s, e, d, u):
        if self.t < 12:
            return 9+0j
        if self.t < 28 and d > 1150:
            return 2+0j
        if e.k == BB:
            # Line up a stationary, maximum-range shot. Match the opponent's
            # approach speed once we have the correct gap.
            err = phase(u / s.g)
            theta = err - .2 * round(err/.2)
            want = self.reach(e, u) - 7 if abs(theta) < .030 else 858
            closing = dot(e.v, u)
            radial = clamp(closing + .42*(d - want), -s.speed, s.speed)
            lateral = clamp(dot(e.v, u*1j) + theta * d * .35, -8., 8.)
            if d > 835 and abs(theta) > .025:
                radial = clamp(radial, -5.5, 5.5)
            if d < 813:
                return -s.speed*u
            dc = self.fleet.get(self.decoy)
            if dc and abs(e.p - dc.p) > d - 100:
                # wait for the bait to get in front before entering the duel
                radial = min(radial, .42*(d - 930))
            return u * complex(radial, lateral)
        if not e.k or e.down:
            return u*9 if d > 380 else self.standoff(s, e, 365)
        if self.enemy_bb:
            r = self.enemy_bb.p - s.p
            if abs(r) < 850:
                return -unit(r)*9
        # If there is a second line behind the nearest contact, don't run
        # straight into it while the main battery reloads.
        if d < 930 and s.o[7] < .91:
            return -u * s.speed
        if d > 848:
            return u*9
        return self.standoff(s, e, 790)

    def move(self, s, v):
        v = limit(v, s.speed)
        for p, w in self.wakes:
            r = p - s.p
            rel = w - v
            t = -dot(r, rel) / max(1., abs(rel)**2)
            if not 0 < t < (15 if s.k == SUB else 7):
                continue
            miss = r + t*rel
            if abs(miss) < BEAM[s.k] + 13 + HALF[s.k]*abs(dot(s.h, unit(rel)*1j)):
                side = unit(rel)*1j
                v = limit(.28*v - side*(s.speed if dot(miss, side) > 0 else -s.speed), s.speed)
        s.drive(v)

    def aim(self, s, delta):
        angle = phase(delta / s.g)
        step = STEP[s.k]
        if not s.o[85] and abs(angle) > step*.51:
            s.a[2] = 0 if angle > 0 else 2
        return angle

    def smoke(self, s):
        if s.o[233] and not s.o[234] and self.t - self.last_smoke > 5:
            self.last_smoke = self.t
            s.a[6] = 7

    def battleship(self, s):
        o, a = s.o, s.a
        if self.t == .5:
            # Salvos initially headed both down a cruiser lane and towards the
            # centre imply one long salvo will survive the first screen.
            inbound = [pair(c.o, j) for c in self.fleet.values() if c.k == CRUISER
                       for j in (111, 115, 119) if c.o[j] < -.8]
            self.split_opening = any(abs(h.imag) < .05 for h in inbound)
            if inbound:
                self.smoke(s)
        if self.split_opening and self.t == 11.5:
            self.smoke(s)
        # A synchronized restart after a long quiet period suggests another
        # large salvo. Interrupt it before the fleet comes into gun range.
        count = max((sum(bool(c.o[j]) for j in (111, 115, 119))
                     for c in self.fleet.values() if c.k == CRUISER), default=0)
        if count:
            if (count > 1 and self.t - self.wave_end > 7 and 0 < self.t < 60
                    and o[233] > .5 and self.target and abs(self.target.p-s.p) > 1050):
                self.smoke(s)
            self.wave_end = self.t
        e = self.target
        if not e and self.last and self.last.age < 10:
            e = self.last
        if not e:
            return
        delta = e.p - s.p
        d = abs(delta)
        angle = self.aim(s, delta)
        a[3] = 4
        if d < 885 and self.t - self.last_smoke > 15 and e.k != SUPPLY:
            if e.k != BB or abs(angle) < .032 or d < 821:
                self.smoke(s)
        if o[108] or d < 800:
            if o[232] and a[6] == 0:
                a[6] = 6
            elif not o[107] and a[6] == 0:
                a[6] = 5
            if e.k == BB and d < 810 and not e.age:
                self.smoke(s)
        if o[7] > .969 and abs(angle) < .15:
            if o[108] or d < 300:
                a[2] = 1
                a[4] = 1
            elif d > 800 and d < 878 and abs(angle) < .065:
                # At the range limit, project the centre of the salvo onto
                # the predicted hull segment at impact time.
                miss = s.g * 800 - (delta + e.v * 1.35)
                along = clamp(dot(miss, e.heading), -HALF[e.k], HALF[e.k])
                if abs(miss - e.heading*along) < BEAM[e.k] + (5 if d > 853 else 12):
                    a[2] = 1
                    a[4] = 1
        if a[4] and not self.clear(s, e.p, 90):
            a[4] = 0
        if a[4]:
            self.last_shot = self.t
        if d < 1150 and abs(angle) < .055 and o[89] > .82 and a[2] == 1:
            # The game's cone check can miss a submerged teammate directly
            # underneath an off-centre launch point.
            a[5] = int(all(f is s or abs(f.p - s.p) > 95 for f in self.fleet.values()))

    def escort(self, s):
        a, o = s.a, s.o
        if s.k == CRUISER:
            if o[107] == 0:
                a[6] = 7 if self.t < 1 or self.t > 505 else 6
        elif not o[133]:
            a[6] = 1
        e = self.nearest(s)
        if s.k == DD and self.sub and (not e or abs(s.p-e.p) > 495):
            self.rockets(s, self.sub)
            return
        if not e:
            return
        r = e.p - s.p
        d = abs(r)
        aim = r + e.v * (d/500 + .15) - .15*s.v
        angle = self.aim(s, aim)
        if d < 531:
            level = clamp(round((abs(aim)-225)/56.25), 0, 4)
            a[3] = level
            if abs(angle) < .095:
                a[2] = 1
            elif not o[85] and abs(angle) < STEP[s.k] + .03:
                a[2] = 0 if angle > 0 else 2
            if d > 160 and abs(angle) < STEP[s.k]+.03:
                danger = (95 if a[2] == 1 else 175)
                if self.clear(s, e.p + e.v*(d/500), danger):
                    a[4] = 1
        self.tubes(s, e)

    def clear(self, s, p, radius):
        return all(abs(p-f.p) > radius + HALF[f.k] for f in self.fleet.values()
                   if f is not s and not f.o[125])

    def rockets(self, s, e):
        r = e.p - s.p
        d = abs(r)
        predicted = r + e.v * (d/200)
        self.aim(s, predicted)
        own = self.fleet.get(4)
        if own and abs(own.p - e.p) < 185:
            return
        if d < 65 and not s.o[135]:
            s.a[6] = 2
        if not s.o[136] and 230 < d < 668:
            # The pattern launches after one of the five rotation ticks.
            best = 1e6
            for rot in (1, 0, 2):
                h = s.g * rect(1, .12*(1-rot) if not s.o[85] else 0)
                for level in range(5):
                    impact = h * (300 + 75*level)
                    error = abs(impact-predicted)
                    if error < best:
                        best, command = error, (rot, level)
            if best < 50:
                s.a[2], s.a[3] = command
                s.a[6] = 3
        self.tubes(s, e)

    def tubes(self, s, e):
        if s.a[2] != 1 or s.o[89] < .816:
            return
        r = e.p - s.p
        rel = s.g*20 - e.v
        t = dot(r, rel) / max(abs(rel)**2, 1)
        if not 0 < t < 74 or abs(r-t*rel) > 35 + t*1.1:
            return
        for f in self.fleet.values():
            if f is s:
                continue
            r = f.p - s.p
            if dot(r, s.g) < -HALF[f.k]-22:
                continue
            if abs(dot(r, s.g*1j)) < 60+HALF[f.k] + .16*abs(r):
                return
        s.a[5] = 1

    def submarine(self, s):
        # Preserve a submerged reserve. When alone, sweep back towards the
        # opposite spawn and look for the other side's last survivor.
        e = self.nearest(s) or self.sub
        s.a[6] = 2
        if not e:
            goal = s.p
            if len(self.fleet) == 1:
                goal = 1730+1250j
                if self.last_sub and self.last_sub.age < 50:
                    goal = self.last_sub.p
                elif self.last and self.last.age < 25:
                    goal = self.last.p
            self.move(s, goal-s.p)
            return
        r = e.p - s.p
        d = abs(r)
        if d < 1300:
            self.aim(s, r + e.v * (d/20))
            self.tubes(s, e)
        if e.down or e.k in (SUPPLY, CRUISER):
            # Close the lateral gap to the tube bearing. In a duel stay
            # inside sonar range, with time to avoid incoming wakes.
            lead = r + e.v * (d/20)
            side = s.g * 1j
            v = self.standoff(s, e, 280 if e.down else 350)
            if abs(phase(lead/s.g)) < .32 and d < 500:
                v = limit(v, 2.) + side * clamp(dot(lead,side)*.18, -3., 3.)
            self.move(s, v)
        else:
            self.move(s, self.standoff(s, e, 710))
