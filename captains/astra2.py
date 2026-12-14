"""Astra II, based on the round-one Astra controller.

Offset the flagship's firing lane by winding its turret
around once on approach. Change track under smoke while the two cruisers
keep the target in sight from either side. Use the long reload to break
contact or press an advantage after observing an opposing salvo.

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
    """One fresh observation and its pending order.

    i is the fleet slot, k the class code, p and v the motion state,
    h the bow unit vector and g the independent turret unit vector.
    o is the raw observation, a the seven action components.
    """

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
        self.screen = 0j
        self.bb_steps = -31
        self.realign = -100.
        self.parallel_steps = 0
        self.duel_smoke = -100.
        self.enemy_shot = -100.
        self.hunt = False
        self.pursuit = None
        self.pursuit_t = -100.
        self.last_bb_attempt = -100.
        self.split_opening = False
        self.opening_screen = None
        self.first_wave = False
        self.uncovered = None
        self.last_seen_bb = -100.
        self.ghost = None
        self.last_shot = -100.
        self.heading = 1+0j
        self.search = 0
        self.warning = None
        self.alert_start = None
        self.escort_steps = {0: -10, 6: 10, 1: -25, 5: 25}

    def act(self, obs_by_ship):
        """Fuse reports, assign courses, then make final local corrections."""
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
                if self.t-self.enemy_shot <= 1:
                    self.evade_shells(s)
            elif s.k in (DD, CRUISER):
                self.escort(s)
            elif s.k == SUB:
                self.submarine(s)
        return {self.ids[i]: s.a for i, s in self.fleet.items()}

    def read_salvo(self, s):
        o = s.o
        # Distinguish a flagship salvo by shell speed. The first
        # report timestamps its reload even if the shooter is hidden.
        for b in range(53, 83, 5):
            left = o[b+4] * 1.5
            if left <= .02:
                continue
            speed = abs(pair(o, b+2)-pair(o, b))*450/left
            if abs(speed-585) < 2:
                if self.t - self.enemy_shot > 3:
                    self.enemy_shot = self.t
                r = s.p + pair(o, b+2)*450 - self.bb.p
                if abs(r) < 147:
                    self.impacts.append((r, math.ceil(left*10-1e-5)))

    def read_alert(self):
        observer = min(self.fleet.values(), key=lambda s: abs(pair(s.o, 129)))
        if observer.o[128]:
            location = observer.p + pair(observer.o, 129)*450
            if self.alert_start is None:
                self.alert_start = self.t
            if self.t-self.alert_start < 14.5:
                # During preparation the alert itself is a position fix.
                velocity = (location-self.warning)*2 if self.warning else 0j
                self.report(Contact(SUB, location, limit(velocity, 10)))
            self.warning = location
        else:
            self.warning = self.alert_start = None

    def observe(self):
        # Merge the nearest contacts and the four extra slots from every
        # observer, retaining the primary reports' more detailed headings.
        self.contacts = []
        self.wakes = []
        self.impacts = []
        for s in self.fleet.values():
            o = s.o
            if self.bb and not self.impacts:
                self.read_salvo(s)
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
        self.read_alert()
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
        # If the surface is clear, only ships with ASW patterns should
        # sweep into torpedo range. A cruiser's lock indicator covers
        # the whole map, even through smoke.
        self.preserve = (not self.bb and not any(f.k == DD for f in self.fleet.values())
                         and not self.surface
                         and any(f.k == CRUISER and not f.o[108] for f in self.fleet.values())
                         and sum(f.o[6] for f in self.fleet.values()) > 1.18)
        self.enemy_bb = next((e for e in self.surface if e.k == BB), None)
        if self.enemy_bb:
            self.hunt = False
        elif self.bb and self.surface:
            # The flagship can disappear in the opening attack without
            # ever coming into gun range. Require a longer absence then.
            unseen = self.t-self.last_seen_bb
            if ((self.t-self.last_bb_attempt < 50 and unseen > 5) or
                    (self.t > 100 and unseen > 44 and self.t-self.enemy_shot > 44)):
                self.hunt = True
        self.target = self.nearest(self.lead)
        if self.hunt and self.target and self.bb:
            self.target = self.pursue(self.target)
        if self.target:
            self.last = self.target
        elif self.last:
            self.last.age += .5
            if self.last.age < 12:
                self.last.p += self.last.v * .5

    def pursue(self, nearest):
        # The faster survivors often flee in opposite directions. Keep
        # chasing one group, even through brief losses of contact, until
        # another one enters firing range.
        p = self.bb.p
        prev = self.pursuit
        if prev and abs(nearest.p-p) > 853:
            candidate = min(self.surface, key=lambda e: abs(e.p-prev.p))
            if abs(candidate.p-prev.p) < 280 and abs(candidate.p-p) < 1230:
                nearest = candidate
            elif self.t - self.pursuit_t < 7 and abs(prev.p-p) < 1140:
                return Contact(prev.k, prev.p+prev.v*(self.t-self.pursuit_t),
                               prev.v, age=self.t-self.pursuit_t, heading=prev.heading)
        self.pursuit = nearest
        self.pursuit_t = self.t
        return nearest

    def track_bb(self):
        self.triangulated = False
        seen = next((e for e in self.surface if e.k == BB), None)
        s = self.bb
        if seen:
            self.last_seen_bb = self.t
            self.ghost = Contact(BB, seen.p, seen.v, heading=seen.heading)
            return
        track = self.ghost
        if not track:
            return
        if not s:
            track.age += .5
            if track.age <= 10 and self.t-self.last_bb_attempt > 4:
                track.p += track.v*.5
                self.surface.append(track)
            return
        track.age += .5
        track.p += track.v * .5
        track.v *= .92
        # Once a scout has positively identified the enemy flagship,
        # its threat margin sometimes still gives the exact range. Fit
        # the current ranges to the coasted position.
        ranges = [(f.p, (f.o[229]+f.o[230])*450) for f in self.fleet.values()
                  if not f.o[12] and f.o[176+BB] and f.o[229]]
        if ranges:
            p, a = ranges[0]
            track.p = p + a * unit(track.p-p)
            # Two observations yield the intersections of two circles.
            # Pick the one closest to our last course estimate.
            q, b = max(ranges, key=lambda x: abs(x[0]-p))
            baseline = abs(q-p)
            if baseline > 50:
                h = unit(q-p)
                x = (a*a-b*b+baseline**2)/(2*baseline)
                y = math.sqrt(max(0., a*a-x*x))
                if dot(track.p-p, h*1j) < 0:
                    y = -y
                pos = p+h*complex(x, y)
                if abs(y) > 120 and abs(pos-track.p) < 150:
                    estimate = (pos-track.p)*2 + track.v
                    track.p = pos
                    if abs(estimate) < 11:
                        track.v = estimate
                    self.triangulated = True
        d = abs(track.p - s.p)
        if not ranges:
            if (track.age > 31 or d > 1200 or
                    (310 < d < 789 and not s.o[108] and not s.o[86]) or
                    (1.5 <= self.t-self.last_shot < 3 and track.age < 2
                     and not s.o[108] and not s.o[86])):
                self.ghost = None
                return
        if ranges or all(abs(e.p-s.p) > d-20 for e in self.surface):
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

    def formation_velocity(self, s, lead_v, d):
        lead, f = self.lead, self.heading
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
        if self.hunt and d > 710:
            off = {SUPPLY: -72, DD: 81+83j*flank, CRUISER: 6+92j*flank}[s.k]
        if not self.bb:
            off = -130 if s.k == SUPPLY else -20 + flank*(135j if s.k == DD else 67j)
        goal = lead.p + f*off
        wish = lead_v + .42*(goal - s.p)
        if (s.k == CRUISER and self.bb and self.t-self.duel_smoke < 30
                and self.enemy_bb and not self.hunt):
            # Anchor sight lines to the actual screen, which
            # stays put as the flagship changes course.
            beam = 1j*flank*unit(self.enemy_bb.p-self.screen)
            lateral = dot(s.p-self.screen, beam)
            wish += beam*max(0, min(8, .45*(116-lateral))-dot(wish, beam))
        return wish

    def navigate(self):
        lead = self.lead
        e = self.destination()
        delta = e.p - lead.p
        d = abs(delta)
        u = unit(delta)
        # Slew the formation gradually when a different contact takes point.
        self.heading *= rect(1, clamp(phase(u / self.heading), -.045, .045))
        if self.bb:
            v = self.bb_velocity(lead, e, d, u)
        elif e.k == BB:
            v = self.standoff(lead, e, 990)
        elif not e.k or e.down:
            v = u * 10
        else:
            v = self.standoff(lead, e, 480)
        lead_v = limit(v, lead.speed)
        for s in self.fleet.values():
            if s.k == SUB:
                continue
            if s is lead:
                wish = lead_v
            else:
                wish = self.formation_velocity(s, lead_v, d)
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
            if self.preserve:
                wish = 0j
                if self.last_sub and self.last_sub.age < 75:
                    wish = limit(s.p-self.last_sub.p, s.speed)
                elif self.wakes:
                    wish = limit(self.wakes[0][1], s.speed)
            if self.warning and abs(self.warning-s.p) < 880:
                # Back out of the launcher's sight, spreading out if
                # too close to break contact during the countdown.
                away = unit(s.p-self.warning)
                wish = away*s.speed
                if s is not lead:
                    wish += unit(s.p-lead.p)*(.65*s.speed)
                self.move(s, wish)
                continue
            if self.t < 12 and s.k == CRUISER:
                wish = complex(6, 3 if s.i == 1 else -3)
            if (s.k == BB and e.k == BB and 805 < d < 905
                    and not e.age and not self.bb_steps):
                # Keep the short axis towards the threat. A slight cant
                # still allows a slow radial drift while under cover.
                pressing = d > 865 and dot(e.v, u) > -1.5 and abs(phase(u/s.g)) < .045
                if self.t-self.enemy_shot > 11 and not pressing:
                    self.broadside(s, u, wish, d)
                    continue
            self.move(s, wish)

    def evade_shells(self, s):
        # Project each visible splash against the hull, including the
        # rotation on its landing tick. Test alternative helm commands
        # over the remaining fraction of a second.
        if not self.impacts:
            return
        last = max(n for _, n in self.impacts)
        best = math.inf
        helm = s.a[:2]
        for turn in ((1,) if s.o[84] else (0, 1, 2)):
            rotation = rect(1, .07*(1-turn))
            for throttle in (0, 1, 2):
                h, v, p = s.h, s.v, 0j
                pose = [(p, h)]
                for _ in range(last):
                    h *= rotation
                    pose.append((p, h))
                    v = .9*v + .1*s.speed*(throttle-1)*h
                    p += .1*v
                cost = .06*(turn != s.a[1]) + .03*(throttle != s.a[0])
                for r, n in self.impacts:
                    p, h = pose[n]
                    z = r-p
                    miss = abs(z - h*clamp(dot(z, h), -60, 60))
                    cost += .65*(miss <= 42) + clamp((69-miss)/54, 0, 1)
                if cost < best:
                    best, helm = cost, (throttle, turn)
        s.a[:2] = helm

    def steps_to_bear(self, s, projected):
        step = STEP[s.k]
        angle = phase(projected/s.g)
        if self.bb or not 670 < abs(projected) < 1100:
            return round(angle/step)
        # Check if an extra turn could leave the escorts better aligned
        # when the two wings meet after the flagship is lost.
        choices = (round((angle+i*2*math.pi)/step) for i in (-1, 0, 1))
        return min(choices, key=lambda j: abs(phase(projected/(s.g*rect(1, j*step))))
                   + .006*abs(j))

    def line_up(self, s, e, want):
        # Heading and turret both move in discrete steps. Translate sideways
        # to put the projected contact on a reachable bearing.
        delta = e.p - s.p
        lead = 1.9 if e.down else .9
        projected = delta + e.v * lead
        step = STEP[s.k]
        turns = round(phase(projected/s.g)/step) if e.down else self.steps_to_bear(s, projected)
        gun = s.g * rect(1., step*turns)
        error = projected - gun*want
        lateral = clamp(dot(error, gun*1j)*.4 + dot(e.v, gun*1j), -10., 10.)
        radial = clamp(dot(delta, gun)*.55 - want*.55 + dot(e.v, gun), -s.speed, s.speed)
        if not self.bb and not e.down:
            miss = abs(dot(error, gun*1j))
            if miss > 38 and abs(delta) < 575:
                radial = min(radial, (abs(delta)-516)*.6 + dot(e.v, gun))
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

    def broadside(self, s, u, v, d):
        side = u*1j
        lateral = dot(v, side)
        radial = dot(v, u)
        # Choose one of the two beam headings, keeping the nearest.
        tilt = 0
        if d > 845 or abs(lateral) < 5 or s.o[7] < .82:
            tilt = clamp(radial*.061, -.35, .35)
            if lateral < 0:
                tilt = -tilt
        axis = unit(side + tilt*u)
        if dot(s.h, axis) < 0:
            axis = -axis
        err = phase(axis/s.h)
        turn = 0 if err > .177 else 2 if err < -.177 else 1
        s.a[1] = turn
        mid = s.h * rect(1, .21*(1-turn))
        if abs(err) < .55 or abs(lateral) > 4:
            s.a[0] = 1 + clamp(round(dot(v - .59*s.v, mid)/(.41*s.speed)), -1, 1)

    def bb_velocity(self, s, e, d, u):
        if self.t < 12 or (self.t < 19 and self.split_opening and self.uncovered is None):
            return 9+0j
        if self.t < 27 and d > 1200:
            return 2+0j
        if e.k == BB:
            return self.duel_velocity(s, e, d, u)
        if not e.k or e.down:
            return u*9 if d > 380 else self.standoff(s, e, 365)
        if self.enemy_bb:
            r = self.enemy_bb.p - s.p
            if abs(r) < 900:
                return -unit(r)*9
        if self.hunt and d > 710:
            # Aim for the intercept point but project it back inside the
            # map, cutting off a runner at the next boundary.
            aim = e.p + e.v*clamp((d-802)*.14, 0, 27)
            dest = complex(clamp(aim.real, 18, 1982), clamp(aim.imag, 18, 1982))
            return unit(dest-s.p)*s.speed
        if d < 930 and s.o[7] < .91:
            return -u * s.speed
        if d > 848:
            return u*9
        return self.standoff(s, e, 790)

    def duel_velocity(self, s, e, d, u):
        # If the enemy matches our lateral motion indefinitely,
        # give ground and wind the gun onto a different set of
        # bearings. Start outside effective range, before a wall
        # forces the two ships onto the same horizontal line.
        off = phase(u/s.g)
        off -= .2*round(off/.2)
        if (868 < d < 904 and not e.age and abs(off) > .058
                and not s.o[83] and not s.o[85] and dot(e.v, u) > -4
                and self.t-self.realign > 60):
            self.parallel_steps += 1
        else:
            self.parallel_steps = 0
        if self.parallel_steps >= 24:
            self.bb_steps = 31 if off < 0 else -31
            self.realign = self.t
            self.parallel_steps = 0
        if self.bb_steps:
            return -u*s.speed
        if e.age and not self.triangulated and not s.o[108] and self.t-self.enemy_shot > 10.5:
            # A long mutual blackout is also an opportunity to
            # establish the cross-track offset without being followed.
            lateral = 0.
            if e.age > 3 and self.t-self.enemy_shot > 30:
                lateral = clamp(off*d*.4, -8., 8.)
            radial = -s.speed if d < min(1090, 920 + e.age*6) else 0
            return u*complex(radial, lateral)
        if d > 965:
            if self.t-self.duel_smoke > 18 and self.duel_smoke >= 0 and d < 1190:
                return u*complex(8, clamp(off*d*.25 + dot(e.v, u*1j), -11, 11))
            return u*s.speed
        if self.t-self.duel_smoke < 5.5:
            return -u*s.speed
        # During the last hundred pixels of approach, slide onto a
        # firing line between the bearings of a standard turret.
        angle = phase(u/s.g)
        g = s.g * rect(1, .2*round(angle/.2))
        r = e.p-s.p
        miss = dot(r, g*1j)
        lateral = clamp(.55*miss + dot(e.v, g*1j), -10, 10)
        want = 833
        if self.t-self.enemy_shot < 10:
            want = 815
        if self.t-self.enemy_shot > 10 and self.t-self.last_shot < 11 and d < 852:
            want = 895
        if (s.o[7] < .83 and self.t-self.enemy_shot > 6
                and (d < 843 or abs(miss) > 30 or abs(e.v) < 5)):
            want = 925
        if abs(miss) > 51:
            want = max(want, 880)
        if self.t-self.enemy_shot < 11.5 and abs(miss) > 13:
            lateral = clamp(.65*miss + dot(e.v, g*1j), -15, 15)
        if e.age > 4 and not self.triangulated and not s.o[108]:
            want = max(want, 862)
        radial = clamp(dot(e.v, g)+.43*(d-want), -s.speed, s.speed)
        # Against a charge, reverse before the opponent reaches
        # director range while our main battery is still reloading.
        if s.o[7] < .82 and dot(e.v, u) < -4 and 808 < d < 854:
            return u*complex(-s.speed, -.8*s.speed if lateral < 0 else .8*s.speed)
        if d < 814:
            radial = -s.speed
        return g*complex(radial, lateral)

    def move(self, s, v):
        v = limit(v, s.speed)
        s.drive(v)
        if not self.wakes:
            return
        # Keep only wakes that could intersect the planned course.
        # Nearby ships report friendly wakes too, including our own.
        horizon = 14 if s.k == SUB else 7
        reach = HALF[s.k] + BEAM[s.k] + 10
        tracks = []
        for p, w in self.wakes:
            r = p-s.p
            rel = w-v
            if dot(r, w) >= 0 or abs(r) > (20+s.speed)*horizon + reach:
                continue
            t = clamp(-dot(r, rel)/max(1, abs(rel)**2), 0, horizon)
            if abs(r+t*rel) < reach + t*s.speed:
                tracks.append((r, w))
        if not tracks:
            return
        # Compare short arcs in both directions under drag. Score each
        # wake at its worst clearance from the moving segment, so that
        # steering around one doesn't lead us into another.
        best = math.inf
        helm = s.a[:2]
        yaw = TURN[s.k]
        steps = 0 if s.o[84] else round(math.pi/(2*yaw))
        for turns in range(-steps, steps+1):
            sign = (turns > 0) - (turns < 0)
            rotate = rect(1, yaw*sign)
            mid = rect(1, yaw*sign*.6)
            for thrust in (-1, 0, 1):
                turn = 1-sign
                throttle = 1+thrust
                cost = .12*(turn != s.a[1]) + .08*(throttle != s.a[0])
                h, p, vel = s.h, 0j, s.v
                gaps = [30.] * len(tracks)
                for j in range(1, 2*horizon+1):
                    force = h*s.speed*thrust
                    if j <= abs(turns):
                        h *= rotate
                        force *= mid
                    p += .369*vel + .131*force
                    vel = .59049*vel + .40951*force
                    for k, (r, w) in enumerate(tracks):
                        z = r + .5*j*w - p
                        if abs(z) < reach+30:
                            miss = abs(z - h*clamp(dot(z, h), -HALF[s.k], HALF[s.k]))
                            gaps[k] = min(gaps[k], miss-BEAM[s.k]-4)
                cost += abs(v-p/horizon)/s.speed + .04*abs(turns)
                cost += sum(6*(g < 2) + max(0, 14-g)*.16 for g in gaps)
                if cost < best:
                    best, helm = cost, (throttle, turn)
        s.a[:2] = helm

    def aim(self, s, delta):
        angle = phase(delta / s.g)
        step = STEP[s.k]
        if not s.o[85] and abs(angle) > step*.51:
            s.a[2] = 0 if angle > 0 else 2
        return angle

    def smoke(self, s):
        if s.o[233] and not s.o[234] and self.t - self.last_smoke > 5:
            self.last_smoke = self.t
            self.screen = s.p
            s.a[6] = 7

    def opening_smoke(self, s):
        o, a = s.o, s.a
        # A lone missile sent directly down a cruiser lane can be a
        # feint. Wait for a launch heading toward the flagship.
        inbound = [pair(c.o, j) for c in self.fleet.values() if c.k == CRUISER
                   for j in (111, 115, 119) if c.o[j] < -.8]
        if self.opening_screen is None:
            if any(.16 < abs(h.imag) < .36 for h in inbound):
                self.first_wave = True
            self.split_opening |= any(abs(h.imag) < .07 for h in inbound)
            # A crossing trajectory indicates simultaneous large
            # volleys. Otherwise absorb the probe and wait for the
            # first short cooldown to end before dropping smoke.
            crossing = any(abs(h.imag) > .42 for h in inbound)
            if self.first_wave and (self.t >= 3.5 or crossing):
                self.smoke(s)
                self.opening_screen = self.t
        elif self.split_opening and self.t-self.opening_screen < 22:
            if not o[234] and self.uncovered is None:
                self.uncovered = self.t
            # Let the stream retarget the newly visible flagship
            # before spending another screen to break its lock.
            if self.uncovered is not None and self.t-self.uncovered >= 1 and inbound:
                self.smoke(s)
                if a[6] == 7:
                    self.split_opening = False

    def battleship(self, s):
        o, a = s.o, s.a
        a[3] = 4
        if self.t < 36:
            self.opening_smoke(s)
        # One complete turn takes 31.416 actions. Leave the fractional
        # step as a deliberate offset from the enemy's initial axis.
        if self.bb_steps:
            a[2] = 2 if self.bb_steps < 0 else 0
            self.bb_steps += a[2]-1
            return
        e = self.target
        if not e and self.last and self.last.age < 8:
            e = self.last
        if not e:
            return
        delta = e.p - s.p
        d = abs(delta)
        angle = self.aim(s, delta)
        if ((e.k == BB and d < 969 or not self.hunt and d < 880)
                and self.t-self.duel_smoke > 27 and o[233]):
            self.smoke(s)
            if a[6] == 7:
                self.duel_smoke = self.t
        if o[108] or d < 800:
            if o[232] and a[6] == 0:
                a[6] = 6
            elif not o[107] and a[6] == 0:
                a[6] = 5
        if o[7] > .969 and abs(angle) < .15:
            miss = s.g*800 - (delta + e.v*1.33)
            along = clamp(dot(miss, e.heading), -HALF[e.k], HALF[e.k])
            error = abs(miss - e.heading*along)
            if o[108] or d < 300:
                a[4] = 1
            elif e.k == BB:
                # Take the extra half-second to centre a salvo during
                # their reload. Otherwise allow more clearance at the
                # edge of the capsule to get the shot away first.
                closing = dot(e.v, unit(delta))
                safe = (self.t-self.enemy_shot < 11.5 or
                        (o[234] and d > 832 and closing < -4 and e.age == 0))
                margin = 19 if d < 847 else 10
                if safe:
                    margin = -5 if abs(angle) > .013 else 3
                if error < BEAM[BB]+margin and d < 889 and (e.age < 5 or self.triangulated):
                    a[4] = 1
                elif (d < 864 and e.age == 0 and abs(angle) < .061
                      and self.t-self.last_shot > 17 and self.t-self.enemy_shot > 17
                      and (abs(dot(e.v, unit(delta)*1j)) > 4 or abs(closing) < 2)):
                    a[4] = 1
            elif d < 852 and not e.age and error < BEAM[e.k]+15:
                a[4] = 1
            if a[4] and self.clear(s, e.p, 90):
                a[2] = 1
                self.last_shot = self.t
                if e.k == BB:
                    self.last_bb_attempt = self.t
            else:
                a[4] = 0
        if d < 1250 and abs(angle) < .075 and o[89] > .82 and a[2] == 1:
            a[5] = int(all(f is s or abs(f.p - s.p) > 95 for f in self.fleet.values()))

    def escort(self, s):
        a, o = s.a, s.o
        if s.k == CRUISER:
            if o[107] == 0:
                if self.t == 0:
                    # Short probes on two headings, then stagger the
                    # long salvos to survive a screen on the centre line.
                    a[6] = 2 if s.i == 1 else 1
                else:
                    a[6] = 7 if self.t < 7 or self.t > 505 or self.hunt else 6
        elif not o[133]:
            a[6] = 1
        e = self.nearest(s)
        if s.k == DD and self.sub and (not e or abs(s.p-e.p) > 495):
            self.rockets(s, self.sub)
            return
        # Set converging bearings on the approach. A full turn of a
        # destroyer's turret leaves 0.283 rad, two cruiser turns 0.066.
        if 15 <= self.t < 34 and self.escort_steps[s.i]:
            a[2] = 2 if self.escort_steps[s.i] < 0 else 0
            self.escort_steps[s.i] += a[2]-1
            return
        if not e:
            return
        r = e.p - s.p
        d = abs(r)
        if 28 <= self.t < 48 and s.k == DD and d > 1000:
            self.tubes(s, self.enemy_bb or e)
            return
        aim = r + e.v * (d/500 + .15) - .15*s.v
        angle = self.aim(s, aim)
        if not self.bb and 670 < abs(aim) < 1100 and e.k != BB:
            turns = self.steps_to_bear(s, aim)
            a[2] = 0 if turns > 0 else 2 if turns < 0 else 1
        if d < 546:
            level = clamp(round((abs(aim)-225)/56.25), 0, 4)
            a[3] = level
            if abs(angle) < .095:
                a[2] = 1
            elif not o[85] and abs(angle) < STEP[s.k] + .03:
                a[2] = 0 if angle > 0 else 2
            if not self.bb and 465 < d < 528 and abs(angle) < .09 and e.k in (CRUISER, DD):
                normal = unit(r)*1j
                if dot(s.h, normal) < 0:
                    normal = -normal
                error = phase(normal/s.h)
                step = TURN[s.k]
                a[1] = 0 if error > .5*step else 2 if error < -.5*step else 1
                v = e.v + limit((aim-s.g*481)*.36, s.speed)
                h = s.h*rect(1, .6*step*(1-a[1]))
                a[0] = 1+clamp(round(dot(v-.59*s.v, h)/(.41*s.speed)), -1, 1)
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
            if dot(r, s.g) < -HALF[f.k]-26:
                continue
            # Bound the friendly hull's projection across the launch
            # corridor, then check the predicted closest approach.
            cross = abs(dot(r, s.g*1j))
            width = BEAM[f.k]+HALF[f.k]*abs(dot(f.h, s.g*1j))
            if cross < width + 37 + .22*abs(r):
                return
            v = s.g*20 - f.v
            t = clamp(dot(r, v)/max(abs(v)**2, 1), 0, 45)
            if abs(r-t*v) < 40+HALF[f.k]+3*t:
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
        if self.bb and not e.down:
            # Keep the reserve near the middle of our screen. Moving
            # out after a retreating cruiser invites a destroyer ambush.
            goal = self.bb.p - self.heading*248
            if d < 700 and e.k in (DD, BB):
                goal = s.p - r
            self.move(s, goal-s.p)
            return
        if e.down or e.k in (SUPPLY, CRUISER):
            # Close the lateral gap to the tube bearing. In a duel stay
            # inside sonar range, with time to avoid incoming wakes.
            lead = r + e.v * (d/20)
            side = s.g * 1j
            v = self.standoff(s, e, 280 if e.down else 350)
            if abs(phase(lead/s.g)) < .32 and d < 500:
                v = limit(v, 2.) + side * clamp(dot(lead, side)*.18, -3., 3.)
            self.move(s, v)
        else:
            self.move(s, self.standoff(s, e, 710))
